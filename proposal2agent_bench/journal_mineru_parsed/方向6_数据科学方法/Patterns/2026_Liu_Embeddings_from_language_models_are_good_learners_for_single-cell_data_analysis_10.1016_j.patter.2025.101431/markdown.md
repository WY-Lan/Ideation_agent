# Embeddings from language models are good learners for single-cell data analysis

## Highlights

• scELMo leverages large language models to integrate knowledge

• scELMo supports multiple settings

• scELMo achieves superior performance with fewer resources

• scELMo establishes a scalable and interpretable framework

## Authors

Tianyu Liu, Tianqi Chen, Wangjie Zheng, Xiao Luo, Yiqun Chen, Hongyu Zhao

## Correspondence

[hongyu.zhao@yale.edu](mailto:hongyu.zhao@yale.edu)

## In brief

scELMo introduces a way to analyze massive single-cell datasets by harnessing large language models to summarize biological knowledge about each gene. These summaries are transformed into mathematical embeddings that integrate with cell data, enabling efficient cell grouping, batch correction, and treatment prediction. By merging language understanding with biological data, scELMo reduces computational demands and democratizes advanced analysis— offering a faster, more accessible path to discoveries that could inform new therapies and deepen understanding of human health.

**Article**

# Embeddings from language models are good learners for single-cell data analysis

Tianyu Liu,<sup>1,2</sup> Tianqi Chen,<sup>2,5</sup> Wangjie Zheng,<sup>2,5</sup> Xiao Luo,<sup>3</sup> Yiqun Chen,<sup>4</sup> and Hongyu Zhao<sup>1,2,6</sup>,\*

<sup>1</sup>Interdepartmental Program in Computational Biology & Bioinformatics, Yale University, New Haven, CT 06511, USA

<sup>2</sup>Department of Biostatistics, Yale University, New Haven, CT 06511, USA

<sup>3</sup>Department of Statistics, University of Wisconsin-Madison, Madison, WI 53706, USA

<sup>4</sup>Department of Biostatistics, Johns Hopkins University, Baltimore, MD 21218, USA

<sup>5</sup>These authors contributed equally

<sup>6</sup>Lead contact

\*Correspondence: [hongyu.zhao@yale.edu](mailto:hongyu.zhao@yale.edu)

[https://doi.org/10.1016/j.patter.2025.101431](https://doi.org/10.1016/j.patter.2025.101431)

**THE BIGGER PICTURE** Single-cell technologies allow scientists to measure the activity of thousands of genes in individual cells, revealing how tissues develop, age, and respond to disease. Yet, analyzing these massive datasets often demands substantial computing resources and specialized expertise. Our method, single-cell embedding from language models (scELMo), offers an accessible solution by harnessing large language models—the same artificial intelligence systems behind modern chatbots—to interpret biological information. Instead of training large models from scratch, scELMo uses pre-trained language models knowledge of gene functions and biological concepts to generate detailed numerical representations, or embeddings, of genes. These embeddings capture complex biological information and can be integrated with cellular data to facilitate tasks such as identifying cell types, understanding developmental processes, or exploring disease mechanisms. By uniting advances in computational linguistics and genomics, scELMo transforms language models into engines of biological discovery, expanding access to powerful singlecell analysis tools and accelerating the pace of biomedical insight.

## SUMMARY

Foundation models (FMs) have been built to analyze single-cell data with different degrees of success. Here, we present scELMo (single-cell embedding from language models), a method for analyzing single-cell data with the help of large language models (LLMs). LLMs can generate both the description of metadata information and the embeddings for such descriptions. We then combine the embeddings from LLMs with the raw data under the zero-shot learning framework to further extend its function by using the fine-tuning framework to handle different tasks. We demonstrate that scELMo is capable of cell clustering, batch effect correction, and cell-type annotation without training a new model. Moreover, the fine-tuning framework of scELMo can help with more challenging tasks, including in silico treatment analysis or modeling perturbation. scELMo has a lighter structure and lower requirements for resources, suggesting a more promising path.

## INTRODUCTION

The development of foundation models (FMs) has become increasingly critical across a wide range of domains, including engineering and the sciences.<sup>1–3</sup> Large language models (LLMs) serve as prominent examples of successful FMs. In the field of biology, FMs have been employed for various applications, such as analyzing DNA sequences<sup>4,5</sup> and representing cellular and gene-level information,<sup>6–9</sup> among others. These models have been shown to enhance the performance of diverse downstream tasks. In this work, we concentrate on the intersection of FMs and a specific type of biomedical tabular data: singlecell sequencing data.<sup>10,11</sup> Single-cell sequencing captures molecular profiles at the resolution of individual cells, enabling detailed characterization of cellular activity and identity. Typical features include gene expression levels,<sup>11</sup> protein abundance,<sup>12,13</sup> and DNA methylation states,<sup>14</sup> among others.

A number of pre-trained FMs have been developed to analyze single-cell data using large-scale sequencing datasets compiled from diverse studies. Notable examples include scGPT,<sup>7</sup> Geneformer,<sup>8</sup> and scFoundation,<sup>15</sup> which leverage extensive singlecell transcriptomic data to learn biological patterns. These models are subsequently applied to downstream tasks by either utilizing cell or gene embeddings as learned representations or by fine-tuning the pre-trained models on newly generated datasets. However, such training protocols require substantial computational resources and storage capacity, and their performance can be highly sensitive to data pre-processing choices and gene selection strategies. Recent benchmarking studies<sup>16,17</sup> have highlighted limitations in the scalability, robustness, and generalizability of current single-cell FMs. In parallel, the developers of ${ \mathsf { G e n e P T } } ^ { 1 8 }$ identified a key constraint in relying solely on gene expression profiles for biological inference. To address this, they proposed augmenting gene representations using prompts derived from external biological knowledge. Specifically, GenePT-w extracts gene embeddings from LLMs by feeding them information from the National Center for Biotechnology Information (NCBI),<sup>19</sup> while GenePT-s converts singlecell profiles into ranked gene lists and uses them as prompts to generate cell embeddings.

Although these strategies demonstrate potential for incorporating prior knowledge, they have notable limitations. GenePT-w depends on the structure and completeness of NCBI annotations, which may not fully capture gene function or interactions. GenePT-s is constrained by the intrinsic sparsity of single-cell datasets, which leads to many unexpressed genes that cannot be ranked reliably. Additionally, its scalability is limited by reliance on the OpenAI application programming interface (API), which imposes usage and latency restrictions.<sup>20</sup> GenePT also explores zero-shot transfer learning, but its inability to integrate cell-level metadata, such as cell-type annotations, restricts its applicability to a broader set of tasks. Meanwhile, the emergence of advanced LLMs, such as GPT-3.5,2<sup>1</sup> GPT-4,2<sup>2</sup> and LLaMA,<sup>23</sup> provides opportunities to integrate large-scale biological knowledge into single-cell analysis. These models have already been applied to scientific knowledge extraction,<sup>24</sup> neural architecture design,<sup>25</sup> and broader applications in computational research.26,27

In this manuscript, we explore the ability of using LLMs in a different manner. We generate meaningful text descriptions of cell-level or feature-level metadata as well as embeddings of such descriptions based on LLMs. We assume that the embeddings from LLMs carry biological properties and can be utilized in various downstream applications. Here, we introduce single-cell embedding from language models (scELMo) as a pipeline for analyzing single-cell multi-omics data based on the text description and embeddings directly from LLMs.<sup>28</sup> Using genes as one example, we leverage LLMs to summarize the functional information of a given gene with a suitable prompt and also use the same LLM to extract the embeddings of such a description. We then either incorporate the embeddings directly into the single-cell data by matrix operation or combine the embeddings with other models with fine-tuning targets for various tasks. Different from traditional single-cell FMs, scELMo does not require pre-training with LLM embeddings, and it saves resources to accelerate biological discoveries and insight validation. We demonstrate that scELMo is a simple but effective tool for single-cell data analysis under both the zero-shot learning framework and the finetuning framework, supported by comprehensive benchmarking analyses.

## METHODS

## Problem definition

For a typical single-cell dataset $X ^ { n \times m }$ after normalization29 with n cells and m features, our target is to utilize the text description from a mapping function M for feature-level metadata information $f ^ { m \times 1 }$ and cell-level metadata information $c ^ { n \times 1 }$ to learn the embeddings of cells. Each cell or gene has one corresponding metadata information description, and thus, f and g are vectors. If we define the embedding generation layer of M as $\mathcal { M } _ { \mathtt { e } } ,$ our cell embeddings $( \boldsymbol { \epsilon } _ { c e l l s } ^ { n \times t }$ , where t represents the dimension of LLM embeddings) can be represented as

$$
\begin{aligned}\boldsymbol{\Theta}_{f}^{m \times t} &= \mathcal{M}_{\boldsymbol{\mathsf{e}}}(\mathcal{M}(P r o m p t(\boldsymbol{f}))), \\\boldsymbol{\Theta}_{c}^{n \times t} &= \mathcal{M}_{\boldsymbol{\mathsf{e}}}(\mathcal{M}(P r o m p t(c))), \boldsymbol{\mathsf{and}} \\\boldsymbol{\Theta}_{c e l l s}^{n \times t} &= \boldsymbol{A} V \boldsymbol{G}(\boldsymbol{X}) \boldsymbol{\Theta}_{f} + \boldsymbol{\Theta}_{c},\end{aligned}
$$

where Prompt is a mapping function that can transfer the name of input data to the prompt space. The prompts can be used as the input for language models. The function AVG() represents the method we used to average the embeddings of all genes for each cell. If the mode is the arithmetic average (aa), we divide X by m. If the mode is the wa, we divide each row of X by the sum of this row. Considering the cell with index $j ,$ we can define these two processes as

$$
\begin{aligned} &AVG_{aa}(X_{i}) = \frac{X_{i}}{m} \text { and } \quad\\ &AVG_{wa}(X_{i}) = \frac{X_{i}}{sum(X_{i})}.\\ \end{aligned}
$$

Then, we use matrix multiplication to combine the feature embeddings and the expression profile. Our default setting of the mapping function is an LLM. GenePT can be treated as a special case of scELMo, that is, replacing the LLM with a known database and using the aa mode. Incorporating the embeddings of cell-level metadata is an optional choice. We intend to investigate if the cell embeddings can offer a better representation than the raw data.

Moreover, with the embeddings of feature-level metadata information and cell-level metadata information, we also consider if incorporating our embeddings with task-specific model T can improve the performance of T , that is

$$
\mathsf { S c o r e } ( \mathcal { T } ( X ) )   <   \mathsf { S c o r e } ( \mathcal { T } ( X , \mathsf { e } _ { \mathsf { f } } , \mathsf { e } _ { \mathsf { c } } ) ) ,
$$

where Score() is a metric to evaluate the output of the given model, where a higher value represents a better output. We also may not need to have e<sub>f</sub> and $\theta _ { c }$ for every model.

## Method explanation

By default, our framework utilizes embeddings generated from a closed-source OpenAI model. The design of the AVG strategy is motivated by prior work<sup>18</sup> and informed by the intrinsic noise characteristics of single-cell RNA sequencing (scRNA-seq) data.<sup>30</sup> By compressing high-dimensional gene expression profiles into a lower-dimensional space, we can jointly encode both quantitative expression levels and functional knowledge of genes.

We hypothesize and empirically demonstrate that these enriched cell embeddings can more effectively represent cellular identity by integrating external gene function annotations and cell-type-specific information derived from LLMs. As a result, access to raw expression data becomes unnecessary for many downstream analyses. This hypothesis is further supported by a recent systematic evaluation of LLM embeddings in medical machine learning.<sup>31</sup> In our benchmarking, the weighted average (wa) mode outperformed other approaches in clustering and batch effect correction tasks. We attribute this to the importance of capturing both individual gene contributions and collective gene group effects when constructing cell embeddings in a zero-shot learning framework. For fine-tuning scenarios, taskspecific methods offer more flexible designs to incorporate LLM-derived embeddings as prior knowledge, enabling further performance optimization tailored to specific biological questions.

## scELMo under the zero-shot learning framework

To evaluate the performance of $\boldsymbol { e } _ { c e l l s }$ under the zero-shot learning framework, we consider three tasks: clustering, batch effect correction, and cell-type annotation based on a k-nearest-neighbor (kNN) classifier. In this section, T is defined as a kNN classifier.

For clustering and batch effect correction, we directly use $\boldsymbol { e } _ { c e l l s }$ as a new representation for X and evaluate $\boldsymbol { e } _ { c e l l s }$ for these two tasks. For cell-type annotation based on a kNN classifier, we consider training dataset $X _ { t r a i n }$ and testing dataset $X _ { t e s t } ,$ and their corresponding cell embeddings $\epsilon _ { c e l l s } ^ { t r a i n }$ and $\boldsymbol { \epsilon } _ { c e l l s } ^ { t e s t }$ . We use $\epsilon _ { c e l l s } ^ { t r a i n }$ with its cell types to train a kNN classifier and perform cell-type annotation based on $\boldsymbol { \epsilon } _ { c e l l s } ^ { t e s t }$ . Since kNN is based on similarity searching, we treat this method as an ability of zero-shot learning. We follow the settings from GenePT for this classifier and set $k = 1 0$

## scELMo under the fine-tuning framework

To evaluate the performance of $\theta _ { f }$ and $\boldsymbol { \mathsf { e } } _ { c }$ under the fine-tuning framework, we considered three tasks: cell-type annotation, in silico treatment analysis, and perturbation analysis with taskspecific models as adaptors.

For the cell-type annotation and in silico treatment analysis tasks, we present a light-structured neural network with a contrastive learning<sup>32,33</sup> design. Here, T is a neural network with rectified linear units $( \mathsf { R e L U } ^ { 3 4 } )$ as the activation function. Our intuition comes from the requirement for a good representation of cells with different labels and conditions. Therefore, we formalize the loss function of our model as

$$
\begin{array} { r } { \mathcal { L } _ { t o t a l } \; = \; \mathcal { L } _ { c l a s s i f i e r }   +   \lambda \mathcal { L } _ { c o n t r a s t i v e } , } \end{array}
$$

where $\mathcal { L } _ { c l a s s i f i e r }$ represents the classification loss of the model output, as we use cell-type labels for model training, and L<sub>contrastive</sub> represents the contrastive learning loss we use to distinguish the representations of cells under different conditions in the latent space. λ is a hyper-parameter, where we set $\lambda = 1 0 0$ in this manuscript to assign a larger weight for label-aware clustering. We utilize the embeddings after fine-tuning as the training and testing datasets and use a kNN classifier to annotate the cell types to evaluate the representation we learn based on scELMo.

To analyze the target of in silico treatment, we first compute the cosine similarity $( C S _ { o l d } )$ between the average cell embeddings based on the diseased case and the control case. Then, we delete the target gene by setting its expression profile to zero and compute the new embeddings and cosine similarity $( C S _ { n e w } )$ . We define the score of our targeted gene g as

$$
\mathsf { S c o r e } ( g ) = \mathsf { C S } _ { \mathsf { n e w } } - \mathsf { C S } _ { \mathsf { o l d } } .
$$

If such a score is larger than 1e− 4, we treat the gene we analyze as a candidate for therapeutic targets. This threshold is based on the upper bound of the tiny quantities determined by $\mathsf { N u m p y } ^ { 3 5 }$ for scientific notation representation and the smallest non-zero scale of the y axis in Figures 4A and 4B. We utilize the selected genes to run gene pathway analysis based on Gene Ontology Enrichment Analysis $\dot{(GOEA)^{36-38}}$ and Ingenuity Pathway Analysis (IPA).<sup>39</sup>

For the perturbation analysis task, we consider three different models for the three tasks. Here, T represents different models corresponding to different perturbation analysis tasks. For the causal factor analysis task and CINEMA-OT, we replace the original input of CINEMA-OT with $\boldsymbol { e } _ { c e l l s } .$ We follow the default settings of CINEMA-OT for processing related datasets. For the gene expression prediction task and CPA, we add an additional neural network component to make $\boldsymbol { e } _ { c e l l s }$ learnable and combine the output of this component with the latent space from the original CPA. We do not modify the training process of CPA. We follow the default settings of CPA for processing related datasets. For the gene expression prediction task based on perturb-seq-based datasets and GEARS, we add the $e _ { f }$ to the original gene embeddings of GEARS. We do not modify the training process of GEARS. We follow the default settings of GEARS for processing Dixit, Norman, Adamson, and Replogle datasets.

## Data pre-processing

We follow the data pre-processing steps from $\mathsf { S c a n p y } ^ { 2 9 }$ for scRNA-seq datasets. For single-cell proteomic datasets, we follow the pre-processing steps from $\mathsf { T o t a I V ^ { 4 0 } }$ and $\mathsf { M A R I O ^ { 4 + 1 } }$ and do not change the distribution of the original data because of its density.

## Metrics

To evaluate the hallucinations of LLM outputs, we consider two metrics: the bilingual evaluation understudy $( \mathsf { B L E U } ) ^ { 4 2 }$ score and the Human-Eval score.43

The BLEU score is used to evaluate the similarity between observed string $\widehat { y }$ and ground-truth string y based on the ngrams strategy. Considering we have a function $C ( s ,   y )$ to generate the number of appearances of s as a substring of y and a set $\mathbf { G } _ { n } ( { \widehat { y } } )$ as the n-grams set, the BLEU score is defined as

$$
B L E U = \frac { \sum _ { s \in G _ { n } ( \hat { y } ) } \min ( C ( s , \hat { y } ) , C ( s , y ) ) } { \sum _ { s \in G _ { n } ( \hat { y } ) } C ( s , \hat { y } ) } .
$$

The score is in [0,1], and a higher value means better performance.

The Human-Eval score means we compare the truthfulness between the LLM outputs and references from NCBI and GeneCard databases to assign scores for the string pairs. We assign 1 if the outputs contain the correct information and 0 if the outputs do not contain the correct information. We have one human expert for evaluation. A higher value means better performance.

For the evaluations of clustering and batch effect correction, we utilize the metrics described and implemented by scIB.<sup>44</sup> We compute all the metrics we could in the evaluation process. All of the scores of the metrics in scIB are in [0,1], and a higher value means better performance.

For clustering, we use normalized mutual information (NMI), adjusted Rand index (ARI), and average silhouette width $( \mathsf { A S W } ) _ { I a b e I }$ for evaluation. For batch effect correction, we compute $\mathsf { A S W } _ { b a t c h } ,$ principal-component (PC) regression (PCR), graph connectivity (GC), kBET, and integration LISI (iLISI) and average the scores from these metrics to generate $S _ { b a t c h }$ . We compute $\mathsf { A S W } _ { / a b e l } ,$ NMI, ARI, and cell-type LISI (cLISI) and average the scores from these metrics to generate $S _ { b i o } .$ Details of these metrics, modified based on Liu et al.<sup>16</sup> and Luecken et ${ \mathsf { a l . , } } ^ { 4 4 }$ are introduced here.

(1) NMI: NMI is a score to evaluate the performance of biological information conservation. We compute this score based on the mutual information between the optimal Leiden clusters and the known cell-type labels and then take the normalization. $\mathsf { N M I } \in ( 0 , 1 )$ , and a higher NMI means better performance.

(2) ARI: ARI is a score to evaluate the performance of biological information conservation. ARI is used to evaluate the agreement between optimal Louvain clusters and cell-type labels. $\mathsf { A R I } \in ( 0 , 1 )$ , and a higher ARI means better performance.

(3) ASW: We have cell-type ASW $( A S W _ { c e l l } )$ and batch ASW $( A S W _ { b a t c h } )$ for this metric. For one cell, ASW calculates the ratio between the inner cluster distance and the intra-cluster distance for this cell. Therefore, higher $A S W _ { c e l l }$ means better biological information conservation, and lower $A S W _ { b a t c h }$ means better batch effect correction. To make them consistent, for $A S W _ { c e l l } ,$ we take the normalization, that is,

$$
A S W _ { c e l l } = \frac { A S W _ { c e l l } ^ { r a w } + 1 } { 2 } .
$$

Similarly, for $A S W _ { b a t c h } ,$ we take the inverse value of the normalized result, that is,

$$
A S W _ { b a t c h } = 1 - \frac { A S W _ { b a t c h } ^ { r a w } + 1 } { 2 }
$$

Both metrics are in (0,1), and a higher score means better model performance.

(4) Local inverse Simpson’s index (LISI): LISI is a metric to evaluate whether datasets are well-mixed under batch labels (iLISI) or can be discerned with different cell types (cLISI). We first compute the kNN list of one cell and count the number of cells that can be extracted from the neighbors before one label is observed twice. Furthermore, we take the normalization for iLISI with B batches, that is,

$$
i L I S I = \frac { i L I S I ^ { r a w } - 1 } { B - 1 } .
$$

Similarly, for cLISI with C cell types, we take the inverse value of the normalized result, that is,

$$
c L I S I = 1 - \frac { c L I S I ^ { r a w } - 1 } { C - 1 }
$$

Both of metrics are in (0,1), and a higher score means better model performance.

(6) GC: GC measures the connectivity of cells in different cell types. If the batch effect is substantially removed, the connectivity of cells of the same cell type from different batches will have a higher connectivity score based on the kNN graph. Therefore, we can compute the GC score for each cell type and take the average. GC score is in (0,1), and a higher score means better batch effect correction performance.

(6) PCR: PCR is a metric to evaluate the performance of batch effect correction. We calculate the R2 for a linear regression of the covariate of interest onto each PC. The variance contribution of the batch effect for all the PCs is based on the sum of the product between the variance of each PC and the R2 of each PC across all PCs. Therefore, the score can be represented as

$$
P C R = \sum _ { i = 1 } ^ { G } \operatorname { V a r } \left( C | \operatorname { P C } _ { i } \right) \times R ^ { 2 } \left( \operatorname { P C } _ { i } | B \right) ,
$$

where G denotes the number of PCs and B denotes the batch information. PCR is in (0,1), and a higher score means better performance.

(7) kBET: The kBET algorithm is used to determine if the label composition of the kNNs of a cell is similar to the expected label composition. For the batch label mixture of cells in the same cell types, the proportion of cells from different batches for the neighbors of one cell should match the global-level distribution. The kBET score $\in ( 0 , 1 )$ , and a higher score means better batch effect correction performance.

For the evaluations of cell-type annotation, we use Scikitlearn<sup>45</sup> to calculate accuracy, precision, recall, and F1 score by comparing the predicted cell-type labels and ground-truth cell-type labels. All of the metrics are in [0,1], and a higher value means better performance.

For the evaluations of in silico treatment analysis, we use ${ \mathsf { S c i p y } } ^ { 4 6 }$ to compute the cosine similarity between the mean cell embeddings from the control case and the mean cell embeddings from the diseased case. The definition of the score here is described in the methods.

For the evaluations of perturbation analysis, we have three different tasks with different metrics. For the causal factor analysis task, the metrics are the same as those we use in the batch effect correction task. For the gene expression prediction task based on CPA, we use the R2 score as a metric to evaluate the performance for regression. The R2 score is defined as

$$
R2 = 1 - \frac{SS_{ res }}{SS_{ tot }} = 1 - \frac{\sum_{i}(y_{i} - \bar{f}_{i})^{2}}{\sum_{i}(y_{i} - \bar{y})^{2}}
$$

where $y _ { i }$ represents the ground-truth gene expression level, f<sub>i</sub> represents the predicted gene expression level, and y represents the average expression levels of the given gene. A higher average R2 score and a lower variance mean better performance.

For the evaluation of gene expression prediction tasks based on GEARS, we use the Pearson correlation coefficient (PCC) and mean squared error (MSE) as metrics. We define PCC as

$$
P C C = \frac { 1 } { m } \sum _ { i } ^ { m } \frac { \mathrm { c o v } ( y _ { i } , f _ { i } ) } { \sigma _ { y _ { i } } \sigma _ { f _ { i } } } ,
$$

where m represents the number of used genes, cov represents the covariance, and σ represents the standard deviation. $\rho$ is in [0,1], and a higher value means better performance. We can also define MSE as

$$
M S E = \frac { 1 } { m n } \sum _ { i } ^ { m } \sum _ { j } ^ { n } \left( y _ { i j } - f _ { i j } \right) ^ { 2 } ,
$$

where $y _ { i j }$ represents the ground-truth gene expression level of gene i in cell j and $f _ { j j }$ represents the predicted gene expression level of gene i in cell j. A lower MSE score means better performance.

We consider computing these two metrics for both the allgenes case and the top 20 differentially expressed genes (DEGs) case.

## Explanations of baseline models

For tasks related to description generation, we consider MetaPrompt<sup>47</sup> and chain of thought (COT)<sup>47</sup> as baseline models for prompt engineering. MetaPrompt introduces a system prompt for LLMs and generates the outputs conditioned on the context in the system prompt. COT allows LLMs to obtain complex reasoning capabilities by allowing models to address the problem with intermediate steps.

For tasks related to clustering, we consider principal-component analysis (PCA) (raw),45 GenePT,<sup>18</sup> SC3,48 and scVI<sup>49</sup> as baseline models. PCA is widely used for dimension reduction of single-cell data. The principles of GenePT are summarized in the introduction. SC3 utilizes consensus clustering for analyzing scRNA-seq data, which is based on aggregating the k-means results after PCA transformation to generate the consensus, and then performs the clustering based on consensus. scVI utilizes a generative model to learn the embeddings in the latent space of scRNA-seq data.

For tasks related to batch effect correction, we consider PCA (raw), GenePT, MARIO,<sup>41</sup> Harmony,<sup>50</sup> and MNN<sup>51</sup> as baseline models. MARIO considers both the shared features and distinct features for proteomic data and performs paired matching for cells from different batches to generate integrated results in the latent space. Harmony assigns labels for different cells with a soft-clustering method, computes the centroids for different clusters, and updates cell embeddings based on the soft cluster membership. MNN utilizes mutual nearest neighbors to learn the relationships for cells in different batches and updates the cell embeddings based on the relationships.

For tasks related to cell-type annotation, we consider GPT-2,52 GPT-4,22 scGPT,<sup>7</sup> Geneformer,<sup>8</sup> GPTCelltype,<sup>53</sup> multi-layer perceptron (MLP), and PCA for evaluation. To evaluate GPT-2 and GPT-4, we transfer the cell information into a sentence based on the rank of genes for each cell and treat this task as a question-answer task. scGPT is a pre-trainingbased FM for multiple tasks in single-cell research. The authors utilized multi-layer transformers to construct the model architecture and pre-trained scGPT based on large-scale scRNA-seq datasets. They fine-tuned scGPT to address problems in downstream applications such as cell-type annotation. Geneformer is also a model based on pre-training. The authors utilized BERT<sup>54</sup> as a base model and pre-trained BERT from the sketch using scRNA-seq data transferred into sentences. They also finetuned Geneformer to address problems in downstream applications, including cell-type annotation, in silico treatment analysis, etc. GPTCelltype utilizes GPT-4 to extract markers of cell types to annotate cell clusters. To evaluate this model, we unify the model outputs and ground-truth cell-type labels. MLP means we fit an MLP based on gene expression profiles and cell types. We extract the embeddings from these two models and PCs based on both the zero-shot learning framework and the finetuning framework and utilize kNN to perform classification based on the embeddings.

For tasks of perturbation analysis, we consider CINEMA-OT,<sup>55</sup> CPA,<sup>56</sup> and GEARS<sup>57</sup> for modification and evaluation. We included gene embeddings from GPT-3.5, NCBI (GenePT), and scGPT as inputs. CINEMA-OT is a method for separating confounding signals or causal factors from perturbations at the single-cell level. The first step is to initialize the expected matrix rank based on biwhitening.<sup>58</sup> The second step is to separate confounder signals and treatment-associated signals based on independent component analysis (ICA).<sup>45</sup> The last step is to match the cells based on entropy regularized optimal transport.<sup>59</sup> We analyze the confounder embeddings for CINEMA-OT and follow the benchmarking pipeline mentioned in the original paper. CPA is a method for modeling the gene expression levels of scRNA-seq data with perturbations. CPA treats perturbations of cells as covariates and encodes these covariates as embeddings into the training process of a conditional variational autoencoder (CVAE). CPA can also be used to predict the gene expression levels of out-of-distribution (OOD) samples. GEARS is a method for predicting gene expression levels of perturbseq-based datasets. It models the perturbations of genes based on knowledge graphs and gene embeddings, thus utilizing graph neural networks (GNNs) and MLPs to predict the gene expression levels under gene-level perturbation.

## RESULTS

## Overview of scELMo

Embeddings generated by LLMs are highly effective at preserving the contextual and semantic structure of their input.<sup>60–62</sup> This property makes them compelling priors for integrating enriched biological knowledge into downstream analyses. The core concept of scELMo is to map cellular information from the sequencing data space into an LLM-derived embedding space. This transformation is accomplished by incorporating metadata at either the feature level (e.g., genes and proteins) or the cell level (e.g., cell types and cell states). For feature-level integration, we extract functional information for each feature either from curated databases such as NCBI or by prompting an LLM to summarize relevant biological knowledge. The textual summaries are then passed through the LLM’s embedding layers to obtain feature representations in the embedding space. In this study, we use GPT-3.5 to both summarize feature functions and generate embeddings, based on its superior performance in our benchmarking analyses.

Once embeddings are extracted from LLMs and transcriptomic profiles are obtained from single-cell data, they can be integrated under a zero-shot learning framework to generate enriched cell embeddings. These integrated embeddings—constructed via matrix operations that combine LLM-derived feature embeddings with cellular expression profiles—can be directly used for tasks such as cell clustering or batch effect correction. Given recent evidence highlighting the benefits of incorporating biological knowledge into single-cell modeling,<sup>7,63,64</sup> we also explore a fine-tuning framework. In this setup, LLM-derived embeddings serve as enhanced biological priors that are fed into task-specific models, which are subsequently retrained for downstream applications. This approach provides greater flexibility and allows for improved performance on task-specific objectives by leveraging the contextual richness of LLM-generated embeddings. Figure 1 provides an overview of scELMo under both the zero-shot and finetuning paradigms. Detailed implementations for each framework are described in the methods.

## Evaluation of hallucinations in LLMs

The first step in our pipeline is to select an appropriate LLM for generating both textual descriptions and corresponding embeddings. An ideal LLM for this application should minimize hallucinations,<sup>65</sup> i.e., avoid generating fabricated or incorrect biological information based on the provided feature or cell metadata. To this end, we evaluated several candidate models, including GPT-2,52 GPT-3.5, GPT-4, LLaMA-2 (70B), Mistral,<sup>66</sup> BioGPT,<sup>67</sup> Claude 2,6<sup>8</sup> and Bard (PaLM 2).6<sup>9</sup> After considering factors such as token diversity, accuracy, and accessibility to embedding layers, we selected GPT-3.5 as the default model for generating embeddings. To benchmark the quality of its textual outputs, we randomly sampled 20 proteins from a known list (∼200 total)<sup>70</sup> and 20 genes from the NCBI database (out of ∼30,000 genes) and prompted each of the listed LLMs to generate functional descriptions for these features. We assessed the correctness of the outputs by comparing them to curated references from GeneCards<sup>71</sup> and NCBI, using both the BLEU<sup>42</sup> score and human evaluation.<sup>43</sup> BLEU measures the degree of n-gram overlap between the LLM outputs and human-written references, providing an estimate of textual similarity and accuracy. The evaluation results for genes and proteins are shown in Figure 2A, with corresponding query times per model reported in Figure 2B. Additional results for cell-type descriptions are provided in Figure S1A.

Our evaluation showed that GPT-3.5 and GPT-4 produced the most accurate functional descriptions of biological features. However, compared to GPT-3.5, GPT-4 incurred significantly longer response times and occasionally failed to comply with the required prompt formatting. To further assess the impact of prompt design, we explored additional prompting strategies, including MetaPrompt<sup>47</sup> and COT<sup>72</sup> prompting. Neither approach improved BLEU scores relative to the default prompt, as shown in Figure S1B. In fact, COT and MetaPrompt led to lower Human-Eval scores compared to the original format, indicating reduced alignment with expert-curated references. To expand our analysis, we scaled the evaluation to 100 randomly selected genes and computed BLEU scores by comparing LLM-generated descriptions against NCBI entries. GPT-3.5 continued to outperform other models, yielding the highest BLEU score with low variance, followed by Claude (Figure S2). Factoring in both description accuracy and runtime performance, we selected GPT-3.5 as the default LLM for generating feature descriptions. The results shown in Figure S1A further confirm GPT-3.5’s capability in generating accurate cell-type descriptions.

We also assessed the stability and biological specificity of GPT-3.5-derived embeddings. As shown in Figure S3A, the cosine similarity between embeddings generated across multi-ple GPT-3.5 responses for the same gene exceeded 0.9, indicating high consistency. By contrast, pairwise cosine similarity between embeddings from distinct genes was substantially lower (range: 0.74–0.84), demonstrating the ability of the embeddings to differentiate functionally distinct genes (Figure S3B). Additional evaluation of embedding variability using different random seeds is presented in the discussion. To further validate the functional relevance of the embeddings, we applied a kNN classifier (k = 10) using Geneformer’s functional gene annotations.<sup>8</sup> A train-test split (80%-20%) yielded an accuracy of 0.931, underscoring the informative nature of the embeddings. Figures S4A and S4B illustrate functional clustering patterns, where genes with similar roles are embedded proximally.

To evaluate the biological coherence of these clusters, we performed GOEA<sup>36–38</sup> and IPA<sup>39</sup> on the top 10 protein-coding gene clusters, ranked by size. Across all clusters, top enriched pathways (ranked by − log(adjusted p value)) involved essential biological processes, including metabolism, transport, and genetic regulation (Figures S5 and S9). These results demonstrate that GPT-3.5-derived embeddings preserve gene functional information and support downstream analyses. Additional text analyses comparing NCBI and LLM-generated gene descriptions are detailed in Note S1, with raw outputs summarized in Data S1. We also demonstrate the applicability of LLM-derived embeddings to single-cell and spatial transcriptomics datasets across different species, highlighting potential for cross-species analyses in Note S2.

## scELMo for clustering and batch effect correction

In this section, we investigated the contribution of feature embeddings from scELMo for cell-level tasks, including clustering and batch effect correction.

Clustering provides an effective means of evaluating whether feature embeddings encode biologically relevant information. To assess this, we integrated gene or protein embeddings into single-cell sequencing data and performed clustering based on the resulting cell embeddings. We quantified clustering performance using three widely adopted metrics in single-cell analysis: NMI, ARI, and ASW.<sup>44</sup> Unless otherwise noted, GenePT refers to the GenePT-w variant in the following analyses. Because we generated gene embeddings using both NCBI and Ensembl<sup>73</sup> gene identifiers, our embedding set contained a larger number of genes than that used by GenePT. In GenePT, the default strategy for integrating feature embeddings into cells is a naive aa, where cell embeddings are obtained by computing the dot product between the gene expression vector and the matrix of gene embeddings generated by GPT-3.5. However, this approach disregards differences in the magnitude of log-normalized gene expression across cells, even though gene expression levels are known to significantly influence cellular function.<sup>74,75</sup>

![](images/page_7_image_2.jpg)

Figure 1. Workflow of scELMo

(A) Zero-shot learning (denoted as ice) framework of scELMo. We extract the text description of metadata by using either databases or LLMs. The prompts are adjustable. We use GPT-3.5 to generate the embeddings of the text descriptions as the embeddings of features (including genes, peaks, etc., which are biological features from cell profiles) or cell states. We then aggregate these embeddings with single-cell profiles to generate cell embeddings. (B) Fine-tuning (denoted as fire) framework of scELMo. We combine embeddings of metadata and single-cell profiles with task-specific adaptors and train the adaptors to address downstream applications.

To address this limitation, we propose an alternative approach that incorporates gene expression values as weights, computing a wa for each cell. This approach better captures the functional contributions of genes with varying expression levels. Both the naive and wa strategies were implemented for generating cell embeddings, with further details provided in the methods. Using the wa mode was better than using the aa mode for cell clustering under different metrics, as shown in Figure 2C. Meanwhile, the wa mode has better performances in three out of four datasets compared with the task-specific methods SC3<sup>48</sup> and scVI.<sup>49</sup> Moreover, using embeddings from scELMo also improved the clustering performance compared with the embeddings from GenePT, advocating the use of LLMs as a tool for summarizing scientific concepts. However, various approaches to combining the embeddings from GenePT and GPT-3.5 (e.g., GPT-3.5 + GenePT wa means sum by genes and GPT-3.5 ‖ GenePT wa means concatenation by genes) did not improve the scores compared with the individual setting. The average ranks of all methods across different datasets are summarized in Figure S6A, with the GPT-3.5 wa mode having the lowest rank. Finally, if we combined cell embeddings with the embeddings of cell-type information from GPT-3.5, we could get scores close to one, suggesting that the cell-type embeddings contained meaningful cell-type information. Note S3 summarizes factors that could affect clustering performance.

For the batch effect correction task, we first focused on singlecell proteomic data—specifically CITE-seq<sup>13</sup> and CyTOF<sup>12</sup> datasets—since GenePT had already assessed performance on small-scale scRNA-seq data. To ensure fair benchmarking, we adopted a projection-based strategy, aligning datasets from different batches into a shared embedding space without further training. Two scenarios were considered: batch correction for datasets generated using (1) the same experimental protocol and (2) distinct protocols. We compared the batch correction performance of embeddings produced by scELMo and GenePT. Evaluation was conducted using scIB metrics,<sup>44</sup> separating the contribution to batch effect removal $( S _ { b a t c h } )$ from the preservation of biological variation $( S _ { b i o } )$ . A detailed description of these metrics is provided in the methods. Additionally, we benchmarked against task-specific batch correction methods, including MARIO,<sup>41</sup> Harmony,<sup>50</sup> and MNN.<sup>51</sup>

![](images/page_8_chart_2.jpg)

![](images/page_8_chart_3.jpg)

![](images/page_8_chart_4.jpg)

![](images/page_8_chart_5.jpg)

![](images/page_8_chart_6.jpg)

![](images/page_8_chart_7.jpg)

![](images/page_8_chart_8.jpg)

![](images/page_8_chart_9.jpg)

![](images/page_8_chart_10.jpg)

![](images/page_8_chart_11.jpg)

Figure 2. Evaluations of the outputs of LLMs and the clustering performance

(A) Metrics for evaluating meaningful outputs of biological features across different LLMs. The left image represents the BLEU score and Human-Eval score of genes, while the right image represents the BLEU score and the Human-Eval score of proteins.

(B) Average query time for each LLM. The left image represents the query time of genes, and the right image represents the query time of proteins.

(C) Evaluations of the clustering performance based on major methods. Different images represent the results of different datasets.

\* represents that the selected method has a zero Human-Eval score.

![](images/page_9_image_2.jpg)

![](images/page_9_image_3.jpg)

![](images/page_9_image_4.jpg)

![](images/page_9_chart_5.jpg)

Figure 3. Results of batch effect correction for single-cell proteomic data

![](images/page_9_chart_7.jpg)

(A) Uniform manifold approximation and projections (UMAPs)<sup>76</sup> for the cell-type information (left) and batch information (right) of CITE-seq-based datasets. The top image represents the raw data. The bottom image represents the cell embeddings from GPT-3.5 wa mode. (B) Evaluations of the batch effect correction for CITE-seq-based datasets across different methods.

(C) UMAPs for the cell-type information (left) and batch information (right) of CITE-seq-based dataset and CyTOF-based dataset. The top image represents the raw data. The bottom image represents the cell embeddings from GPT-3.5 wa mode.

(D) Evaluations of the batch effect correction for CITE-seq-based dataset and CyTOF-based dataset across different methods.

Results for two CITE-seq datasets are shown in Figures 3A and 3B, and the results for a combined CITE-seq and CyTOF dataset are shown in Figures 3C and 3D. In both scenarios, the naive aa approach failed to improve batch correction performance for scELMo, a trend consistent across task-specific methods. Although MARIO exhibited strong performance in integrating CITE-seq and CyTOF datasets, it showed no advantage when integrating two CITE-seq datasets. MNN underperformed compared to both aa and wa approaches in all cases.

Notably, the aa method reduced both $S _ { b a t c h }$ and $S _ { b i o }$ in the CyTOF+CITE-seq case, suggesting an increased batch effect and a diminished biological signal. In contrast, the wa approach consistently reduced batch effects while maintaining biological variation. Incorporating cell-type embeddings under the aa mode did not improve either metric. However, combining celltype embeddings with cell embeddings under the wa mode enhanced $S _ { b i o }$ in both scenarios, underscoring the importance of a robust base embedding space for effectively leveraging cell-state information. We extended our evaluation to atlas-scale scRNA-seq datasets,<sup>77–79</sup> and as shown in Figure S7, scELMo outperformed GenePT in integrating large-scale transcriptomic datasets. A summary of our multi-omics data integration anal-$\mathbf { y s i s } ^ { 8 0 }$ is provided in Note S4.

## scELMo for cell-type annotation

Cell-type annotation is a fundamental task in single-cell data analysis.<sup>81</sup> In this work, we evaluated the performance of scELMo for cell-type classification under two different frameworks: zero-shot learning and fine-tuning. Under the zero-shot learning framework, we incorporated gene embeddings into both the training and testing datasets to generate cell embeddings and then used the kNN classifier implemented in GenePT to assign cell types in the testing set. However, this approach failed to generalize effectively when the training data originated from heterogeneous sources or displayed pronounced batch effects, as evidenced in the peripheral blood mononuclear cell (PBMC) dataset results shown in Table 1. To address this limitation, we designed a simple neural-networkbased classifier enhanced with contrastive learning,<sup>32</sup> similar in spirit to adaptors in natural language processing (NLP) applications.<sup>28</sup> The architecture and training rationale are provided in Figure S8 and the accompanying methods description. The model was trained on combined gene expression profiles and LLM-derived gene embeddings—thus integrating both quantitative and semantic information. We evaluated this model across three datasets from distinct tissues. For the hPancreas and PBMC datasets, all but one batch were used for training, with the held-out batch used for testing. For the Aorta dataset, we adopted the 80/20 train-test split used in the original GenePT study.<sup>18</sup> These experiments enabled us to assess the effectiveness of LLM-enriched embeddings for cell-type annotation across varying tissue types and dataset complexities.

Table 1. Scores of cell-type annotation task under different settings

<table><tr><td>hPancreas82-85</td><td>Accuracy(↑) Precision (↑) Recall (↑) F1</td><td></td><td></td><td></td></tr><tr><td colspan="5">Zero-shot settings</td></tr><tr><td>GPT-2 query</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td></tr><tr><td>GPT-4 query</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td></tr><tr><td>ScGPT (z)</td><td>0.770</td><td>0.610</td><td>0.560</td><td>0.550</td></tr><tr><td>Geneformer (z)</td><td>0.500</td><td>0.250</td><td>0.340</td><td>0.270</td></tr><tr><td>GenePT-w</td><td>0.940</td><td>0.720</td><td>0.630</td><td>0.650</td></tr><tr><td>GenePT-s</td><td>0.890</td><td>0.650</td><td>0.530</td><td>0.560</td></tr><tr><td>GPTCelltype</td><td>0.501</td><td>0.386</td><td>0.415</td><td>0.366</td></tr><tr><td>PCA</td><td>0.633</td><td>0.369</td><td>0.382</td><td>0.357</td></tr><tr><td>GPT3.5 aa</td><td>0.933</td><td>0.702</td><td>0.614</td><td>0.629</td></tr><tr><td>GPT3.5 wa</td><td>0.933</td><td>0.702</td><td>0.613</td><td>0.629</td></tr><tr><td>Fine-tuning settings</td><td></td><td></td><td></td><td></td></tr><tr><td>SCGPT</td><td>0.970</td><td>0.742</td><td>0.758</td><td>0.741</td></tr><tr><td>Geneformer</td><td>0.321</td><td>0.105</td><td>0.094</td><td>0.086</td></tr><tr><td>scELMo+GenePT</td><td>0.963</td><td>0.790</td><td>0.662</td><td>0.680</td></tr><tr><td>scELMo+random emb 0.968</td><td></td><td>0.683</td><td>0.693</td><td>0.680</td></tr><tr><td>scELMo+GPT-3.5</td><td>0.970</td><td>0.769</td><td>0.674</td><td>0.687</td></tr><tr><td>Aorta86</td><td>Accuracy</td><td>Precision</td><td>Recall</td><td>F1</td></tr><tr><td>Zero-shot settings</td><td></td><td></td><td></td><td></td></tr><tr><td>GPT-2 query</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td></tr><tr><td>GPT-4 query</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td></tr><tr><td>scGPT (z)</td><td>0.938</td><td>0.921</td><td>0.894</td><td>0.901</td></tr><tr><td>Geneformer (z)</td><td>0.860</td><td>0.700</td><td>0.600</td><td>0.620</td></tr><tr><td>GenePT-w</td><td>0.870</td><td>0.910</td><td>0.680</td><td>0.720</td></tr><tr><td>GenePT-s</td><td>0.860</td><td>0.700</td><td>0.600</td><td>0.620</td></tr><tr><td>GPTCelltype</td><td>0.340</td><td>0.254</td><td>0.261</td><td>0.228</td></tr><tr><td>PCA</td><td>0.929</td><td>0.923</td><td>0.911</td><td>0.910</td></tr><tr><td>GPT3.5 aa</td><td>0.877</td><td>0.867</td><td>0.678</td><td>0.719</td></tr><tr><td>GPT3.5 wa</td><td>0.877</td><td>0.867</td><td>0.677</td><td>0.718</td></tr><tr><td>Fine-tuning settings</td><td></td><td></td><td></td><td></td></tr><tr><td colspan="5"></td></tr><tr><td>ScGPT</td><td>0.962</td><td>0.938</td><td>0.939</td><td>0.937</td></tr><tr><td>Geneformer</td><td>0.340</td><td>0.087</td><td>0.092</td><td>0.080</td></tr><tr><td>scELMo+GenePT</td><td>0.958</td><td>0.952</td><td>0.940</td><td>0.946</td></tr><tr><td>scELMo+random emb 0.951</td><td></td><td>0.913</td><td>0.874</td><td>0.882</td></tr><tr><td>scELMo+GPT-3.5</td><td>0.957</td><td>0.950</td><td>0.936</td><td>0.942</td></tr><tr><td>PBMC87-90</td><td>Accuracy</td><td>Precision</td><td>Recall</td><td>F1</td></tr><tr><td colspan="5">Zero-shot settings</td></tr><tr><td>GPT-2 query</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td></tr><tr><td>GPT-4 query</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td></tr><tr><td>scGPT (z)</td><td>0.915</td><td>0.781</td><td>0.803</td><td>0.789</td></tr><tr><td>Geneformer (z)</td><td>0.126</td><td>0.128</td><td>0.130</td><td>0.095</td></tr><tr><td>GenePT-w</td><td>0.286</td><td>0.607</td><td>0.270</td><td>0.315</td></tr><tr><td>GenePT-s</td><td>一</td><td>一</td><td></td><td>一</td></tr><tr><td>GPTCelltype</td><td>0.501</td><td>0.387</td><td>0.415</td><td>0.366</td></tr><tr><td>PCA</td><td>0.436</td><td>0.392</td><td>0.278</td><td>0.285</td></tr><tr><td>GPT3.5 aa</td><td>0.190</td><td>0.564</td><td>0.181</td><td>0.230</td></tr><tr><td>GPT3.5 wa</td><td>0.190</td><td>0.562</td><td>0.181</td><td>0.231</td></tr></table>

<table><tr><td colspan="4">Table 1. Continued</td></tr><tr><td colspan="4">82-85 hPancreas Accuracy (↑) Precision (↑) Recall (↑) F1</td></tr><tr><td colspan="4">Fine-tuning settings</td></tr><tr><td>ScGPT</td><td>0.798 0.933</td><td>0.822</td><td>0.807</td></tr><tr><td>Geneformer</td><td>0.235 0.146</td><td>0.147</td><td>0.131</td></tr><tr><td>scELMo+GenePT</td><td>0.919 0.785</td><td>0.823</td><td>0.801</td></tr><tr><td>scELMo+random emb 0.903</td><td>0.854</td><td>0.826</td><td>0.835</td></tr><tr><td>scELMo+GPT-3.5</td><td>0.940 0.955</td><td>0.929</td><td>0.934</td></tr></table>

Parts of the results are directly extracted from GenePT. Here, PCA represents principal-component analysis, and scELMo+random emb represents fine-tuning scELMo with random numbers as meaningless gene embeddings. Average ranks of all methods across datasets are summarized in Figure S6B. The highest score of each metric for each dataset is set in bold.

Table 1 demonstrates that GPT-3.5-derived embeddings exhibit strong zero-shot learning capabilities for cell-type annotation in both the hPancreas and PBMC datasets. Notably, scELMo outperformed GPTCelltype,<sup>53</sup> a method that relies on LLM-extracted marker genes for annotation. We attribute this improvement to GPTCelltype’s dependency on pre-clustering and pseudo-labeling steps prior to LLM-based annotation, which can reduce marker quality—particularly in complex datasets with subtle or overlapping cell-type signatures.

In contrast, scELMo enhances cell representation by directly integrating gene-level LLM embeddings, leading to improved accuracy in cell-level tasks such as annotation. We also found that representing cells using only ranked gene expression or embeddings from GPT-2 or GPT-4 resulted in substantially inferior performance. These observations suggest that while zero-shot cell-type annotation is feasible using LLM-derived gene embeddings, its success is contingent upon the level of batch heterogeneity in the dataset. For example, in the PBMC dataset containing samples from multiple sources, the zero-shot performance lagged behind the results obtained via fine-tuning. Importantly, fine-tuning scELMo’s adaptor with GPT-3.5 or GenePT embeddings yielded performance comparable to state-of-the-art FMs such as scGPT<sup>7</sup> and Geneformer.<sup>8</sup> However, both scGPT and Geneformer require substantially higher computational resources (e.g., NVIDIA A100 GPUs) and longer fine-tuning times,<sup>16</sup> as shown in Figures S10A and S10B. Across all tested datasets, the fine-tuning framework of scELMo consistently outperformed the zero-shot learning framework, with the added benefit of adapting to embeddings from various sources.

Overall, our results underscore that fine-tuning an adaptor model using gene embeddings from LLMs enables accurate, resource-efficient cell-type annotation, making scELMo both practical and scalable for diverse single-cell datasets.

## scELMo for in silico treatment analysis

Computational methods for therapeutic target discovery and drug development have garnered significant interest.<sup>91–93</sup> In this section, we extend the functionality of scELMo by combining its adaptor-based cell-type annotation model with gene embeddings from GPT-3.5 or NCBI to model human diseases and identify candidate therapeutic targets. This represents a novel direction not previously explored in GenePT. Inspired by Geneformer,<sup>8</sup> we fine-tuned our adaptor model on a cell-condition classification task and used the resulting cell embeddings to reveal potential molecular targets. A train-validation split was employed to select the optimal adaptor configuration, and the model was then evaluated by systematically removing DEGs between disease and control conditions to observe changes in cell embedding profiles. A detailed discussion on the role of fine-tuning in this context is provided in Note S5. As shown in Figure 4C, embeddings derived from GPT-3.5 consistently yielded the most accurate results. Specifically, when a candidate therapeutic target was removed, cell embeddings under the disease condition became more similar to those under the control condition— an outcome quantified using cosine similarity between diseasespecific embeddings and the mean embedding of control cells. This direct embedding-based metric enables in silico prioritization of therapeutic targets. We further validated the identified targets using GOEA and literature review, with the findings summarized in Data S2. Overall, these results illustrate how scELMo can facilitate computational disease modeling and target discovery by leveraging LLM-derived gene embeddings and fine-tuned adaptation mechanisms.

We first investigated hypertrophic and dilated cardiomyopathy (HCM and DCM, respectively)<sup>94</sup> using a scRNA-seq dataset derived from human heart tissue.<sup>95</sup> By simulating in silico gene deletions under disease conditions, we identified genes whose removal led to significant shifts in cell embeddings toward the non-failing (NF) control state. These changes were quantified by comparing cosine similarity values before and after in silico deletion. The results, summarized in Figure 4A, show that scELMo identified two putative therapeutic targets for DCM and four for HCM. Notably, gene embeddings derived from both GPT-3.5 and NCBI sources yielded consistent predictions. The in silico silencing of these genes resulted in embedding-level shifts resembling cells under control conditions, suggesting their potential as therapeutic targets. Literature review supports the involvement of several identified genes in cardiomyopathy pathology, including ANKRD1,9<sup>6</sup> EXT1,9<sup>7</sup> NPPB,<sup>98</sup> and TTTY10.<sup>99</sup> In addition, GSN has been validated as a therapeutic target using CRISPR-based approaches<sup>100</sup> and was also recovered by our model, consistent with prior findings.<sup>8</sup> We further validated the functional relevance of the predicted targets via GOEA and IPA. Figures S11A and S11B display enriched pathways—each with at least ten significantly enriched terms ranked by − log(adjusted p value)—while the IPA results are summarized in Figure S11C. These analyses highlight key roles of the selected genes in cardiac muscle contraction, ion transport, and other pathways central to heart physiology, providing biological plausibility for their role in disease modulation. Together, these findings demonstrate the potential of scELMo for in silico therapeutic target discovery by integrating LLM-derived gene embeddings with condition-specific cellular embeddings.

Next, we investigated ascending aortic aneurysm,101 which comprises three distinct disease states. For this analysis, we used the scRNA-seq Aorta dataset and applied the same in silico gene deletion strategy as described above. The resulting changes in cosine similarity between disease and control embeddings are summarized in Figure 4B. Using scELMo, we identified six candidate therapeutic genes for the ascending-only state, two for the ascending-to-descending state, and three for the ascending-with-root-involvement state. These predictions are visualized in Figure 4B. Notably, MT-ATP6 was highlighted as a potential target across states. This mitochondrial gene has previously been linked to variable rates of cell death<sup>102</sup> and neurodegeneration,<sup>103</sup> suggesting that cells in distinct aneurysm states may exhibit differing susceptibilities to degeneration or stress. We further investigated the biological relevance of the selected genes using GOEA, with the results shown in Figures S11C–S11E, and IPA, summarized in Figure S12B. Consistent across analyses, the identified genes were significantly enriched in pathways associated with immune responses. These findings highlight the potential mechanistic links between immune dysregulation and aneurysm progression and underscore the value of scELMo in uncovering gene-disease relationships with clinical relevance.

## scELMo for perturbation analysis

Analyzing the effects of perturbations on cell states using singlecell data is a critical task in modern biology. Since gene embeddings generated by LLMs encode functional information about potential perturbation targets, we sought to investigate how scELMo could be applied to perturbation modeling and analysis. To this end, we focused on three distinct tasks spanning both chemical perturbations<sup>104</sup> and gene-level perturbations (e.g., CRISPR-based perturb-seq).<sup>105</sup> Our strategy was to leverage cell or gene embeddings generated under the zero-shot learning framework of scELMo, either as replacements for or complements to the original inputs of existing perturbation modeling methods. We evaluated three representative tasks: (1) causal factor analysis using CINEMA-OT,<sup>55</sup> (2) gene expression prediction under chemical perturbation using CPA,<sup>56</sup> and (3) gene expression prediction under gene-level perturbation using GEARS.<sup>57</sup> In each case, we assessed the contribution of scELMo by comparing performance using the original model inputs vs. inputs augmented or replaced with scELMo-derived embeddings. Evaluation metrics were consistent with those defined by the respective methods.

CINEMA-OT is a causal learning framework based on optimal transport that separates perturbation effects from intrinsic cellstate effects in scRNA-seq datasets. To evaluate the contribution of our embeddings, we replaced CINEMA-OT’s default input (PCA features) with cell embeddings from scELMo. First, in the intrinsic cell-state (confounder) space where perturbation effects are removed, embeddings from the same cell type should not differ by perturbation cases. Using our cell embeddings as input improved CINEMA-OT’s performance compared with PCA, leading to reduced batch effects for cells of the same type, as shown in Figure 5A. Furthermore, in this setting, GenePT gene embeddings outperformed gene embeddings derived from GPT-3.5. Second, we examined whether gene embeddings alone are sufficient for causal factor analysis across different

A

![](images/page_12_chart_3.jpg)

![](images/page_12_chart_4.jpg)

![](images/page_12_chart_5.jpg)

![](images/page_12_chart_6.jpg)

![](images/page_12_chart_7.jpg)

![](images/page_12_chart_8.jpg)

Figure 4. Results of in silico treatment analysis

A gene is treated as a potential therapeutic target if the change of cosine similarity (CS) by removing the gene is larger than 1e− 4. The reason for setting such a threshold is discussed in the methods. We chose the top 10 DEGs as candidates.

(A) The change of CS by removing different genes in the expression space for hypertrophic (HCM) or dilated cardiomyopathy (DCM) states.

(B) The change of CS by removing different genes in the expression space for ascending aortic aneurysm (ascending only, ascending to descending, and ascending with root).

(C) The accuracy of disease-state annotation under different settings of scELMo. We highlighted the genes detected by both GenePT and scELMo using asterisks (\*) and marked the genes that were discovered by previous research as therapeutic targets using bold type.

cell types. As shown in Figure 5B, relying solely on gene embeddings did not significantly improve the separation of perturbation effects and intrinsic cell states. In contrast, when we integrated both gene-level and cell-type embeddings, the modified CINEMA-OT achieved substantially better separation across perturbation cases. This improvement was supported by Wilcoxon rank sum tests comparing GenePT (default) and scELMo embeddings, yielding significant differences in two datasets (p = 0.031 for both cases).

Moreover, Figures S13A and S13B show that the visualization could also be improved by using the updated embeddings as model input. Figures S13C and S13D show that incorporating the cell embeddings into CINEMA-OT did not affect the analysis of the gene synergy effect, and the difference between the synergy of monocytes and the synergy of other cell types was also obvious. For the causal factor analysis task, using the wa mode did not improve the score. One possible reason is that CINEMA-OT can learn the best representation of cell embeddings with a good start for optimization, so the aa mode is adequate. Therefore, scELMo can improve the performance of CINEMA-OT on the causal factor analysis task by offering another candidate of input data.

![](images/page_13_chart_2.jpg)

B

![](images/page_13_chart_4.jpg)

![](images/page_13_chart_5.jpg)

![](images/page_13_chart_6.jpg)

![](images/page_13_chart_7.jpg)

D

![](images/page_13_chart_9.jpg)

![](images/page_13_chart_10.jpg)

![](images/page_13_chart_11.jpg)

![](images/page_13_chart_12.jpg)

Figure 5. Results of perturbation analysis

(A) Scores of causal factor analysis for the Chang et al. dataset<sup>106,107</sup> based on CINEMA-OT across different input data. We considered four different types of extension. We still use $S _ { b a t c h }$ to represent the levels of perturbation effect removal because we used the metrics for benchmarking batch integration. (B) Scores of causal factor analysis for perturbed PBMC dataset<sup>55</sup> based on CINEMA-OT across different input data.

(C) Scores of gene expression prediction under different perturbation cases based on CPA. We considered four different methods and two datasets.

(D) Scores of gene expression prediction using perturb-seq datasets based on GEARS. We considered three different methods and three datasets.

CPA is a tool based on CVAE to predict the gene expression levels for the OOD samples of scRNA-seq data under chemical perturbations. Here, we combined the gene embeddings from scELMo with the original input dataset and learned a latent space for gene expression prediction. We investigated the contribution of gene embeddings by comparing the R2 score between these two different settings. We computed the R2 score based on the predicted gene expression levels and the observed gene expression levels. Figure 5C shows the performance of CPA under different methods for two datasets. For the CPA example dataset shown on the left, using the cell embeddings from GenePT and GPT-3.5 in the training process slightly improved the average R2 score, while its median value was still lower than the default mode. For the Openproblems dataset<sup>108</sup> shown on the right, using cell embeddings from scGPT, GPT-3.5, and GenePT improved the performance of CPA. Moreover, the R2 score based on combining cell embeddings with CPA had a higher average value and lower variance compared with the default mode. We further performed Wilcoxon rank sum tests for the R2 scores between different conditions and set the significant threshold for p values as 0.05. Based on our computation, the pairs of settings with significant differences include GPT-3.5 aa vs. default $(p = 0.003)$ and GPT-3.5 aa vs. GenePT $(p = 0.002)$ based on the CPA example dataset and GPT-3.5 aa vs. default $(p = 7e - 11)$ and GPT-3.5 wa vs. default $(p = 6e - 12)$ based on the Openproblems dataset. Therefore, scELMo could improve the performance of CPA on the prediction task by introducing the cell embeddings into the training process.

GEARS is a tool based on GNNs<sup>109</sup> to predict the gene expression levels for perturb-seq-based datasets. Here, we combined the gene embeddings from scELMo with the original gene embeddings of GEARS to learn the predicted value of target genes. We studied the contribution of gene embeddings by comparing the PCCs and MSEs between the default settings and updated settings when all genes were considered and when only DEGs were considered. The results are summarized in Figures 5D and S14A. For both Replogle<sup>110</sup> and Dixit<sup>105</sup> datasets, scELMo based on gene embeddings from GPT-3.5 outperformed the default settings as well as scELMo based on gene embeddings from GenePT and scGPT, supported by the comparisons based on all the metrics. For the Dixit dataset, using gene embeddings from GPT-3.5 obviously improved the gene expression prediction made by GEARS for both the all-genes case and the DEGs case. By considering the four datasets (Dixit, Norman,111 Adamson,112 and Replogle<sup>110</sup>) together, we performed a Wilcoxon rank sum test between the PCC and the PCC\_DEG of scELMo and the default mode, and the improvement of scELMo was significant $(p = 0.027)$ Furthermore, we also simulated datasets with different numbers of cells based on the Dixit dataset to test the robustness and consistency of our improvement, inspired by Wenteler et al.<sup>113</sup> Figure S14B shows that scELMo has an overall better performance as well as a lower variance compared with the default mode. Therefore, we believe that the introduction of gene embeddings from LLMs can also contribute to perturbation effect prediction by incorporating more knowledge about perturbed genes.

## DISCUSSION

Modeling genetic and cellular functionality is a central challenge in computational biology. Traditionally, biological questions are addressed by designing targeted experiments. However, the advent of FMs has introduced a complementary paradigm that offers generalized, data-driven tools capable of addressing a wide range of known and unforeseen biological questions. In the context of single-cell data analysis, many recent efforts have focused on developing large-scale pre-trained models, often referred to as FMs, and validating them across diverse downstream tasks. While such models demonstrate competitive performance, it is often difficult to identify tasks that truly require resource-intensive pre-training and fine-tuning pipelines.<sup>16</sup> This raises questions about the necessity and efficiency of such approaches. Motivated by GenePT, we explored an alternative strategy for building FMs in single-cell biology—leveraging the generative and representational capabilities of LLMs to produce meaningful feature- and cell-level embeddings. These embeddings can be used directly for unsupervised tasks, such as clustering and batch effect correction, or can be combined with taskspecific models to enhance their performance in supervised settings. Both strategies are unified within the scELMo framework. Importantly, the gene embeddings generated by scELMo are robust to stochasticity, as demonstrated in Figure S15, where downstream performances exhibit low variance across different random seeds. Furthermore, accessing LLM-derived embeddings (e.g., via GPT-3.5) does not require substantial computational resources, making this approach highly cost effective. The comprehensive results presented here highlight the capability of scELMo to address a range of biological questions efficiently, without the need for extensive pre-training.

For scELMo under the zero-shot learning framework, we could utilize cell embeddings to perform clustering and batch effect correction. These contributions are based on the fact that embeddings from the text description of features in single-cell datasets are good for representing biological concepts or functions. We also discussed the factors that could affect the performance of generating meaningful cell embeddings, including the approach to computing the average embeddings, the number of cells in one dataset, the number of features we need, and other factors. We showed that such embeddings could be used for multi-omics data analysis, which illustrates the power of using LLMs as tools for incorporating prior information to enhance task-specific analysis.

Considering the limitations of the zero-shot learning framework, we also proposed a fine-tuning framework for scELMo. By combining the feature embeddings from GPT-3.5 with a light-structured neural network, we could use the embeddings to annotate cell types with performance similar to those of FMs that require many more resources for pre-training and fine-tuning. Moreover, scELMo can also be used for detecting novel therapeutic targets by examining the change of embeddings corresponding to the removal of certain genes, supported by related biological experiments. We could also directly incorporate the cell embeddings or feature embeddings with task-specific models for better performance in modeling the data with perturbation. In silico treatment analysis and perturbation analysis are two challenging and important tasks with cell-level knowledge, which further support the potential of scELMo and related work.

We provide the following guidelines for users interested in applying scELMo. For unsupervised tasks such as clustering and batch effect correction, we recommend using the wa mode, as it more effectively incorporates quantitative gene expression information. In contrast, the aa mode is better suited for perturbation analysis, where the contribution of individual features is more evenly distributed. The rationale behind these recommendations is elaborated in the methods. Both embedding strategies—wa and aa—can be effectively applied to celltype annotation and in silico treatment analysis. We encourage users to consider enriching their analyses by integrating relevant metadata embeddings based on the specific biological context and task requirements. Finally, we encourage the community to further explore and expand the capabilities of scELMo, particularly in novel or underexplored domains of single-cell and systems biology, as its modular design lends itself well to broad and creative applications.

However, scELMo also has the following limitations. Firstly, the rapid development of LLMs likely leads to embeddings better than GPT-3.5. With a more powerful LLM, we will have a better representation of features and cells. Secondly, LLMs could not generate meaningful information for genes that were recently discovered or analyzed. Although GPT-3.5 does not make up concepts for genes, the lack of knowledge still presents a question for the application of scELMo. This shortcoming might limit the performance of applying scELMo for low-resource biological data, such as cells from patients with rare diseases. Finally, extracting features from other biomedical data, such as GWAS<sup>114</sup> or scATAC-seq<sup>115</sup> data, will be difficult since the number of features for these data is quite large.

Looking ahead, we aim to develop a comprehensive database containing textual descriptions and corresponding embeddings of biological features generated by multiple LLMs. Such a resource would enable broader application of scELMo, including its use in OOD prediction tasks, such as those handled by models such as CPA. To further address limitations observed in perturbation modeling, we plan to incorporate additional contextual information—such as perturbation-specific annotations of target genes—and explore improved evaluation metrics tailored to perturbation-related analyses. In parallel, we aim to investigate more efficient strategies for developing gene-specific LLMs, which may allow for even richer contextual embeddings with reduced resource demands. Given that scELMo is intrinsically compatible with arbitrary biomedical datasets in tabular formats, we believe its use can be generalized to a variety of domains beyond single-cell analysis. We anticipate that future extensions of scELMo will continue to unlock novel applications and insights across computational biology and related fields.

## RESOURCE AVAILABILITY

## Lead contact

Further information and requests for resources and reagents should be directed to and will be fulfilled by the lead contact, Prof. Hongyu Zhao ([hongyu.zhao@yale.edu](mailto:hongyu.zhao@yale.edu)).

## Materials availability

This study did not generate new or unique reagents.

## Data and code availability

The code of scELMo can be found at [https://github.com/HelloWorldLTY/scELMo](https://github.com/HelloWorldLTY/scELMo) and has been archived at Zenodo.<sup>116</sup> The license is a MIT license. To generate the text descriptions and embeddings, we rely on the API of OpenAI. To run scELMo, we rely on the Yale High-performance Computing Center (YCRC) and utilize one NVIDIA A5000 GPU with up to 30 GB RAM for fine-tuning. We utilize the bigmem node with up to 1,000 GB RAM for analysis, and the minimal RAM requirement to analyze ∼1,000,000 cells is 70 GB.

We did not generate new sequencing datasets in this project. The feature embeddings used in this manuscript can be downloaded through the scELMo embedding library.<sup>117</sup> All of the data used in this study can be downloaded<sup>18,55,57,77–79,87–90,95,106,108,110,118,119</sup> using the following links:

• [https://github.com/JackieHanLab/TOSICA](https://github.com/JackieHanLab/TOSICA)

• [https://drive.google.com/drive/folders/](https://drive.google.com/drive/folders/1LgFvJqWNq9BqHbuxB2tYf62kXs9KqL4t)

[1LgFvJqWNq9BqHbuxB2tYf62kXs9KqL4t](https://drive.google.com/drive/folders/1LgFvJqWNq9BqHbuxB2tYf62kXs9KqL4t)

• [https://academic.oup.com/bioinformatics/article/38/16/3942/6623406](https://academic.oup.com/bioinformatics/article/38/16/3942/6623406)

• [https://www.biorxiv.org/content/10.1101/2022.05.09.490241v2.abstract](https://www.biorxiv.org/content/10.1101/2022.05.09.490241v2.abstract)

• [https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139369](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139369)

• [https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174072](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174072)

• [https://www.nature.com/articles/s41591-021-01329-2](https://www.nature.com/articles/s41591-021-01329-2)

• [https://www.nature.com/articles/s41591-023-02327-2](https://www.nature.com/articles/s41591-023-02327-2)

• [https://www.nature.com/articles/s41586-020-2797-4](https://www.nature.com/articles/s41586-020-2797-4)

• [https://www.nature.com/articles/s41586-022-04817-8](https://www.nature.com/articles/s41586-022-04817-8)

• [http://projects.sanderlab.org/scperturb/datavzrd/scPerturb\_vzrd\_v1/dataset\_info/index\_1.html](http://projects.sanderlab.org/scperturb/datavzrd/scPerturb_vzrd_v1/dataset_info/index_1.html)

• [https://github.com/vandijklab/CINEMA-OT/tree/main](https://github.com/vandijklab/CINEMA-OT/tree/main)

• [https://www.kaggle.com/competitions/open-problems-single-cell-perturbations](https://www.kaggle.com/competitions/open-problems-single-cell-perturbations)

• [https://cellxgene.cziscience.com/e/3faad104-2ab8-4434-816d-474d8d2641db.cxg/](https://cellxgene.cziscience.com/e/3faad104-2ab8-4434-816d-474d8d2641db.cxg/)

• [https://www.nature.com/articles/s41587-023-01905-6](https://www.nature.com/articles/s41587-023-01905-6)

• [https://www.sciencedirect.com/science/article/pii/S0092867422005979?via%3Dihub](https://www.sciencedirect.com/science/article/pii/S0092867422005979?via%3Dihub)

The download links and data statistics of all data are summarized in Data S3. The source data of the presented figures are available in Data S4.

## ACKNOWLEDGMENTS

We thank Gefei Wang and Chen Lin for the suggestions on datasets. We thank Mingze Dong for helpful discussions. We also acknowledge ChatGPT for helping us revise the text. This project is supported in part by NIH grants U24HG012108 and U01HG013840.

## AUTHOR CONTRIBUTIONS

T.L. designed this study. T.L., X.L., and Y.C. designed the model. T.L., T.C., and W.Z. ran all the experiments. T.L. and H.Z. wrote the manuscript. H.Z. supervised this work. We did not use AI tools to write this manuscript.

## DECLARATION OF INTERESTS

The authors declare no competing interests.

## SUPPLEMENTAL INFORMATION

Supplemental information can be found online at [https://doi.org/10.1016/j.patter.2025.101431](https://doi.org/10.1016/j.patter.2025.101431).

Received: May 2, 2025 Revised: August 20, 2025 Accepted: November 6, 2025 Published: January 30, 2026

## REFERENCES

1. [Wu, J., Yang, S., Zhan, R., Yuan, Y., Chao, L.S., and Wong, D.F. (2025). A Survey on LLM-Generated Text Detection: Necessity, Methods, and Future Directions. Comput. Linguist. 51, 275–338](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref1).

2. Zhao, W.X., Zhou, K., Li, J., Tang, T., Wang, X., Hou, Y., Min, Y., Zhang, B., Zhang, J., Dong, Z., et al. (2023). A survey of large language modelspreprint at arXiv. [https://doi.org/10.48550/arXiv.2303.18223](https://doi.org/10.48550/arXiv.2303.18223).

3. [Zhou, C., Li, Q., Li, C., Yu, J., Liu, Y., Wang, G., Zhang, K., Ji, C., Yan, Q., He, L., et al. (2025). A comprehensive survey on pretrained foundation models: A history from bert to chatgpt. Int. J. Mach. Learn. Cybern. 16, 9851–9915](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref3).

4. Nguyen, E., Poli, M., Faizi, M., Thomas, A. W., Wornow, M., Birch-Sykes, C., Massaroli, S., Patel, A., Rabideau, C. M., Bengio, Y., et al. (2023). ‘‘HyenaDNA: Long-Range Genomic Sequence Modeling at Single Nucleotide Resolution’’. Thirty-seventh Conference on Neural Information Processing Systems.

5. Marin, F. I., Teufel, F., Horlacher, M., Madsen, D., Pultz, D., Winther, O., and Boomsma, W. (2024). ‘‘BEND: Benchmarking DNA Language Models on Biologically Meaningful Tasks’’. The Twelfth International Conference on Learning Representations.

6. [Fan, Y., Li, Y., Ding, J., and Li, Y. (2024). GFETM: Genome Foundation-Based Embedded Topic Model for scATAC-seq Modeling. In Research in Computational Molecular Biology, J. Ma, ed. (Cham: Springer Nature Switzerland), pp. 314–319](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref6).

7. [Cui, H., Wang, C., Maan, H., Pang, K., Luo, F., Duan, N., and Wang, B. (2024). scGPT: toward building a foundation model for single-cell multi-omics using generative AI. Nat. Methods 21, 1470–1480](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref7).

8. [Theodoris, C.V., Xiao, L., Chopra, A., Chaffin, M.D., Al Sayed, Z.R., Hill, M.C., Mantineo, H., Brydon, E.M., Zeng, Z., Liu, X.S., and Ellinor, P.T. (2023). Transfer learning enables predictions in network biology. Nature 618, 616–624](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref8).

9. [Yang, F., Wang, W., Wang, F., Fang, Y., Tang, D., Huang, J., Lu, H., and Yao, J. (2022). scBERT as a large-scale pretrained deep language model for cell type annotation of single-cell RNA-seq data. Nat. Mach. Intell. 4, 852–866](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref9).

10. [Han, X., Zhou, Z., Fei, L., Sun, H., Wang, R., Chen, Y., Chen, H., Wang, J., Tang, H., Ge, W., et al. (2020). Construction of a human cell landscape at single-cell level. Nature 581, 303–309](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref10).

11. [Saliba, A.-E., Westermann, A.J., Gorski, S.A., and Vogel, J. (2014). Single-cell RNA-seq: advances and future challenges. Nucleic Acids Res. 42, 8845–8860](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref11).

12. [Cheung, R.K., and Utz, P.J. (2011). CyTOF—the next generation of cell detection. Nat. Rev. Rheumatol. 7, 502–503](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref12).

13. [Stoeckius, M., Hafemeister, C., Stephenson, W., Houck-Loomis, B., Chattopadhyay, P.K., Swerdlow, H., Satija, R., and Smibert, P. (2017). Simultaneous epitope and transcriptome measurement in single cells. Nat. Methods 14, 865–868](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref13).

14. [Karemaker, I.D., and Vermeulen, M. (2018). Single-cell DNA methylation profiling: technologies and biological applications. Trends Biotechnol. 36, 952–965](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref14).

15. [Hao, M., Gong, J., Zeng, X., Liu, C., Guo, Y., Cheng, X., Wang, T., Ma, J., Zhang, X., and Song, L. (2024). Large-scale foundation model on singlecell transcriptomics. Nat. Methods 21, 1481–1491](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref15).

16. Liu, T., Li, K., Wang, Y., Li, H., and Zhao, H. (2024). Evaluating the Utilities of Foundation Models in Single-cell Data Analysis. bioRxiv. [https://doi.org/10.1101/2023.09.08.555192](https://doi.org/10.1101/2023.09.08.555192).

17. [Kedzierska, K.Z., Crawford, L., Amini, A.P., and Lu, A.X. (2025). Zeroshot evaluation reveals limitations of single-cell foundation models. Genome Biol. 26, 101](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref17).

18. [Chen, Y., and Zou, J. (2025). Simple and effective embedding model for single-cell biology built from chatgpt. Nat. Biomed. Eng. 9, 483–493](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref18).

19. [Wheeler, D.L., Barrett, T., Benson, D.A., Bryant, S.H., Canese, K., Chetvernin, V., Church, D.M., DiCuccio, M., Edgar, R., Federhen, S., et al. (2007). Database resources of the national center for biotechnology information. Nucleic Acids Res. 35, D5–D12](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref19).

20. Shevlane, T. (n.d.). ‘‘Structured Access: An Emerging Paradigm for Safe AI Deployment’’. The Oxford Handbook of AI Governance. Oxford University Press. isbn: 9780197579329. [https://doi.org/10.1093/oxfordhb/9780197579329.013.39.eprint](https://doi.org/10.1093/oxfordhb/9780197579329.013.39.eprint): [https://academic.oup.com/book/0/chapter/355438814/chapter-ag-pdf/54874439/book\_41989\_ section\_355438814.ag.pdf](https://academic.oup.com/book/0/chapter/355438814/chapter-ag-pdf/54874439/book&tnqh_x005C;_41989&tnqh_x005C;_section&tnqh_x005C;_355438814.ag.pdf).

21. [Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J.D., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. (2020). Language models are few-shot learners. Adv. Neural Inf. Process. Syst. 33, 1877–1901](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref21).

22. OpenAI (2023). GPT-4 Technical Reportpreprint at arXiv. [https://doi.org/10.48550/arXiv.2303.08774](https://doi.org/10.48550/arXiv.2303.08774).

23. Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., Rozière, B., Goyal, N., Hambro, E., Azhar, F., et al. (2023). Llama: Open and Efficient Foundation Language Modelspreprint at arXiv. [https://doi.org/10.48550/arXiv.2302.13971](https://doi.org/10.48550/arXiv.2302.13971).

24. Xiao, L., and Chen, X. (2023). Enhancing LLM with Evolutionary Fine Tuning for News Summary Generation. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2307.02839](https://doi.org/10.48550/arXiv.2307.02839).

25. [Jawahar, G., Abdul-Mageed, M., Lakshmanan, L., and Ding, D. (2024). LLM Performance Predictors are good initializers for Architecture Search. In Findings of the Association for Computational Linguistics ACL 2024, L.-W. Ku, A. Martins, and V.S. Bangkok, eds. (Association for Computational Linguistics), pp. 10540–10560](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref25).

26. [Kumar, V., Gleyzer, L., Kahana, A., Shukla, K., and Karniadakis, G.E. (2023). MYCRUNCHGPT: A LLM ASSISTED FRAMEWORK FOR SCIENTIFIC MACHINE LEARNING. J. Mach. Learn. Model. Comput. 4, 41–72](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref26).

27. [Varghese, J., and Chapiro, J. (2023). ChatGPT: The transformative influence of generative AI on science and healthcare. J. Hepatol. 80, 977–980](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref27).

28. [Peters, M., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., and Zettlemoyer, L. (2018). Deep Contextualized Word Representations. In Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, 1, M. Walker, H. Ji, and A. Stent, eds. (New Orleans, Louisiana: Association for Computational Linguistics), pp. 2227–2237. Long Papers](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref28).

29. [Wolf, F.A., Angerer, P., and Theis, F.J. (2018). SCANPY: large-scale single-cell gene expression data analysis. Genome Biol. 19, 15](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref29).

30. [Chu, S.-K., Zhao, S., Shyr, Y., and Liu, Q. (2022). Comprehensive evaluation of noise reduction methods for single-cell RNA sequencing data. Brief. Bioinform. 23, bbab565](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref30).

31. Gao, Y., Myers, S., Chen, S., Dligach, D., Miller, T.A., Bitterman, D., Churpek, M., and Afshar, M. (2024). When Raw Data Prevails: Are Large Language Model Embeddings Effective in Numerical Data Representation for Medical Machine Learning Applications? In Findings of the Association for Computational Linguistics: EMNLP 2024, Y. Al-Onaizan, M. Bansal, and Y.-N. Chen, eds. (Miami, Florida, USA: Association for Computational Linguistics), pp. 5414–5428. [https://doi.org/10.18653/v1/2024.findings-emnlp.311](https://doi.org/10.18653/v1/2024.findings-emnlp.311).

32. [Chen, T., Kornblith, S., Norouzi, M., and Hinton, G. (2020). ‘‘A Simple Framework for Contrastive Learning of Visual Representations’’. International Conference on Machine Learning (PMLR), pp. 1597–1607](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref32).

33. Musgrave, K., Belongie, S., and Lim, S.-N. (2020). PyTorch Metric Learningpreprint at arXiv. [https://doi.org/10.48550/arXiv.2008.09164](https://doi.org/10.48550/arXiv.2008.09164).

34. Agarap, A.F. (2018). Deep Learning Using Rectified Linear Units (ReLU)preprint at arXiv. [https://doi.org/10.48550/arXiv.1803.08375](https://doi.org/10.48550/arXiv.1803.08375).

35. [Harris, C.R., Millman, K.J., Van Der Walt, S.J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N.J., et al. (2020). Array programming with NumPy. Nature 585, 357–362](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref35).

36. [Ashburner, M., Ball, C.A., Blake, J.A., Botstein, D., Butler, H., Cherry, J.M., Davis, A.P., Dolinski, K., Dwight, S.S., Eppig, J.T., et al. (2000). Gene ontology: tool for the unification of biology. Nat. Genet. 25, 25–29](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref36).

37. [Gene Ontology Consortium, Aleksander, S.A., Balhoff, J., Carbon, S., Cherry, J.M., Drabkin, H.J., Ebert, D., Feuermann, M., Gaudet, P.,](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref37) [Harris, N.L., et al. (2023). The gene ontology knowledgebase in 2023. Genetics 224, iyad031](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref37).

38. [Fang, Z., Liu, X., and Peltz, G. (2023). GSEApy: a comprehensive package for performing gene set enrichment analysis in Python. Bioinformatics 39, btac757](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref38).

39. Krä mer, A., Green, J., Pollard, J., Jr., and Tugendreich, S. (2014). Causal [analysis approaches in ingenuity pathway analysis. Bioinformatics 30, 523–530](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref39).

40. [Gayoso, A., Steier, Z., Lopez, R., Regier, J., Nazor, K.L., Streets, A., and Yosef, N. (2021). Joint probabilistic modeling of single-cell multi-omic data with totalVI. Nat. Methods 18, 272–282](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref40).

41. [Zhu, B., Chen, S., Bai, Y., Chen, H., Liao, G., Mukherjee, N., Vazquez, G., McIlwain, D.R., Tzankov, A., Lee, I.T., et al. (2023). Robust single-cell matching and multimodal analysis using shared and distinct features. Nat. Methods 20, 304–315](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref41).

42. Papineni, K., Roukos, S., Ward, T., and Zhu, W.-J. (2002). ‘‘Bleu: a method for automatic evaluation of machine translation’’. Proceedings of the 40th annual meeting of the Association for Computational Linguistics, 311–318.

43. [Freitag, M., Foster, G., Grangier, D., Ratnakar, V., Tan, Q., and Macherey, W. (2021). Experts, errors, and context: A large-scale study of human evaluation for machine translation. Transactions of the Association for Computational Linguistics 9, 1460–1474](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref43).

44. Luecken, M.D., Bü ttner, M., Chaichoompu, K., Danese, A., Interlandi, M., Mü ller, M.F., Strobl, D.C., Zappia, L., Dugas, M., Colomé-Tatché , M., and [Theis, F.J. (2022). Benchmarking atlas-level data integration in single-cell genomics. Nat. Methods 19, 41–50](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref44).

45. [Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., et al. (2011). Scikit-learn: Machine learning in Python. the Journal of machine Learning research 12, 2825–2830](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref45).

46. [Virtanen, P., Gommers, R., Oliphant, T.E., Haberland, M., Reddy, T., Cournapeau, D., Burovski, E., Peterson, P., Weckesser, W., Bright, J., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. Nat. Methods 17, 261–272](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref46).

47. Suzgun, M., and Kalai, A.T. (2024). Meta-Prompting: Enhancing Language Models with Task-Agnostic Scaffoldingpreprint at arXiv. [https://doi.org/10.48550/arXiv.2401.12954](https://doi.org/10.48550/arXiv.2401.12954).

48. [Kiselev, V.Y., Kirschner, K., Schaub, M.T., Andrews, T., Yiu, A., Chandra, T., Natarajan, K.N., Reik, W., Barahona, M., Green, A.R., and Hemberg, M. (2017). SC3: consensus clustering of single-cell RNA-seq data. Nat. Methods 14, 483–486](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref48).

49. [Lopez, R., Regier, J., Cole, M.B., Jordan, M.I., and Yosef, N. (2018). Deep generative modeling for single-cell transcriptomics. Nat. Methods 15, 1053–1058](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref49).

50. [Korsunsky, I., Millard, N., Fan, J., Slowikowski, K., Zhang, F., Wei, K., Baglaenko, Y., Brenner, M., Loh, P.-r., and Raychaudhuri, S. (2019). Fast, sensitive and accurate integration of single-cell data with Harmony. Nat. Methods 16, 1289–1296](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref50).

51. [Haghverdi, L., Lun, A.T.L., Morgan, M.D., and Marioni, J.C. (2018). Batch effects in single-cell RNA-sequencing data are corrected by matching mutual nearest neighbors. Nat. Biotechnol. 36, 421–427](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref51).

52. [Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., and Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI blog 1, 9](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref52).

53. [Hou, W., and Ji, Z. (2024). Assessing GPT-4 for cell type annotation in single-cell RNA-seq analysis. Nat. Methods 21, 1462–1465](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref53).

54. [Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), J. Burstein, C. Doran, and T. Solorio, eds. (Minneapolis, Minnesota: Association for Computational Linguistics), pp. 4171–4186](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref54).

55. [Dong, M., Wang, B., Wei, J., de O Fonseca, A.H., Perry, C.J., Frey, A., Ouerghi, F., Foxman, E.F., Ishizuka, J.J., Dhodapkar, R.M., and van Dijk, D. (2023). Causal identification of single-cell experimental perturbation effects with CINEMA-OT. Nat. Methods 20, 1769–1779](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref55).

56. [Lotfollahi, M., Klimovskaia Susmelj, A., De Donno, C., Hetzel, L., Ji, Y., Ibarra, I.L., Srivatsan, S.R., Naghipourfar, M., Daza, R.M., Martin, B., et al. (2023). Predicting cellular responses to complex perturbations in high-throughput screens. Mol. Syst. Biol. 19, e11517](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref56).

57. [Roohani, Y., Huang, K., and Leskovec, J. (2023). Predicting transcriptional outcomes of novel multigene perturbations with gears. Nat. Biotechnol. 42, 927–935](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref57).

58. [Landa, B., Zhang, T.T.C.K., and Kluger, Y. (2022). Biwhitening reveals the rank of a count matrix. SIAM J. Math. Data Sci. 4, 1420–1446](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref58).

59. [Cuturi, M. (2013). Sinkhorn distances: Lightspeed computation of optimal transport. Adv. Neural Inf. Process. Syst. 26](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref59).

60. [Petukhova, A., Matos-Carvalho, J.P., and Fachada, N. (2025). Text clustering with large language model embeddings. International Journal of Cognitive Computing in Engineering 6, 100–108](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref60).

61. [Keraghel, I., Morbieu, S., and Nadif, M. (2024). ‘‘Beyond Words: A Comparative Analysis of LLM Embeddings for Effective Clustering’’. International Symposium on Intelligent Data Analysis (Springer), pp. 205–216](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref61).

62. [Asudani, D.S., Nagwani, N.K., and Singh, P. (2023). Impact of word embedding models on text analytics in deep learning environment: a review. Artif. Intell. Rev. 56, 1–81](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref62).

63. [Cao, Z.-J., and Gao, G. (2022). Multi-omics single-cell data integration and regulatory inference with graph-linked embedding. Nat. Biotechnol. 40, 1458–1466](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref63).

64. Huang, K., Lopez, R., Hü tter, J.-C., Kudo, T., Rios, A., and Regev, A. [(2024). ‘‘Sequential Optimal Experimental Design of Perturbation Screens Guided by Multi-Modal Priors’’. International Conference on Research in Computational Molecular Biology (Springer), pp. 17–37](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref64).

65. Zhang, Y., Li, Y., Cui, L., Cai, D., Liu, L., Fu, T., Huang, X., Zhao, E., Zhang, Y., Chen, Y., et al. (2023). Siren’s Song in the AI Ocean: A Survey on Hallucination in Large Language Modelspreprint at arXiv. [https://doi.org/10.48550/arXiv.2309.01219](https://doi.org/10.48550/arXiv.2309.01219).

66. Jiang, A.Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D.S., Casas, D. de las, Bressand, F., Lengyel, G., Lample, G., Saulnier, L., et al. (2023). Mistral 7Bpreprint at arXiv. [https://doi.org/10.48550/arXiv.2310.06825](https://doi.org/10.48550/arXiv.2310.06825).

67. [Luo, R., Sun, L., Xia, Y., Qin, T., Zhang, S., Poon, H., and Liu, T.-Y. (2022). BioGPT: generative pre-trained transformer for biomedical text generation and mining. Brief. Bioinform. 23, bbac409](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref67).

68. [Anthropic, A. (2023). Model Card and Evaluations for Claude Models (Anthropic Blog)](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref68).

69. Anil, R., Dai, A.M., Firat, O., Johnson, M., Lepikhin, D., Passos, A., Shakeri, S., Taropa, E., Bailey, P., Chen, Z., et al. (2023). PaLM 2 Technical Reportpreprint at arXiv. [https://doi.org/10.48550/arXiv.2305.10403](https://doi.org/10.48550/arXiv.2305.10403).

70. [Hao, Y., Hao, S., Andersen-Nissen, E., Mauck, W.M., Zheng, S., Butler, A., Lee, M.J., Wilk, A.J., Darby, C., Zager, M., et al. (2021). Integrated analysis of multimodal single-cell data. Cell 184, 3573–3587.e29](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref70).

71. [Safran, M., Dalah, I., Alexander, J., Rosen, N., Iny Stein, T., Shmoish, M., Nativ, N., Bahir, I., Doniger, T., Krug, H., et al. (2010). GeneCards Version 3: the human gene integrator. Database 2010, baq020](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref71).

72. [Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q.V., Zhou, D., et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. Adv. Neural Inf. Process. Syst. 35, 24824–24837](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref72).

73. [Martin, F.J., Amode, M.R., Aneja, A., Austine-Orimoloye, O., Azov, A.G., Barnes, I., Becker, A., Bennett, R., Berry, A., Bhai, J., et al. (2023). Ensembl 2023. Nucleic Acids Res. 51, D933–D941](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref73).

74. [Soneson, C., and Robinson, M.D. (2018). Bias, robustness and scalability in single-cell differential expression analysis. Nat. Methods 15, 255–261](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref74).

75. [Armingol, E., Officer, A., Harismendy, O., and Lewis, N.E. (2021). Deciphering cell–cell interactions and communication from gene expression. Nat. Rev. Genet. 22, 71–88](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref75).

76. McInnes, L., Healy, J., Saul, N., and Großberger, L. (2018). UMAP: Uniform Manifold Approximation and Projection. J. Open Source Softw. 3, 861. [https://doi.org/10.21105/joss.00861](https://doi.org/10.21105/joss.00861).

77. [Stephenson, E., Reynolds, G., Botting, R.A., Calero-Nieto, F.J., Morgan, M.D., Tuong, Z.K., Bach, K., Sungnak, W., Worlock, K.B., Yoshida, M., et al. (2021). Single-cell multi-omics analysis of the immune response in COVID-19. Nat. Med. 27, 904–916](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref77).

78. Sikkema, L., Ramı´rez-Suá stegui, C., Strobl, D.C., Gillett, T.E., Zappia, L., [Madissoon, E., Markov, N.S., Zaragosi, L.-E., Ji, Y., Ansari, M., et al. (2023). An integrated cell atlas of the lung in health and disease. Nat. Med. 29, 1563–1577](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref78).

79. [Litvinukova �](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref79) ´ , M., Talavera-Ló pez, C., Maatz, H., Reichart, D., Worth, C.L., [Lindberg, E.L., Kanda, M., Polanski, K., Heinig, M., Lee, M., et al. (2020). Cells of the adult human heart. Nature 588, 466–472](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref79).

80. [Miao, Z., Humphreys, B.D., McMahon, A.P., and Kim, J. (2021). Multi-omics integration in the age of million single-cell data. Nat. Rev. Nephrol. 17, 710–724](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref80).

81. [Zeng, H. (2022). What is a cell type and how to define it? Cell 185, 2739–2755](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref81).

82. [Baron, M., Veres, A., Wolock, S.L., Faust, A.L., Gaujoux, R., Vetere, A., Ryu, J.H., Wagner, B.K., Shen-Orr, S.S., Klein, A.M., et al. (2016). A single-cell transcriptomic map of the human and mouse pancreas reveals inter-and intra-cell population structure. Cell Syst. 3, 346–360.e4](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref82).

83. Muraro, M.J., Dharmadhikari, G., Grü n, D., Groen, N., Dielen, T., Jansen, [E., Van Gurp, L., Engelse, M.A., Carlotti, F., de Koning, E.J.P., and van Oudenaarden, A. (2016). A single-cell transcriptome atlas of the human pancreas. Cell Syst. 3, 385–394.e3](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref83).

84. [Xin, Y., Kim, J., Okamoto, H., Ni, M., Wei, Y., Adler, C., Murphy, A.J., Yancopoulos, G.D., Lin, C., and Gromada, J. (2016). RNA sequencing of single human islet cells reveals type 2 diabetes genes. Cell Metab. 24, 608–615](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref84).

85. [Lawlor, N., George, J., Bolisetty, M., Kursawe, R., Sun, L., Sivakamasundari, V., Kycia, I., Robson, P., and Stitzel, M.L. (2017). Single-cell transcriptomes identify human islet cell signatures and reveal cell-type–specific expression changes in type 2 diabetes. Genome Res. 27, 208–222](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref85).

86. [Li, Y., Ren, P., Dawson, A., Vasquez, H.G., Ageedi, W., Zhang, C., Luo, W., Chen, R., Li, Y., Kim, S., et al. (2020). Single-cell transcriptome analysis reveals dynamic cell populations and differential gene expression patterns in control and aneurysmal human aortic tissue. Circulation 142, 1374–1388](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref86).

87. [Wang, Y., Liu, T., and Zhao, H. (2022). ResPAN: a powerful batch correction model for scRNA-seq data through residual adversarial networks. Bioinformatics 38, 3942–3949](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref87).

88. [Pullin, J.M., and McCarthy, D.J. (2024). A comparison of marker gene selection methods for single-cell RNA sequencing data. Genome Biol. 25, 56](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref88).

89. [Granja, J.M., Klemm, S., McGinnis, L.M., Kathiria, A.S., Mezger, A., Corces, M.R., Parks, B., Gars, E., Liedtke, M., Zheng, G.X.Y., et al. (2019). Single-cell multiomic analysis identifies regulatory programs in mixed-phenotype acute leukemia. Nat. Biotechnol. 37, 1458–1465](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref89).

90. Wilk, A.J., Lee, M.J., Wei, B., Parks, B., Pi, R., Martı´nez-Coló n, G.J., [Ranganath, T., Zhao, N.Q., Taylor, S., Becker, W., et al. (2021). Multi-omic profiling reveals widespread dysregulation of innate immunity and hematopoiesis in COVID-19. J. Exp. Med. 218, e20210582](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref90).

91. [Li, Y.Y., An, J., and Jones, S.J.M. (2011). A computational approach to finding novel targets for existing drugs. PLoS Comput. Biol. 7, e1002139](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref91).

92. [Kumar, R., and Saha, P. (2022). A review on artificial intelligence and machine learning to improve cancer management and drug discovery. International Journal for Research in Applied Sciences and Biotechnology 9, 149–156](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref92).

93. [Abdelazim, M.A., Nasr, M.M., and Ead, W.M. (2020). A survey on classification analysis for cancer genomics: Limitations and novel opportunity in the era of cancer classification and Target Therapies. Ann. Trop. Med. Public Health 23, 24](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref93).

94. [Spudich, J.A. (2014). Hypertrophic and dilated cardiomyopathy: four decades of basic research on muscle lead to potential therapeutic approaches to these devastating genetic diseases. Biophys. J. 106, 1236–1249](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref94).

95. [Chaffin, M., Papangeli, I., Simonson, B., Akkad, A.-D., Hill, M.C., Arduini, A., Fleming, S.J., Melanson, M., Hayat, S., Kost-Alimova, M., et al. (2022). Single-nucleus profiling of human dilated and hypertrophic cardiomyopathy. Nature 608, 174–180](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref95).

96. [Pagiatakis, C., and Di Mauro, V. (2021). The emerging role of epigenetics in therapeutic targeting of cardiomyopathies. Int. J. Mol. Sci. 22, 8721](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref96).

97. [Fang, C., Lv, Z., Yu, Z., Wang, K., Xu, C., Li, Y., and Wang, Y. (2022). Exploration of dilated cardiomyopathy for biomarkers and immune microenvironment: Evidence from RNA-seq. BMC Cardiovasc. Disord. 22, 320](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref97).

98. [Feng, Y., Cai, L., Hong, W., Zhang, C., Tan, N., Wang, M., Wang, C., Liu, F., Wang, X., Ma, J., et al. (2022). Rewiring of 3D chromatin topology orchestrates transcriptional reprogramming and the development of human dilated cardiomyopathy. Circulation 145, 1663–1683](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref98).

99. [Balashanmugam, M.V., Shivanandappa, T.B., Nagarethinam, S., Vastrad, B., and Vastrad, C. (2019). Analysis of differentially expressed genes in coronary artery disease by integrated microarray analysis. Biomolecules 10, 35](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref99).

100. [Barrangou, R., and Doudna, J.A. (2016). Applications of CRISPR technologies in research and beyond. Nat. Biotechnol. 34, 933–941](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref100).

101. [Davies, R.R., Kaple, R.K., Mandapati, D., Gallo, A., Botta, D.M., Jr., Elefteriades, J.A., and Coady, M.A. (2007). Natural history of ascending aortic aneurysms in the setting of an unreplaced bicuspid aortic valve. Ann. Thorac. Surg. 83, 1338–1344](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref101).

102. [Moreno-Loshuertos, R., Movilla, N., Marco-Brualla, J., Soler-Agesta, R.,](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref102) Ferreira, P., Enrı´quez, J.A., and Ferná ndez-Silva, P. (2023). A Mutation in [Mouse MT-ATP6 Gene Induces Respiration Defects and Opposed Effects on the Cell Tumorigenic Phenotype. Int. J. Mol. Sci. 24, 1300](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref102).

103. [Stendel, C., Neuhofer, C., Floride, E., Yuqing, S., Ganetzky, R.D., Park,](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref103) J., Freisinger, P., Kornblum, C., Kleinle, S., Schö ls, L., et al. (2020). [Delineating MT-ATP6-associated disease: From isolated neuropathy to early onset neurodegeneration. Neurol. Genet. 6, e393](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref103).

104. [Lotfollahi, M., Wolf, F.A., and Theis, F.J. (2019). scGen predicts singlecell perturbation responses. Nat. Methods 16, 715–721](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref104).

105. [Dixit, A., Parnas, O., Li, B., Chen, J., Fulco, C.P., Jerby-Arnon, L., Marjanovic, N.D., Dionne, D., Burks, T., Raychowdhury, R., et al. (2016). Perturb-Seq: dissecting molecular circuits with scalable singlecell RNA profiling of pooled genetic screens. cell 167, 1853–1866.e17](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref105).

106. [Green, T.D., Peidli, S., Shen, C., Gross, T., Min, J., Garda, S., Taylor-King,](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref106) J.P., Marks, D.S., Luna, A., Blü thgen, N., et al. (2022). scPerturb: [Information Resource for Harmonized Single-Cell Perturbation Data](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref106) [(NeurIPS 2022 Workshop on Learning Meaningful Representations of Life)](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref106).

107. [Chang, M.T., Shanahan, F., Nguyen, T.T.T., Staben, S.T., Gazzard, L., Yamazoe, S., Wertz, I.E., Piskol, R., Yang, Y.A., Modrusan, Z., et al. (2022). Identifying transcriptional programs underlying cancer drug response with TraCe-seq. Nat. Biotechnol. 40, 86–93](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref107).

108. [Szałata, A., Benz, A., Cannoodt, R., Cortes, M., Fong, J., Kuppasani, S., Lieberman, R., Liu, T., Mas-Rosario, J.A., Meinl, R., et al. (2024). A benchmark for prediction of transcriptomic responses to chemical perturbations across cell types. Adv. Neural Inf. Process. Syst. 37, 20566–20616](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref108).

109. Kipf, T. N. and Welling, M. (2017). ‘‘Semi-Supervised Classification with Graph Convolutional Networks’’. International Conference on Learning Representations.

110. [Replogle, J.M., Saunders, R.A., Pogson, A.N., Hussmann, J.A., Lenail, A., Guna, A., Mascibroda, L., Wagner, E.J., Adelman, K., Lithwick-Yanai, G., et al. (2022). Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. Cell 185, 2559–2575.e28](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref110).

111. [Norman, T.M., Horlbeck, M.A., Replogle, J.M., Ge, A.Y., Xu, A., Jost, M., Gilbert, L.A., and Weissman, J.S. (2019). Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. Science 365, 786–793](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref111).

112. Adamson, B., Norman, T.M., Jost, M., Cho, M.Y., Nuñ ez, J.K., Chen, [Y., Villalta, J.E., Gilbert, L.A., Horlbeck, M.A., Hein, M.Y., et al. (2016). A multiplexed single-cell CRISPR screening platform enables systematic dissection of the unfolded protein response. Cell 167, 1867–1882.e21](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref112).

113. [Wenteler, A., Occhetta, M., Branson, N., Curean, V., Huebner, M., Dee, W., Connell, W., Chung, S.P., Hawkins-Hooker, A., Ektefaie, Y., et al. (2025). PertEval-scFM: Benchmarking Single-Cell Foundation Models for Perturbation Effect Prediction. Forty-second International Conference on Machine Learning](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref113).

114. [Visscher, P.M., Brown, M.A., McCarthy, M.I., and Yang, J. (2012). Five years of GWAS discovery. Am. J. Hum. Genet. 90, 7–24](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref114).

115. [Mimitou, E.P., Lareau, C.A., Chen, K.Y., Zorzetto-Fernandes, A.L., Hao, Y., Takeshima, Y., Luo, W., Huang, T.-S., Yeung, B.Z., Papalexi, E., et al. (2021). Scalable, multimodal profiling of chromatin accessibility, gene expression and protein levels in single cells. Nat. Biotechnol. 39, 1246–1258](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref115).

116. Liu, T. (2025). scELMo. Zendo. [https://doi.org/10.5281/zenodo.17298922](https://doi.org/10.5281/zenodo.17298922).

117. (2025). scELMo embedding library. Zendo. [https://doi.org/10.5281/zen-odo.17517204](https://doi.org/10.5281/zenodo.17517204).

118. [Chen, J., Xu, H., Tao, W., Chen, Z., Zhao, Y., and Han, J.-D.J. (2023). Transformer for one stop interpretable cell type annotation. Nat. Commun. 14, 223](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref118).

119. [CZI Cell Science Program, Abdulla, S., Aevermann, B., Assis, P., Badajoz, S., Bell, S.M., Bezzi, E., Cakir, B., Chaffer, J., Chambers, S., et al. (2025). CZ CELLxGENE Discover: a single-cell data platform for scalable exploration, analysis and modeling of aggregated data. Nucleic Acids Res. 53, D886–D900](http://refhub.elsevier.com/S2666-3899%2825%2900279-X/sref119).