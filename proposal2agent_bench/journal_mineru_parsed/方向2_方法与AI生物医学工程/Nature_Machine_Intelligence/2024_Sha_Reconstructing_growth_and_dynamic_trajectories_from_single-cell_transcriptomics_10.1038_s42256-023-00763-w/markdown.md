**Article**

[https://doi.org/10.1038/s42256-023-00763-w](https://doi.org/10.1038/s42256-023-00763-w)

# Reconstructing growth and dynamic trajectories from single-cell transcriptomics data

Received: 8 February 2023

Accepted: 25 October 2023

Published online: 30 November 2023

Check for updates

**Yutong Sha  1, Yuchi Qiu  2, Peijie Zhou**<strong><sup>1</sup></strong> **& Qing Nie  1,3,4**

Time-series single-cell RNA sequencing (scRNA-seq) datasets provide unprecedented opportunities to learn dynamic processes of cellular systems. Due to the destructive nature of sequencing, it remains challenging to link the scRNA-seq snapshots sampled at different time points. Here we present TIGON, a dynamic, unbalanced optimal transport algorithm that reconstructs dynamic trajectories and population growth simultaneously as well as the underlying gene regulatory network from multiple snapshots. To tackle the high-dimensional optimal transport problem, we introduce a deep learning method using a dimensionless formulation based on the Wasserstein–Fisher–Rao (WFR) distance. TIGON is evaluated on simulated data and compared with existing methods for its robustness and accuracy in predicting cell state transition and cell population growth. Using three scRNA-seq datasets, we show the importance of growth in the temporal inference, TIGON’s capability in reconstructing gene expression at unmeasured time points and its applications to temporal gene regulatory networks and cell–cell communication inference.

Single-cell RNA sequencing (scRNA-seq) methods offer a systematic and scalable approach to observing dynamics by sampling cells at different times<sup>1</sup>. However, cells are killed during sequencing and time-series scRNA-seq only provides unpaired snapshots. As a result, the cell lineage relationship or cell trajectory between different sequenced times is missing and gene expression dynamics of individual cells are not traceable. Lineage tracing combined with scRNA-seq can reveal clonal relationships; however, it lacks single-cell resolution and is limited to in vitro in most cases<sup>2–6</sup>.

Pseudotime orders cells along differentiation trajectories, based on the assumption that developmentally related cells share similarities in gene expression<sup>7–11</sup>. RNA velocity utilizes the spliced-to-unspliced mRNA ratio to infer the cell transition direction<sup>12</sup>. Population balance analysis employs spectral graph theory to represent gene expression dynamics when the cellular system is under steady state<sup>13</sup>. The dynamical systems approach provides a natural way for reconstructing trajectory and velocity<sup>14,15</sup>. CoSpar infers a transition map by using additional experimental temporal clonal information<sup>16</sup>. Dynamo reconstructs continuous velocity fields of cell transitions by modelling unspliced and spliced counts from time-resolved metabolic labelling data<sup>17</sup>. PRESCIENT learns differentiation landscapes by modelling cell differentiation as diffusion<sup>18</sup>. MuTrans utilizes multiscale reduction to quantify attractors and their transition probabilities in snapshot data, as well as constructing a low-dimensional dynamical manifold<sup>19</sup>. However, these methods usually assume stationarity or equilibrium<sup>19,20</sup>, and cannot capture temporally evolving dynamics, such as development. The Fokker–Planck equation can be used for cell population dynamics<sup>21</sup>, but it is challenging to infer the parameters and solve the equations efficiently.

Optimal transport (OT), a classic mathematical theory on transporting masses between two distributions<sup>22</sup>, has been recently used for time-series scRNA-seq measurements. Waddington-OT considers cells drawn from a probability distribution in gene expression space and uses OT to infer transport plans between two consecutive time points<sup>23</sup>. Another formulation of OT, known as dynamic OT, where the addition of time gives an alternative interpretation with links to fluid dynamics, surprisingly leads to a convex optimization problem<sup>24</sup>. TrajectoryNet connects dynamic OT and continuous normalizing flows to infer continuous paths of cellular dynamics<sup>25</sup>. MIOFlow uses a geodesic autoencoder (AE) and a multiscale manifold distance to learn stochastic dynamics of snapshots by implementing OT flows on a data manifold<sup>26</sup>.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Department of Mathematics, University of California, Irvine, Irvine, CA, USA. Department of Mathematics, Michigan State University, East Lansing, MI, USA. <sup>3</sup>Department of Developmental and Cell Biology, University of California, Irvine, Irvine, CA, USA. <sup>4</sup>The NSF-Simons Center for Multiscale Cell Fate Research, University of California, Irvine, Irvine, CA, USA.  e-mail: [qnie@uci.edu](mailto:qnie@uci.edu)</span></small>

![](images/page_1_image_0.jpg)

Fig. 1 | Illustrative diagram of TIGON. a, Illustrative graph of cell lineage dynamics which involves cell growth, transition and GRNs. b, The continuous cellular dynamics are described by a time-dependent density ρ(x,t). The input of time-series scRNA-seq snapshots generates density ρ at discrete time points. c, The density ρ is governed by a partial differential equation involving velocity v and growth g that are modelled by two neural networks. DL, deep learning. d,e, Outputs and downstream analysis of TIGON. d, Top left, velocity, where each dot represents a cell coloured by collection time and length of arrow denotes the

magnitude of the velocity. Top right, trajectory of each cell. Bottom left, gene regulatory matrix of a selected cell or cell type. Bottom right, GRN, where the pointed arrows (blunt arrows) denote positive (negative) regulation from the source gene to the target gene and the width denotes regulatory strength. e, Left, inferred values of growth g are represented by colour. The red arrow denotes the gradient of g with its length corresponding to the magnitude. Right, the gradient of g determines the contributions of genes to the growth changes. Growth-related genes are selected based on those with the largest gradient.

In such a model, the concept of velocity is introduced to describe the instantaneous change in gene expression over time for each cell. Because cell populations may change in time due to cell division and cell death (Fig. 1a), a growth term that captures such net change may be needed in the model. It is increasingly clear that without incorporating growth, the inferred dynamics for cell trajectory are often incomplete and less accurate<sup>13,27,28</sup>. Pioneering works, such as Waddington-OT and PRESCIENT, utilize growth hallmark gene expression to approximate growth<sup>18,23</sup>. However, the knowledge bases such as the Kyoto Encyclopedia of Genes and Genomes (KEGG)<sup>29</sup> and Gene Ontology (GO)<sup>30</sup> may provide distinct gene lists and the inferred growth exhibits considerable dependence on database-selection, as demonstrated in the present study. TrajectoryNet is the first method to consider growth/ death by incorporating it as a separate discrete static unbalanced OT model in the continuous setting<sup>25</sup>. Despite these advances, models and computational tools that can incorporate both gene expression velocity of each cell and cell population growth simultaneously are currently lacking.

Here we propose TIGON (Trajectory Inference with Growth via Optimal transport and Neural network) that infers cell velocity, growth and cellular dynamics by connecting unpaired time-series single-cell transcriptomics data. TIGON is a dynamic, unbalanced OT model. The method is based on Wasserstein–Fisher–Rao (WFR) distance, generalizing OT to measures of different masses<sup>31–33</sup>. The approach consists of three unique features: (1) a dynamic unbalanced OT model that can simultaneously capture the velocity of gene expression for each cell and the cell population over time, (2) a mesh-free, dimensionless formulation based on WFR distance that is readily solvable by neural ordinary differential equations (ODEs) and (3) inference of temporal, causal gene regulatory networks (GRNs) and growth-related genes.

Through a simulated gene regulatory model, we show the utility of TIGON in modelling cell velocity and growth in a unified framework by comparing it to the balanced dynamic OT model. We further test and compare TIGON on three time-series systems including a lineage tracing dataset with bifurcation, an epithelial-to-mesenchymal transition (EMT) dataset and an induced pluripotent stem cell (iPSC) differentiation dataset with bifurcation. TIGON accurately recovers the velocity, trajectory and growth of cells, in addition to inferring temporal GRNs and cell–cell communication.

## Results

## Overview of TIGON

In the model, a group of cells is described by a time-dependent density $\rho ( x ,   t )$ , where $\rho ( x , t )$ is the distribution of cell number over gene expression state x at a time t. The gene expression state $x \in \mathbb { R } ^ { d }$ is in the d-dimensional gene expression space $\mathbb { R } ^ { d }$ . Time-series scRNA-seq data is used to generate density functions at the given discrete time points: $\rho _ { i } = \rho ( x , t _ { i } ) , i = 1 , 2 , \cdots , l$ T using a Gaussian mixture model (Fig. 1b and Methods). The deep learning-based method in TIGON reconstructs ρ(x,t), by interpolating the input time-series densities $\rho _ { i }$ using a hyperbolic partial differential equation (Fig. 1c):<sup>13,21,28,31,32</sup>

$$
\begin{array} { r } { \partial _ { t } \rho \left( x , t \right) + \nabla \cdot \left( \mathbf { v } \left( x , t \right) \rho \left( x , t \right) \right) = \pmb { g } \left( x , t \right) \rho \left( x , t \right) . } \end{array}\tag{1}
$$

The convection term ∇⋅(v(x,t)ρ(x,t)) describes the transport of cell density, and the velocity $\mathbf { v } \left( x , t \right) \in \mathbb { R } ^ { d }$ describes the instantaneous change of gene expression for cells in gene expression state x at time t (Fig. 1d). The growth term, $, g ( x , t )$ , describes the instantaneous population change (Fig. 1e). The velocity and growth together determine the cell density dynamics. Equation (1) is solved using unbalanced OT by optimizing the WFR cost $\begin{array} { l } { \dot { \mathrm { ~ 3 1 , 3 2 } } , } \\ { \mathrm { ~ \quad ~ } , } \end{array}$

$$
W _ { 0 , T } = T \int \displaylimits _ { 0 } ^ { T } \int \displaylimits _ { \mathbb { R } ^ { d } } \Bigl ( \left| \mathbf { v } \left( x , t \right) \right| ^ { 2 } + \alpha \left| g \left( x , t \right) \right| ^ { 2 } \Bigr ) \rho \left( x , t \right) \mathrm { d } x \; \mathrm { d } t .\tag{2}
$$

The WFR distance was previously used for a fluid system utilizing quadratic Wasserstein and Fisher–Rao metrics to describe kinetic energy and energy of growth, respectively<sup>31</sup>. Solving equation (1) and minimizing objective function in equation (2) require computing high-dimensional integrals in gene expression space. To deal with the high dimensionality, we obtain a dimensionless formulation for the WFR-based dynamic unbalanced OT problem in equation (2) (Lemma and Theorem in Methods). Briefly, two neural networks are used to approximate velocity $\mathbf { v } ( x , t )   \approx   N N _ { 1 } ( x , t )$ and growth $g ( x , t ) \approx N N _ { 2 } ( x , t )$ (Fig. 1c). The formulation results in a system of ODEs, which is then solved and optimized by neural $\mathrm { { \bf O D E s } ^ { 3 4 - \hat { 3 6 } } }$ (Methods).

For cell trajectories, TIGON tracks the dynamics from progenitor to descendant state by integrating along the velocity field (Fig. 1d). The gene analysis describes how the state variable x (genes) interact and contribute to velocity and growth. This can be conducted at single-cell resolution or cell-type level by averaging the quantities over a group of cells to reduce randomness and enhance inference robustness. The GRN is constructed in a directed, signed and weighted graph with self-regulation from the regulatory matrix using the Jacobian of velocity $\stackrel { - } { J = \left\{ \frac { \partial \mathbf { v } _ { i } } { \partial x _ { j } } \right\} _ { i , j = 1 } ^ { d } }$ , where $\frac { \partial \mathbf { v } _ { i } } { \partial x _ { j } }$ describes the regulatory strength from source j-th gene to target i-th gene (Fig. 1d). In GRN, directions of edges illustrate the regulatory relation between source and target genes, and signs associated with these edges represent positive or negative regulation—activation or inhibition, respectively—that occurs between genes. The contribution of each gene to growth is assessed from the gradient of growth $\begin{array} { r } { \nabla g = \left\{ \frac { \partial g } { \partial x _ { j } } \right\} _ { j = 1 } ^ { d } } \end{array}$ . The gradient of growth describes growth potential in the gene expression space, with the top ones defined as growth-related genes (Fig. 1e).

Each cell in the data usually contains thousands of genes. To efficiently use the TIGON method, we first perform dimension reduction, including uniform manifold approximation and projection (UMAP), principal component analysis (PCA) and an AE (Methods), to project the original data onto a low-dimensional space. The methods PCA and AE are reversible and differentiable, allowing for the direct approximation of the gradient of growth and computation of the regulatory matrix (Supplementary Note 1). TIGON requires the cell population at the measured time points as the input. When no prior information is given about cell population, we assume the cell population is represented by the number of cells collected at each time (Methods).

## Benchmark on a three-gene model

We first tested various functionalities of TIGON and performed comparisons with several other existing methods for trajectory inference or GRN inference. We used an in-silico stochastic model based on a three-gene GRN, which consists of three cell states (Fig. 2a and Methods). The simulation generates two groups of cells with distinct cell dynamics (Supplementary Fig. 1a). One group of cells with highly expressed gene C remains static over time, illustrating a quiescent state that is vital for maintaining tissue balance. Another group of cells, initially in state A, undergoes a transition to state B. During transition, gene B upregulates cell division to enhance population growth.

Using five snapshots of simulated data (Supplementary Fig. 1a), TIGON identifies two groups of cells (Fig. 2b) and growth (Fig. 2c) that are consistent with the ground truth (Supplementary Fig. 1a,b). The velocity and gradient of growth show consistent directions and potentials of cells under transition from state A to state B, indicating the cooperative effects between velocity and growth in governing cellular dynamics (Fig. 2b,c). The gene analysis identifies gene B as the only gene that upregulates growth (Fig. 2d), and reconstructs the cell-type specific GRNs for cells under transition from A state to B state (Fig. 2e,f and Supplementary Fig. 2a,b). For cells undergoing transition, gene A and gene B are found to strongly inhibit each other, while gene C shows negligible regulatory strengths and unchanged expression near zero. TIGON correctly identifies the toggle-switch interactions between gene A and B.

Next, we compared TIGON with three OT-based trajectory inference methods (Fig. 2g–i). As the transition cells divide, the ratio of transition cells over quiescent cells increases (Supplementary Fig. 1c). Because of the incorporation of growth and velocity, TIGON accurately captures the dynamics of trajectories and the cell population ratios. The balanced OT, formed by removing the growth term g from TIGON, fails to predict the stationary quiescent cells, and consequently, a false transition is observed to compensate for changes in cell population (Fig. 2g and Supplementary Fig. 1c). On the other hand, two other balanced OT-based models, TrajectoryNet<sup>25</sup> and MIOFlow<sup>26</sup>, successfully circumvent the false transition by employing different objective functions and additional regularization terms (Supplementary Fig. 1d,e). However, their computed velocity shows disorganized directions with large magnitudes in the quiescent state or the late stage of transition state. Moreover, they show a relatively unchanged population ratio, which is inconsistent with the ground truth (Supplementary Fig. 1c). Overall, TIGON achieves better accuracy in predicting velocity and the ratio of cell population between two groups (Fig. 2h,i), whereas TrajectoryNet has better accuracy in trajectory prediction (Supplementary Fig. 1f and Supplementary Notes 2 and 3). Furthermore, we made comparisons with single-cell pseudotime methods through the standard metrics<sup>9</sup> used in the benchmark (Supplementary Fig. 1g and Supplementary Notes 2 and 3).

Finally, we compared GRNs inferred between TIGON and 12 other GRN inference methods (Supplementary Notes 2 and 3). Specifically, the 11 methods implemented in BEELINE<sup>37</sup> and CellOracle<sup>38</sup> were included for comparison. Among these 13 methods, TIGON and CellOracle are the only two methods that consider both causal effects and cell-type specific GRNs, while TIGON allows more complete network architecture, including the self-regulation for a gene (Fig. 2j, Supplementary Fig. 3 and Supplementary Table 1). Together, we found that in both the area under the precision-recall curve and the receiver operating characteristic curve (AUROC), two metrics used in BEE-LINE benchmark for classifying directed edges in GRN, TIGON has the highest values. In addition, TIGON achieves the second and third highest value in the Pearson and Spearman correlations, respectively, in predicting the weights of GRN’s edges with directions and signs.

![](images/page_3_image_0.jpg)

![](images/page_3_image_3.jpg)

![](images/page_3_image_4.jpg)

![](images/page_3_chart_5.jpg)

g

h

![](images/page_3_image_8.jpg)

j

![](images/page_3_chart_10.jpg)

![](images/page_3_chart_11.jpg)

![](images/page_3_chart_12.jpg)

Fig. 2 | TIGON’s performance on three-gene simulated data. a, Illustrative diagram of the GRN of the three-gene model. b,c, Cellular dynamics for cells sampled at time = 0. b, Velocity and trajectory of cells. For each cell, its velocity is represented by black arrows, and its dynamic trajectory is represented by the grey curve. Here 20 randomly sampled cells from initial density at time = 0 are shown. c, Values of growth and gradient of growth. For each cell, the colour denotes its values of growth, and the red arrow shows its gradient of growth. At each time point, 100 sampled cells are shown. d–f, Gene analysis for transition cells at time = 5. d, Gradient of growth. e, Regulatory matrix. f, GRN displayed in a form of weighted directed graph. Pointed arrows (blunt arrows) denote the activation (inhibition) from the source gene at the starting point to the target gene at the end point. Width of lines denotes the regulatory strength. g, Velocity

and trajectory inference from balanced OT by moving the growth term in TIGON. Identical 20 cells at time = 0 are selected as in b. h,i, Comparisons between TIGON and OT-based trajectory inference methods measured by accuracy in velocity predictions (h), and accuracy in predicting ratio of cell population (i) between transition cells and quiescent cells. The accuracy is measured by the m.s.e. The error bars show one standard deviation above and below the mean for each method from n = 5 independent repeats. Scatter plots show the accuracy from each repeat. j, Comparison of GRN inference methods. GRNs are calculated for transition cells at time = 0, 10, 20, …, 40. Barplots show the average GRN edge classification accuracy over these time points quantified by the area under precision-recall curve (AUPRC). Functionalities of each method are summarized in a rectangular box on the top of the bar.

**Model predictions align with lineage tracing experiments** We applied TIGON to a temporal scRNA-seq dataset in mouse hematopoiesis using a lineage tracing technique<sup>39</sup>. This dataset uses additional barcodes to track clones over time where cells at the same clone are descendants of the same progenitor cell at day 0, providing information for trajectories and growth of cells (Methods).

Following the original study<sup>39</sup>, we pick cells in clones committing to neutrophils (Neu) and monocytes (M) fates at day 2, 4 and 6 (Fig. 3a). The data was first projected to the reduced two force-directed layouts (SPRING plots) after batch correction among different experiments. A bifurcation is clearly observed where early stage progenitor cells differentiate into Neu and Mo fates (Fig. 3a). Regarding the differentiation tendency, the reconstructed instantaneous cell transition velocity shows that bifurcation potentials are already detected at the early stage (day 2), becoming stronger at the later stages. At the final stage (day 6), the majority of cells commit their fates while continuing to move toward the distal end in each bifurcation branch. The trajectory analysis further demonstrates the bifurcation by tracking differentiation of each cell (Fig. 3b). To examine the predicted growth (Fig. 3c), we used shared clonal lineage barcodes to construct the ground truth growth for comparison (Fig. 3d, Methods and Supplementary Note 2). The Spearman and Pearson correlation between inferred growth and ground truth growth have the values of 0.44 and 0.62, respectively.

![](images/page_4_image_0.jpg)

![](images/page_4_chart_1.jpg)

![](images/page_4_chart_4.jpg)

Fig. 3 | TIGON’s performance on the lineage tracing dataset. a–c, The data is visualized in force-directed layouts (SPRING plots). Cellular dynamics inference for velocity (a), trajectory (b) and growth and gradient of growth (c). a,b, Solid dots are cells predicted by TIGON where 20 cells were initially sampled from the density at day 2 and their snapshots at three time points are shown in different colours. The circles denote all observed cells from the scRNA-seq data. c, A total of 100 cells randomly sampled from densities at each time point for days 2, 4 and 6 are shown. d, Comparison between values of growth at day 2 and day 4 inferred by clonal barcode and TIGON in SPRING plots. Boxplots show distributions of growth for 5,210 cells in a five-number summary, where the centre line shows the median, the upper and lower limits of the box which show the IQR, spanning

from the 25th to the 75th percentiles, and upper and lower whiskers show the maximum and the minimum. e, Fate probability for Neu fate estimations for day 2 cells using different methods that are listed from left to right in two rows: clonal fate probability from lineage barcode, TIGON, TrajectoryNet, MIOFlow, population balance analysis (PBA), Waddington-OT (WOT) and FateID. The clonal fate probability is taken as the ground truth for comparison. f, Barplots show accuracy in predicting clonal fate probability using (top) Pearson correlation and (bottom) the AUROC. The error bar for TIGON shows one standard deviation above and below the mean from n = 21 independent repeats. Scatter plots show the accuracy from each repeat.

Next, we compared TIGON with other trajectory inference methods. The lineage tracing data tracks trajectories for clones of cells, while the computational methods infer trajectories for individual cells. Thus, the experiments cannot directly provide ground truth for computed trajectories. Instead we compared the fate probabilities for each cell between experiment and computations. We calculated the experimental clonal fate probability for each clone at day 2, based on the proportion of their descendant cells committing to Neu fate for that clone<sup>39</sup>. Similarly, the fate probability, defined on each cell at day 2 from computational methods, is the proportion of its descendant cells committed to Neu fate (Supplementary Note 2).

The clonal fate probabilities exhibit binary-like behaviours for cells at day 2 (Fig. 3e). The fate probability from TIGON shows a similar pattern with clonal fate probability. Unlike clonal fate probability, cells with two distinct fates predicted by TIGON are well-separated. Such binary-like fate probability is also captured by TrajectoryNet<sup>25</sup> and MIOFlow<sup>26</sup>. In contrast, three approaches used in the original study<sup>39</sup>: population balance analysis (PBA)<sup>13</sup>, Waddington-OT (WOT)<sup>23</sup> and FateID<sup>40</sup>, all fail to capture such binary-like behaviour. In particular cells away from the branching point show uncertain fates with fate probability around 0.5 (Fig. 3e). TIGON and MIOFlow show at least a 5% higher Pearson correlation with the ground truth clonal fate probability than those three approaches, and at least a 7% higher AUROC in fate classification with a threshold 0.5 (Fig. 3f).

## Reconstructing cellular dynamics in EMT

We next applied TIGON to a time-series scRNA-seq dataset from an A549 cancer cell line, in which cells were exposed to TGFB1 to induce EMT at the first five time points<sup>41</sup>. Cells collected at different time points were cultured in vitro with the identical initial cell numbers so that the numbers of cells collected at different time points directly represent the dynamics of cell population. We trained an AE with a ten-dimensional latent space, and used the latent space as the input for TIGON. To visualize outputs, we further projected the ten-dimensional latent space to two-dimensional UMAP. The time-series data indicates the early stage epithelial cells differentiate into intermediate state and then the final mesenchymal state (Fig. 4a). The inferred trajectories show similar transition dynamics. The reconstructed gene expression space from the latent space via AE shows decreasing expression level for two epithelial (E) markers (CDH1 and CLDN1) and increasing values for four mesenchymal (M) markers (VIM, CDH2, FN1 and MMP2) over time, indicating that TIGON can reconstruct dynamic gene expression (Fig. 4c, Supplementary Fig. 4a and Supplementary Note 1). Moreover, the patterns of TIGON-inferred growth exhibit higher values at the intermediate stage compared to the epithelial (E) or mesenchymal (M) stage (Fig. 4b), aligning with the previously reported strong stemness in intermediate stage cells<sup>42,43</sup>.

We further study GRNs involving in those two E markers and four M markers. Inhibitions from E markers to M markers were observed, especially to VIM and FN1 (Fig. 4d,e and Supplementary Fig. 4b,c). To study the temporal causal effects of transcription factors (TFs) on their target genes, we found that SNAI1, a canonical TF in EMT, exhibits positive regulation on VIM and FN1 (Fig. 4f). This finding aligns with the results of a previous study<sup>44</sup>. More potential target genes of SNAI1 were predicted from our GRN analysis (Fig. 4f and Supplementary Fig. 4d). To study the growth-related genes (Fig. 4g), we found that five out of the top ten growth-related genes are involved in cell growth reported in the UniProtKB database<sup>45</sup>. Specifically, they are ANGPTL4, JUNB, C2orf82, NMB and B4GALT1. Interestingly, B4GALT1 has been reported to be involved in epithelial cell proliferation<sup>45</sup>.

The inferred cellular dynamics provide single-cell gene expression levels at the unmeasured time points (Methods). Here we used CellChat<sup>46</sup> to explore the cell–cell communication changes between E, M and intermediate state over time. At day 1, there is a noticeable upregulation in the COLLAGEN, FN1, SPP1 and LAMININ signalling pathways (Fig. 4h,i). An interesting observation is that COLLAGEN and SPP1 are downregulated at day 2, followed by upregulation at day 3, which contrasts with the downward trend perceived when considering the original measurement points (days 1, 3 and 7). Specifically, the COLLAGEN outgoing strength from the intermediate state decreases on day 2, then its outgoing strength from the M state increases on day 3

**Fig. 4 | TIGON’s performance on the EMT scRNA-seq dataset.** Results were obtained from a ten-dimensional latent space from AE. a,b, Visualization of TIGON’s outputs on UMAP space. a, Trajectories of 20 cells that are initially sampled from the density at 0 h, where solid dots show their snapshots at five time points. Circles show the observed cells from the scRNA-seq data. b, Values of growth for all observed cells. c, Trajectories and velocity for cells at gene expression space. Identical cells in a are shown in c. d,e, Regulatory matrix (d) and GRN (e) for six EMT marker genes for cells at 8 h. f, Regulatory matrix for top (Supplementary Fig. 5), while SPP1 follows a similar trend. Those cellular communication results require TIGON’s ability to reconstruct information at the unmeasured time points.

To study consistency across different dimension reduction methods, we analysed PCA and AE using two to ten dimensions for TIGON (Supplementary Figs. 6–9 and Supplementary Note 4). In higher dimensions, the computed velocity shows consistent direction, with the value of the cosine similarity greater than or around 0.5 (Supplementary Fig. 7a). As the dimensionality increases, the mean squared error (m.s.e.) for velocity between two different dimensions using the same dimension reduction method diminishes, suggestive of higher consistency (Supplementary Fig. 7b). We then calculated the Pearson correlation of the inferred growth between every pair of different dimension reductions, which yields values around 0.5 or higher (Supplementary Fig. 7c). The Pearson correlation of GRNs remains positive across all dimension reduction methods, exceeding or hovering around 0.5 when the dimension is greater than two (Supplementary Fig. 7d). For the gradient of growth, the correlation is similarly above 0.5 for dimensions greater than two (Supplementary Fig. 7e). Taken together, TIGON yields relatively consistent results across different dimension reductions and a wide range of latent space dimensions.

Last, we compared TIGON with two other trajectory inference methods, MIOFlow<sup>26</sup> and scVelo<sup>12</sup>. Unlike the velocity inferred from TIGON and MIOFlow, the velocity learned from scVelo seems to show unorganized directions, inconsistent with the temporal transition patterns (Fig. 5a–d). While using KEGG annotations of cell cycle and apoptosis genes which were also highly variable in the dataset to estimate growth, an approach described in a previous work<sup>18</sup>, the cells at the final stage achieve highest potential to divide (Fig. 5e,f and Supplementary Note 2). It is different from the experimental observations where smaller numbers of cells were observed at day 7 indicating low dividing potential (Fig. 5e,f)<sup>41</sup>. Using cell cycle and apoptosis genes from GO draws opposite conclusions to KEGG: the growth decreases during EMT. The inferred growth from the GO gene list may better fit with experimental observations. Nonetheless, the estimation of growth from genes highly depends on prior knowledge (for example, gene sets). Without prior knowledge of cell cycle and apoptosis genes, TIGON provides an unbiased approach in learning cell transition and growth.

## Identifying bifurcation of directed differentiation in iPSCs

Finally, we studied single-cell qPCR datasets at eight time points, showing a bifurcation process for differentiation of iPSCs in cardiomyocytes<sup>47</sup> (Fig. 6a,b). The lineage-branching emerges after day 3 suggesting a bifurcation from a progenitor state to either a mesodermal (M) state or an endodermal (En) state.

TIGON reconstructs the instantaneous cell velocity and transition trajectory in driving the bifurcation process (Fig. 6a,b). At the early stages, cells have similar directions of velocity, but the heterogeneity increases over time. At the branching time (day 3), cells show two distinct directions of velocity, and they are segregated into M and En fates, respectively. During differentiation the two groups of cells remain well-separated. Large values of growth were observed near the branching time from day 2 to day 3 (Fig. 6c), suggesting a strong dividing potential at this point.

20 target genes of an EMT TF SNAI1 for cells at 8 h. g, Gradient of growth for top ten growth-related genes for cells at 8 h. h, Barplots of information flow for the four signalling pathways with highest information flow inferred by CellChat. i, Chord diagrams from CellChat for cell–cell communications between epithelial, intermediate and mesenchymal cells at different time points. The inner thinner bar colours represent the targets that receive signal from the corresponding outer bar. The inner bar size is proportional to the signal strength received by the targets.

a

![](images/page_6_image_3.jpg)

![](images/page_6_image_4.jpg)

![](images/page_6_chart_5.jpg)

![](images/page_6_chart_6.jpg)

![](images/page_6_chart_7.jpg)

e

d

![](images/page_6_chart_10.jpg)

![](images/page_6_chart_11.jpg)

f

![](images/page_6_image_13.jpg)

g

![](images/page_6_chart_15.jpg)

![](images/page_6_chart_16.jpg)

h

![](images/page_6_chart_18.jpg)

![](images/page_6_image_20.jpg)

Time

![](images/page_7_image_2.jpg)

![](images/page_7_chart_4.jpg)

![](images/page_7_chart_5.jpg)

![](images/page_7_chart_6.jpg)

Fig. 5 | Comparisons of TIGON with trajectory inference or growth inference methods on the EMT scRNA-seq dataset. Results were obtained from threedimensional UMAP space. a,b, Visualization of TIGON’s outputs. a, Trajectories of 20 cells that are initially sampled from the density at 0 h, where solid dots show their snapshots at five time points. Circles show the observed cells from the scRNA-seq data. b, Values of growth. At each time point, 100 cells are randomly sampled from the density. c, Comparisons of (top) inferred velocity and (bottom) growth. d, Velocity for all observed cells from the scRNA-seq data inferred by (left) TIGON, (middle) MIOFlow and (right) scVelo. e, Values of growth for all

In this system, NANOG, SOX17 and HAND1 are marker genes for stem cells, En state and M state, respectively (Fig. 6d). The inferred GRNs in the three cell types consistently indicate self-activation for all three marker genes and mutual inhibitions between any pair of these marker genes (Fig. 6e–h and Supplementary Fig. 10). Interestingly, the toggle-switch interaction between HAND1 and SOX17, self-activation and mutual inhibition between two genes, was previously reported<sup>47</sup>. We then analysed the contribution of genes to the growth (Fig. 6f). The top five candidates at day 2 are all previously reported as growth-related genes in the UniProtKB database<sup>45</sup>. Specifically, PTCH1 is in a pathway playing a role in cell growth<sup>48</sup>, PDGRA and FSTL1 are growth factors<sup>49,50</sup>, NANOG is a TF involved in embryonic stem cell proliferation<sup>51</sup> and HRT2 promotes the cell growth<sup>52</sup>.

![](images/page_7_chart_9.jpg)

observed cells inferred by (left) TIGON, (middle) KEGG and (right) GO. f, Violin plots for inferred values of growth at different time points: (left) TIGON, (middle) KEGG and (right) GO. The width of the violin plot corresponds to the density of the data, showing a visual representation of the distribution at different growth values. Inside each violin, the white dot shows the median. The thick central bar of the box plot represents the IQR, spanning from the 25th to the 75th percentiles. The thin grey whiskers extend from the IQR to the maximum and minimum values within 1.5 times the IQR. Sample sizes for each time point from day 0 to day 7 are 577, 885, 788, 754 and 129, respectively.

To study the effect of dimension reductions, we further performed TIGON on the top eight principal components (PCs) (Supplementary Fig. 11). We found an ‘elbow’ around eight for the explained variances ratio versus PCs, suggesting that the majority of the information is captured using the first eight PCs (Supplementary Fig. 6f). Similar to the study in four PCs, the bifurcation takes place after day 3 and the largest growth is observed near the branching time from day 2 to day 3. The inferred growth yields a Pearson correlation of around 0.6 or higher (Supplementary Fig. 12e). The three marker genes indicate self-activation and mutual inhibition to each other (Supplementary Fig. 11d,e), suggesting consistent inference of GRNs. The top growth-related genes, such as NOTCH1 and FGF12, are known to be linked to growth, even though their order in the list is different from the study of four PCs.

![](images/page_8_image_2.jpg)

![](images/page_8_chart_3.jpg)

Fig. 6 | TIGON’s performance on the single-cell qPCR iPSC dataset with bifurcation. a–c, Visualization of TIGON’s outputs on first two PCs where TIGON was applied to the first four PCs. a,b, Velocity (a) and trajectories (b) of 20 cells initially sampled from the density at day 0, where solid dots show their snapshots at eight time points. Circles show observed cells from the data. c, Values of growth and gradient of growth. At each time point, 100 cells are randomly sampled from the density. d, Trajectories of cells on gene expression space of

three bifurcation marker genes. e, Regulatory metrices for the three marker genes for cells at (left) day 2, (middle) day 3 with M fate and (right) day 3 with En fate. f, Gradient of growth for top five growth-related genes for cells at day 2.5. g, GRNs for the three marker genes for cells at (left) day 2, (middle) day 3 with M fate and (right) day 3 with En fate. h, GRN for lineage-specific transcription factors for cells at day 2.

## Discussion

TIGON is a deep learning method for extracting dynamical and gene mechanistic information from time-series single-cell transcriptomics data, allowing the coupling between the velocity of gene expression for each cell and the population growth. The dynamic unbalanced OT based on WFR distance shows promise for integrating temporal datasets while capturing cell division and death. As an efficient high-dimensional mesh-free deep learning method for the OT problem, TIGON may have other applications such as time-series single-cell ATAC-seq data or spatial transcriptome data. The computational methods in TIGON for solving dynamic unbalanced OT can be also applied to other areas such as image-image translation<sup>53,54</sup>.

Using reversible dimension reduction is important for TIGON to analyse dynamics of individual genes and their GRNs. Three methods, including AE, PCA and reversible UMAP<sup>55</sup> (Supplementary Fig. 12 and Supplementary Notes 4 and 5), have been examined for various datasets. For gene analysis, reversible and differentiable dimensional reductions are required, such as AE and PCA. The dimension of the latent space usually needs to be greater than two to ensure the accuracy and reliability of results. The ‘elbow’ plot in PCA or a similar plot for reconstruction errors in AE are useful tools to determine an appropriate dimension (Supplementary Fig. 6).

The objective function in TIGON combines reconstruction errors and the cost function in WFR distance<sup>31,32</sup>. TIGON presents an optimal approach by combining short and long-term reconstruction errors to reduce the integration errors at different temporal scales (Supplementary Fig. 13 and Supplementary Note 6). Furthermore, different weights between Wasserstein and Fisher–Rao in WFR can produce consistent outputs ensuring the robustness of TIGON (Supplementary Figs. 14 and Supplementary Note 7).

Traditional mesh-based methods suffer from the curse of dimensionality in solving the high-dimensional dynamic OT problem. For a uniform spatial mesh with N grids at each dimension, the O(Nd) calculation is needed for a d-dimensional system, which is often infeasible for high dimensions. Deep learning frameworks provide an efficient solution to such high-dimensional systems<sup>56</sup>. In this work, we have shown that the dimensionless solver in TIGON can directly solve the OT problem in ten dimensions. Solving a higher-dimensional problem (for example, 10<sup>3</sup>–10<sup>4</sup> dimensions) will likely lead to additional computational challenges, such as stiffness in ODEs and large memory requirements. Development of efficient, stable and accurate numerical solvers<sup>57</sup> coupled with memory-efficient neural ODEs<sup>35</sup> methods may be critical.

Different experiments or techniques in transcriptomics data collection often lead to batch effects for different samples. We either used the low-dimensional representation from the original study where the batch correction has been performed or applied the Seurat protocol to remove batch effects. Since TIGON requires dimension reduction as a preprocessing step, a robust low-dimensional representation of the data is critical. In addition, TIGON requires adequate numbers of cells and time points (Supplementary Fig. 15 and Supplementary Note 8). Moreover, a small variance for the initial cell density is necessary to capture gene expression or low-dimensional space (Supplementary Fig. 16).

Cell populations may change over time due to cell division and death, which is important to include in the dynamical modelling of scRNA-seq data<sup>13,58</sup>. TIGON provides a fully unbiased approach to infer growth without the need for a preselected list of growth genes. The positive cosine similarity between velocity and gradient of growth in the transition cells in our study shows important synergy between growth and transition that needs to be considered in the model (Supplementary Fig. 17 and Supplementary Note 9).

Prior knowledge may be further considered to improve model accuracy<sup>25</sup>. For example, cells with different levels of potency may be identified by cell annotation to incorporate growth heterogeneity using different regularizations. RNA velocity may be added to constrain the transition velocity, and unspliced counts information may be useful to regularize the gene regulatory functions<sup>59</sup>. While TIGON reconstructs velocity and growth simultaneously, other important factors, such as signals from the microenvironment and communication among cells, may be important to include. Direct incorporation of cell–cell communication in the model remains challenging, particularly, for a large number of interactive cells in the high-dimensional gene expression space<sup>60,61</sup>. Applications of cell–cell communication inference methods, such as CellChat<sup>46</sup> or exFINDER<sup>62</sup>, to single-cell gene expression inferred at unmeasured time points by TIGON, can produce dynamic cell–cell communication networks. For example, some cell–cell communication links may be similar at the measured time points; however, substantial changes take place between those points due to gene dynamics involved in such communications. Overall, TIGON provides an effective framework to connect temporal measurements for predicting novel dynamics that may not be seen directly from the data.

## Methods

## Data preprocessing

To efficiently use TIGON, for lineage tracing<sup>39</sup>, EMT<sup>41</sup> and iPSC<sup>47</sup> datasets, data was first projected to a low-dimensional space and taken as input for the TIGON method. We adopted the reduced two forcedirected layouts (SPRING) space for lineage tracing data with batch correction<sup>39</sup>. For the EMT and iPSC datasets, four dimension reduction methods, including PCA, UMAP, reversible UMAP<sup>55</sup> and AE, were employed. Specifically, AE was implemented in Pytorch packages<sup>63</sup> and the other three methods were implemented using Seurat packages<sup>64</sup>. After obtaining the data at the low-dimensional space, each axis of the reduced space was scaled to [−2,2]. We have shown that the dimensionless solver in TIGON is capable to directly solve the OT problem around ten dimensions.

The time-series data was preprocessed before dimension reduction. For the EMT dataset, we obtained the processed Seurat (v.3)<sup>64</sup> object from the original paper<sup>41</sup>. In the Seurat object, the data has been scaled and regressed out the potential batch effects from different experiments. For iPSC dataset, we obtained the log<sub>2</sub>Ex values from the original work with batch correction. Next, the top 3,000 highly variable genes in EMT were kept, and all 96 genes in iPSCs were used. When applying PCA, the log-transformed matrix was standardized such that each gene has zero mean and unit variance over all cells. UMAP and reversible UMAP used top 30 PCs. AE takes the log-transformed matrix without standardization, and details of its architecture and training procedure are discussed in Supplementary Note 1.

For lineage tracing dataset, we followed the original computational work to pick cells in clones committing to neutrophils (Neu) and monocytes (M) fates at days 2, 4 and 6 (ref. 39). For the EMT dataset, we picked data at the first five time points that are exposed to TGFB1 to induce EMT<sup>41</sup>. For the iPSC dataset<sup>47</sup>, data at all eight time points were used.

## Reconstruction of cell density

We first reconstructed cell densities generated from the time-series data within a d-dimensional space, using either the original gene expression space or the low-dimensional space obtained from dimension reduction. Suppose the time-series discrete data are given by

$$
( t _ { 1 } , C ^ { 1 } ) , ( t _ { 2 } , C ^ { 2 } ) , \cdots , ( t _ { T } , C ^ { T } )\tag{3}
$$

where $C ^ { i } = \left\{ c _ { t _ { i } } ^ { ( j ) } \right\} _ { j = 1 } ^ { N ^ { i } } \in \mathbb { R } ^ { N ^ { i } \times d }$ is a set of Ni independent and identically distributed samples drawn from the distribution at a d-dimensional space at time $t _ { i } .$ If no prior information about the mass is given, the number of samples N<sup>i</sup> is proportional to the relative cell population. Here, we assume that when calculating the relative cell population changes over time, the variability introduced by sequencing techniques, such as cells not successfully sequenced, is negligible. We generated the density $\rho _ { t _ { i } }$ using a Gaussian mixture model that combines Ni Gaussian distributions with identical weights, each corresponding to a sample point. Each of these distributions has its mean at a corresponding sample point and a covariance matrix that is a scaled identity matrix $\varSigma = \pmb { \sigma } \pmb { I } \in \mathbb { R } ^ { d \times d }$ with a constant standard deviation σ for all sample points. The density $\rho _ { t _ { i } }$ is then obtained by the mixture Gaussian distribution multiplied by the relative population with respect to initial time point $\mathbf { \nabla } ^ { \prime } t _ { 1 } ,$ which is Ñi.

For the lineage tracing dataset, one set of initial cells were cultured, and one portion of all remaining cells were collected for sequence at each time point. They are 50%, 30% and 100% for day 2, day 4 and day 6, in the experiment, respectively. The relative cell population is $\widetilde { N } ^ { 1 } = 1 ,$ $\widetilde{N}^{2}=\frac{N^{2}/30\%}{N^{1}}\mathrm{~and~}\widetilde{N}^{3}=\frac{N^{3}/70\%}{N^{1}}$ , for day 2, day 4 and day 6, respectively.

For the EMT dataset, samples collected at different time points were cultured from the identical initial number of cells. In this case, the numbers of samples at different time points are directly proportional to the total cell population. Similar to the iPSC dataset, the relative cell population is defined as $\begin{array} { r } { \widetilde { N } ^ { 1 } = \frac { N ^ { 1 } } { N ^ { 1 } } = 1 , \widetilde { N } ^ { 2 } = \frac { N ^ { 2 } } { N ^ { 1 } } , \ldots , \widetilde { N } ^ { T } = \frac { \dot { N } ^ { T } } { N ^ { 1 } } . } \end{array}$

## Dynamic optimal transport

This section presents brief reviews of dynamic OT introduced by Benamou and Brenier<sup>24</sup>. This framework models the transport in a continuum sense utilizing the fluid dynamic framework. Suppose the data is subject to a smooth and time-dependent density $\rho ( x , t ) \geq 0 ,$ the spatial-temporal dynamics of the density is governed by the continuity equation

$$
\partial _ { t } \rho + \nabla \cdot ( \mathbf { v } \rho ) = 0\tag{4}
$$

for all $t   \in   [ 0 , T ] ,   x   \in   \mathbb { R } ^ { d }$ and the initial and final conditions:

$$
\rho \left( \cdot , 0 \right) = \rho _ { 0 } , \rho \left( \cdot , T \right) = \rho _ { T }\tag{5}
$$

where v $\boldsymbol { \mathbf { \ell } } ( \boldsymbol { x } , t ) \in \mathbb { R } ^ { d _ { \boldsymbol { \ell } } }$ describes the velocity field of the density movement. The transport map from the initial to final conditions is not unique, and OT adds a transport cost function being minimized to further constrain the optimization problem.

Considering the transport cost function between two points as the squared Euclidean distance, $c ( x , y ) = | x - y | ^ { 2 }$ , the cost function for dynamic OT is:

$$
\mathcal { T } { \int \limits _ { 0 } ^ { T } \int \limits _ { \mathbb { R } ^ { d } } } { \left| { \bf v } \left( { \boldsymbol { x } } , t \right) \right| ^ { 2 } } \rho \left( { \boldsymbol { x } } , t \right) { \mathsf { d } } { \boldsymbol { x } } { \mathsf { d } } t .\tag{6}
$$

The minimized cost function is equivalent to Wasserstein distance in the case with p = 2 (ref. 24).

## Dynamic unbalanced optimal transport

A major constraint of dynamic OT is the assumption of the unchanged total mass. The mass conservation is not an appropriate approach in modelling biological systems for population distributions that involve birth (mass creation) and death (mass destruction). The unbalanced OT is increasingly used for connecting a time-series of densities with different mass. It introduces a growth term $g ( x , t ) : \mathbb { R } ^ { d } \times [ 0 , T ]   \to   \mathbb { R }$ to the continuity (equation (4)):

$$
\begin{array} { r l } & { \partial _ { t } \rho + \nabla \cdot ( \mathbf { v } \rho ) = g \rho , } \\ & { \rho \left( \cdot , 0 \right) = \rho _ { 0 } , \rho \left( \cdot , T \right) = \rho _ { T } } \end{array}\tag{7}
$$

WFR distance $t ^ { 3 1 , 3 2 }$ has been used to constrain the transport dynamics with respect to both kinetic and growth energy. It minimizes the combination of quadratic Wasserstein and Fisher–Rao metrics simultaneously. The function being minimized for WFR distance in period [0,T] is:

$$
W _ { 0 , T } = T \int \displaylimits _ { 0 } ^ { T } \int \displaylimits _ { \mathbb { R } ^ { d } } \Bigl ( \left| \mathbf { v } \left( x , t \right) \right| ^ { 2 } + \alpha \left| \mathbf { g } \left( x , t \right) \right| ^ { 2 } \Bigr ) \rho \left( x , t \right) \mathrm { d } x \mathrm { d } t ,\tag{8}
$$

where the minimum of ${ ^ { \prime } \mathcal { T } } f _ { 0 } ^ { T } f _ { \mathbb { R } ^ { d } } { | \mathbf { v } \left( x , t \right) | } ^ { 2 } \rho \left( x , t \right)$ dxdt refers to the square of Wasserstein metric, and the minimum of $\begin{array} { r } { \mathcal { T }   \int _ { 0 } ^ { T }   \int _ { \mathbb { R } ^ { d } }   \left| g ( x , t ) \right| ^ { 2 }   \rho ( x , t ) } \end{array}$ dxdt refers to the square of Fisher–Rao metric. α is a hyperparameter to balance the effects of transport and growth explicitly, that is between quadratic Wasserstein and Fisher–Rao metrics. α = 1 was mainly examined in this work. Different values of α lead to consistent behaviours (Supplementary Fig. 14 and Supplementary Note 7).

## Dimensionless formulation

Numerical solvers may become computationally inefficient for high-dimensional problems. TIGON provides a dimensionless formulation for the high-dimensional dynamic unbalanced OT (equation (7)) with its cost function (equation (8)).

## Continuity equation with growth term

We first converted the high-dimensional continuity equation with the growth term into a system of ODEs based on a set of sample points outlined in the Lemma. The dynamics of density is then decomposed into each sample point along its trajectory x(t).

**Lemma**: If density $\rho ( \boldsymbol { x } , t ) : \mathbb { R } ^ { d } \times [ 0 , T ] \rightarrow \mathbb { R } ^ { + }$ , velocity field $\mathbf { v } ( x , t ) : \mathbb { R } ^ { d } \times [ 0 , T ] \rightarrow \mathbb { R } ^ { d }$ and growth $g ( x , t ) : \mathbb { R } ^ { d } \times [ 0 , T ]   \to   \mathbb { R }$ satisfy

$$
\left\{ \begin{array} { c } { \partial _ { t } \rho \left( x , t \right) + \nabla \cdot \left( \mathbf { v } \left( x , t \right) \rho \left( x , t \right) \right) = \pmb { g } \left( x , t \right) \rho \left( x , t \right) } \\ { \rho \left( x , 0 \right) = \rho _ { 0 } \left( x \right) } \end{array} \right.
$$

for all $0 \leq t \leq$ T where $\begin{array} { r } { \left\{ \begin{array} { l l } { \frac { \mathsf { d } x ( t ) } { \mathsf { d } t } = \mathbf { v } \left( x , t \right) , } \\ { \phantom { \frac { \mathsf { d } x ( t ) } { \mathsf { d } t } } x ( 0 ) = x _ { 0 } } \end{array} \right. } \end{array}$ , then we have $\frac { \mathsf { d } ( \mathsf { l n } \rho ) } { \mathsf { d } t } = \pmb { g } - \nabla \cdot \mathbf { v } .$

Proof:

$$
\frac { \partial \rho } { \partial t } = g \rho - \nabla \cdot ( \pmb { \nu } \rho ) = g \rho - \nabla \rho \cdot \mathbf { v } - \rho \nabla \cdot \mathbf { v }
$$

$$
{ \begin{aligned} { { \frac { \mathbf { d } \rho } { \mathbf { d } t } } } & { = \nabla \rho \cdot { \frac { \mathbf { d } x } { \mathbf { d } t } } + { \frac { \partial \rho } { \partial t } } } \\ & { = \nabla \rho \cdot \mathbf { v } + { \frac { \partial \rho } { \partial t } } } \\ & { = \nabla \rho \cdot \mathbf { v } + g \rho - \nabla \rho \cdot \mathbf { v } - \rho \nabla \cdot \mathbf { v } } \\ & { = g \rho - \rho \nabla \cdot \mathbf { v } } \end{aligned} }
$$

So that $\frac { \mathsf { d } ( \mathsf { I n } \rho ) } { \mathsf { d } t } = g - \nabla \cdot \mathbf { v }$

## Cost function in WFR

Then, we derived an equivalent dimensionless form of the cost function in WFR metric:

$$
\begin{align*}W_{0,T} = & T \int\limits_{0}^{T} \int\limits_{\mathbb{R}^d} \Big( \big| \mathbf{v}\left( x,t \right) \big|^2 + \alpha \big| g\left( x,t \right) \big|^2 \Big) \rho\left( x,t \right) \mathrm{d}x \mathrm{d}t \\= & T \mathbb{E}_{x_0 \sim \rho_0} \int\limits_{0}^{T} \Big( \big| \mathbf{v}\left( x,t \right) \big|^2 + \alpha \big| g\left( x,t \right) \big|^2 \Big) \rho\left( x,t \right) \mathrm{d}t.\end{align*}\tag{9}
$$

where $\mathbb { E } _ { x _ { 0 } \sim \rho _ { 0 } } \left[ \cdot \right]$ ] denotes that the expectation for random variable $x _ { 0 }$ followed distribution $\rho _ { 0 } .$ We assume the characteristic curves do not intersect, and the derivation is given in the theorem below:

**Theorem**: If smooth density $\rho ( x , t ) : \mathbb { R } ^ { d } \times [ 0 , T ] \to \mathbb { R } ^ { + }$ , velocity field $\mathbf { v } ( \pmb { x } , \pmb { t } ) : \mathbb { R } ^ { d } \times [ 0 , T ] \rightarrow$ ℝd and growth rate $g ( x , t ) : \mathbb { R } ^ { d } \times [ 0 , T ]   \to   \mathbb { R }$ satisfy

$$
\left\{ \begin{array} { c } { \partial _ { t } \rho \left( x , t \right) + \nabla \cdot \left( \mathbf { v } \left( x , t \right) \rho \left( x , t \right) \right) = \pmb { g } \left( x , t \right) \rho \left( x , t \right) } \\ { \rho \left( x , 0 \right) = \rho _ { 0 } \left( x \right) } \end{array} \right.
$$

for all $0 \leq t \leq i$ T where $\begin{array} { r } { \left\{ \begin{array} { c } { \frac { \mathsf { d } x ( t ) } { \mathsf { d } t } = \mathbf { v } \left( x , t \right) } \\ { x ( 0 ) = x _ { 0 } } \end{array} \right. } \end{array}$ , then for any measurable function $f ( x , t ) : \mathbb { R } ^ { d } \times [ 0 , T ] \rightarrow \mathbb { R } ^ { d } ,$ we have

$$
\int _ { 0 } ^ { T } \int _ { \mathbb { R } ^ { d } } f ( x , t ) \rho ( x , t ) \mathrm { d } x \mathrm { d } t = \mathbb { E } _ { x _ { 0 } \sim \rho _ { 0 } } \int _ { 0 } ^ { T } f ( x , t ) e ^ { \int _ { 0 } ^ { t } g ( x , s ) \mathrm { d } s } \mathrm { d } t .
$$

Proof:

Let $\sigma ( x _ { 0 } , t ) = x ( t )$ , then by Jacobi’s formula

$$
\begin{array} { r l } { \frac { \partial } { \partial t } \left| \frac { \partial \sigma } { \partial x _ { 0 } } \right| } & { = \mathsf { T r } \left( \mathsf { a d j } \left( \frac { \partial \sigma } { \partial x _ { 0 } } \right) \frac { \partial } { \partial t } \frac { \partial \sigma } { \partial x _ { 0 } } \right) } \\ & { = \mathsf { T r } \left( \mathsf { a d j } \left( \frac { \partial \sigma } { \partial x _ { 0 } } \right) \frac { \partial \left( \frac { \partial \sigma } { \partial t } \right) } { \partial x _ { 0 } } \right) } \\ & { = \mathsf { T r } \left( \mathsf { a d j } \left( \frac { \partial \sigma } { \partial x _ { 0 } } \right) \frac { \partial \mathbf { v } } { \partial x } \frac { \partial \sigma } { \partial x _ { 0 } } \right) } \\ & { = \mathsf { T r } \left( \frac { \partial \sigma } { \partial x _ { 0 } } \mathsf { a d j } \left( \frac { \partial \sigma } { \partial x _ { 0 } } \right) \nabla \mathbf { v } \right) } \\ & { = \left| \frac { \partial \sigma } { \partial x _ { 0 } } \right| \nabla \cdot \mathbf { v } } \end{array}
$$

The fourth equation utilizes the symmetric property of the trace: $\mathrm{Tr}(AB) = \mathrm{Tr}(BA)$ . The last equation utilizes the property of determinant: det(A)I = A adj(A). Then we have:

$$
\begin{align*}\frac{\mathrm{d}}{\mathrm{d}t} \left( \rho \left| \frac{\partial \sigma}{\partial x_0} \right| \right) &= \frac{\mathrm{d}\rho}{\mathrm{d}t} \left| \frac{\partial \sigma}{\partial x_0} \right| + \rho \frac{\mathrm{d}}{\mathrm{d}t} \left( \left| \frac{\partial \sigma}{\partial x_0} \right| \right) \\&= \left( \frac{\partial \rho}{\partial x} \mathbf{v} + \frac{\partial \rho}{\partial t} \right) \left| \frac{\partial \sigma}{\partial x_0} \right| + \rho \left| \frac{\partial \sigma}{\partial x_0} \right| \nabla \cdot \mathbf{v} \\&= \left( \nabla \rho \cdot \mathbf{v} + g \rho - \nabla \cdot (\mathbf{v} \rho) \right) \left| \frac{\partial \sigma}{\partial x_0} \right| + \rho \left| \frac{\partial \sigma}{\partial x_0} \right| \nabla \cdot \mathbf{v} \\&= g \rho \left| \frac{\partial \sigma}{\partial x_0} \right|\end{align*}
$$

$$
\begin{align*}\det \rho \left| \frac{\partial \sigma}{\partial x_0} \right| = M(t), & \ then   M(t) = M(0) e^{\int_{0}^{t} g(x,s) \mathrm{d}s} \\\int_{\mathbb{R}^d} f(y,t) \rho(y,t) \mathrm{d}y & = \int_{\mathbb{R}^d} f(\sigma(x_0,t),t) \rho(\sigma(x_0,t),t) \left| \frac{\partial \sigma}{\partial x_0} \right| \mathrm{d}x_0 \\& = \int_{\mathbb{R}^d} f(\sigma(x_0,t),t) \rho(\sigma(x_0,0),0) e^{\int_{0}^{t} g(x,s) \mathrm{d}s} \mathrm{d}x_0 \\& = \mathbb{E}_{x_0 \sim \rho_0} f(x,t) e^{\int_{0}^{t} g(x,s) \mathrm{d}s}\end{align*}
$$

## Reconstruction errors

The Lemma allows the computation of density dynamics at each trajectory x(t) with an initial value. The model needs to minimize the reconstruction errors between the estimated density and the ground truth density. The reconstruction errors take the m.s.e. between the ground truth and the estimated density of a set of sample points at multiple time points.

To calculate the estimated density, a ground truth density at a different time point needs to be taken as the initial conditions. Without loss of the generality, we consider a pair of time points $t _ { i }   < t _ { j } ,$ where estimated density at $t _ { j }$ is obtained by integrating the ground truth density at $t _ { i }$ using the equivalent form of equation (7) in the Lemma. We picked a set of samples from the ground truth density at later time $x _ { t _ { j } } \sim \rho _ { t _ { j } }$ , and integrated them backward to the early time point t<sub>i</sub> along the trajectory:

$$
\hat { x } _ { t _ { i } } = x _ { t _ { j } } + \int \limits _ { t _ { j } } ^ { t _ { i } } \mathbf { v } \left( x , t \right) \mathbf { d } t ^ { \prime }\tag{10}
$$

The value of ground truth density for these samples at $t _ { i } , \rho _ { t _ { i } } ( \hat { x _ { t _ { i } } } )$ is obtained. Then we integrated the density from these sample points forward to $x _ { t _ { i } } .$ The value of the estimated density for the same initial samples was calculated:

$$
\ln \widetilde { \rho } _ { t _ { j } } \left( x _ { t _ { j } } \right) = \ln \rho _ { t _ { i } } \left( \hat { x } _ { t _ { i } } \right) - \int _ { t _ { j } } ^ { t _ { i } } \frac { \mathrm { d } \ln \rho } { \mathrm { d } t } \mathrm { d } t ,\tag{11}
$$

where $\widetilde { \rho } _ { t _ { j } }$ denotes the estimated density a $i t _ { j * }$ In equations (10) and (11), we integrated back and forth between ti and $t _ { j } ,$ which follows the procedure for training normalizing flows<sup>34</sup>. This technique allows that the sample points $x _ { t _ { j } } = x ( t _ { j } )$ follow the distribution of the ground truth. Suppose we have K samples, the reconstruction error is denoted as

$$
R _ { t _ { i } , t _ { j } } = \frac { 1 } { K } \sum _ { k = 1 } ^ { K } \left[ \widetilde { \rho } _ { t _ { j } } \left( x _ { t _ { j } } ^ { ( k ) } \right) - \rho _ { t _ { j } } \left( x _ { t _ { j } } ^ { ( k ) } \right) \right] ^ { 2 } .\tag{12}
$$

We consider short-term reconstruction error, $R _ { t _ { i } , t _ { i + 1 } }$ , and long-term reconstruction error, $R _ { t _ { 1 } , t _ { i + 1 } }$ . The combined reconstruction errors facilitate robust and accurate results by minimizing errors at different time scales (Supplementary Note 6). The combined reconstruction error includes both types of errors at different time points:

$$
R = \sum _ { i = 1 } ^ { T - 1 } R _ { t _ { i } , t _ { i + 1 } } + \sum _ { i = 1 } ^ { T - 1 } R _ { t _ { 1 } , t _ { i + 1 } }\tag{13}
$$

## Deep learning-based dimensionless solver in TIGON

Now we take everything together to derive the deep learning-based dimensionless solver for TIGON, including forward propagation via the ODE solver, and backward propagation through neural ODEs.

First, two fully connected neural networks are used to estimate velocity v(x,t) and growth rate $g ( x , t )$ in the continuity equation (equation (7)) where the input is a sample point x and time t.

Then the cost function in WFR metric is computed by summing up the cost between all pairs of consecutive time points:

$$
W = \sum _ { i = 1 } ^ { T - 1 } W _ { t _ { i } , t _ { i + 1 } } .\tag{14}
$$

Specifically, $W _ { t _ { i } , t _ { i + 1 } }$ is defined as the following:

$$
W _ { t _ { i } , t _ { i + 1 } } = ( t _ { i + 1 } - t _ { i } ) \mathbb { E } _ { x _ { i } \sim \rho _ { t _ { i } } } \int \limits _ { t _ { i } } ^ { t _ { i + 1 } } \left( \left| \mathbf { v } ( x , t ) \right| ^ { 2 } + \alpha | \mathbf { g } ( x , t ) | ^ { 2 } \right) e ^ { \int _ { t _ { i } } ^ { t } g ( x , s ) \mathrm { d } s } \mathrm { d } t .\tag{15}
$$

where $x   =   x ( t )$ is the trajectory satisfying

$$
\left\{ \begin{array} { l l } { \frac { \mathsf { d } x ( t ) } { \mathsf { d } t } = \mathbf { v } \left( x , t \right) } \\ { \quad x \left( t _ { i } \right) = x _ { i } } \end{array} \right.\tag{16}
$$

The reconstruction error is computed using equation (13). Then the loss function is taken as the weighted sum of cost and reconstruction error:

$$
\mathrm { L o s s } = W + \lambda _ { d } R\tag{17}
$$

with hyperparameter $\lambda _ { d ^ { \bullet } }$ In particular, the samples for computing loss are randomly selected every epoch during training to enhance the model robustness.

Temporal integral (equation (15)) and ODEs (equation (16)) were numerically solved by an ODE solver DOPRI5 method, a Runge–Kutta method with adaptive step size. The gradients of the loss function with respect to the parameters in two neural networks for v(x,t) and g(x,t) were computed by naive method in neural ODEs<sup>34</sup> with a memory-efficient implementation<sup>35</sup>. The Adam optimizer was employed to update the gradient<sup>65</sup>.

The deep learning-framework in TIGON was implemented with a Pytorch package<sup>63</sup>. The two neural networks took the same architectures. Specifically, a fully connected layer is followed by a Tanh activation function, except the output layer, which has no activation function. The hyperparameters used for each dataset are summarized in Supplementary Table 2. The pseudocode of the workflow of the training process in our method is presented in the Supplementary Information pseudo code.

## Three-gene simulation model

In the three-gene simulation model, its GRN structure is described in Fig. 2a. This regulatory relationship is modelled by a system of stochastic ODEs:

$$
\begin{array} { r l } & { \frac { \mathsf { d } A } { \mathsf { d } t }   =   \frac { C _ { A } A ^ { 2 } + S } { 1 + C _ { A } A ^ { 2 } + H _ { B } B ^ { 2 } + H _ { C } C ^ { 2 } + S } - d _ { A } A + \hat { \sigma } _ { A } \xi _ { t } } \\ & { \frac { \mathsf { d } B } { \mathsf { d } t }   =   \frac { C _ { B } B ^ { 2 } + S } { 1 + H _ { A } A ^ { 2 } + C _ { B } B ^ { 2 } + H _ { C } C ^ { 2 } + S } - d _ { B } B + \hat { \sigma } _ { B } \xi _ { t } } \\ & { \frac { \mathsf { d } C } { \mathsf { d } t }   =   \frac { C _ { C } C ^ { 2 } } { 1 + C _ { C } C ^ { 2 } } - d _ { C } C + \hat { \sigma } _ { C } \xi _ { t } } \end{array}\tag{18}
$$

The genes A and B mutually inhibit each other and have self-activation for their own expression, which form a toggle switch<sup>66</sup>. There is an external signal, S, that provides sources to activate both A and B with constant strengths that are independent of gene expression levels. Gene C strongly inhibits both A and B expression. A(t), B(t) and C(t) are a concentration of genes at time t. $C _ { A } , C _ { B }$ and $C _ { c }$ are strengths of self-activation for three genes, and $H _ { A } , H _ { B }$ and $H _ { c }$ are strengths of inhibition from A, B and C. The signal, inhibition and self-activation are modelled by hill functions. In addition, $d _ { A } A , d _ { B } B$ and $d _ { C } C$ are degradations for genes A, B and C, respectively. σ̂ξ<sub>t</sub> is the additive white noise for stochastic effects on gene expression. The probability of cell division is positively correlated with gene B: $\begin{array} { r } { g = \frac { { ^ { \bullet } B ^ { 2 } } } { { 1 + B ^ { 2 } } } \% } \end{array}$ . Every time a cell divides, two cells inherit the gene expression state of their parent cell, (A(t), B(t), C(t)), with independent perturbations $\hat { \sigma } _ { d } \mathcal { N } ( 0 , 1 )$ on each gene, and make cell transition independently afterward.

In this work, we used one set of parameters: $C_{A}=H_{A}=0.5,$ $C_{B}=H_{B}=C_{C}=1,H_{C}=10,d_{A}=d_{B}=d_{C}=0.4,\hat{\sigma}_{A}=\hat{\sigma}_{B}=0.05\mathrm{and}\hat{\sigma}_{C}=0.01,$ $\hat { \sigma } _ { D } = 0 . 0 1 4$ . We generated two groups of initial cells which are independent and identically distributed from two normal distributions N([2,0.2,0],0.01) and N([0,0,2],0.01) in the three-dimensional gene space. The stochastic differential equation was solved by the Euler– Maruyama method using the time step $\Delta t = 0 . 2$ . At each time step, we corrected the negative expression to be 0. The training data for TIGON took data at time t = 0, 10, 20, 30 and 40, and the input densities were generated by a Gaussian mixture model with standard deviation σ = 0.2.

## Computations of RNA velocity

RNA velocity was calculated on the EMT dataset. We obtained the processed Seurat (v.3)<sup>64</sup> object and the loom file with spliced and unspliced mRNA counts for each cell and gene from the original paper<sup>41</sup>. We followed the procedure recommended by scVelo to compute RNA velocity for the EMT dataset<sup>12</sup>. We selected the top 2,000 highly variable genes and normalized the mRNA counts within each cell using the function scv.pp.filter\_and\_normalize in scVelo. The first- and second-order moments were computed using the top 30 PCs and the top 30 nearest neighbours with the funciton scv.pp.moments. The RNA velocities were then computed using the function scv.tl.velocity function with mode = ‘dynamical’.

## Temporal cell–cell communications inference

For the EMT dataset, the generated data for temporal cell–cell communication inference was inferred from cellular dynamics learned on the ten-dimensional latent space of AE. Specifically, 1,000 cells were randomly sampled from initial density and the states of the cells at 16 h and days 1, 2, 3, 5 and 7 were further predicted via integration of inferred velocity. Those generated temporal data were then projected back to the 3,000 highly variable gene space via the decoder of AE.

We merged the cells from six time points into one Seurat object<sup>64</sup>. We then followed the procedure in Seurat to find the clustering. We scaled and ran PCA on the data using ScaleData and RunPCA in Seurat. The three clusters were then computed using the top ten PCs, top 150 nearest neighbours and 0.1 resolution with the functions FindNeighbors and FindClusters. The three clusters were annotated as epithelial, intermediate and mesenchymal states based on the time where the cluster including most of the cells from early time points was an epithelial state, the cluster including most of the cells from day 7 was a mesenchymal state and the remaining cluster was an intermediate state. CellChat<sup>46</sup> was then performed to compute the temporal cell–cell communication among the three states.

## Reporting summary

Further information on the research design is available in the Nature Portfolio Reporting Summary linked to this article.

## Data availability

Data for the single-cell lineage tracing was downloaded from [https://github.com/AllonKleinLab/paper-data/tree/master/Lineage\_tracing\_on\_transcriptional\_landscapes\_links\_state\_to\_fate\_during\_differentia-tion](https://github.com/AllonKleinLab/paper-data/tree/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation) (ref. 39). Data for TGFB1-induced EMT from A549 cancer cell line was downloaded from [https://github.com/dpcook/emt\_dynamics](https://github.com/dpcook/emt_dynamics) (ref. 41). Data for single-cell qPCR dataset of iPSCs toward cardiomyocytes was downloaded from [https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5338498/bin/pnas.1621412114.sd02.xlsx](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5338498/bin/pnas.1621412114.sd02.xlsx) (ref. 47).

## Code availability

All source codes and models are publicly available at [https://github.com/yutongo/TIGON](https://github.com/yutongo/TIGON) (ref. 67).

## References

1. Klein, A. M. et al. Droplet barcoding for single-cell transcriptomics applied to embryonic stem cells. Cell 161, 1187–1201 (2015).

2. Baron, C. S. & van Oudenaarden, A. Unravelling cellular relationships during development and regeneration using genetic lineage tracing. Nat. Rev. Mol. Cell Biol. 20, 753–765 (2019).

3. Wagner, D. E. & Klein, A. M. Lineage tracing meets single-cell omics: opportunities and challenges. Nat. Rev. Genet. 21, 410–427 (2020).

4. Erhard, F. et al. scSLAM-seq reveals core features of transcription dynamics in single cells. Nature 571, 419–423 (2019).

5. Battich, N. et al. Sequencing metabolically labeled transcripts in single cells reveals mRNA turnover strategies. Science 367, 1151–1156 (2020).

6. Qiu, Q. et al. Massively parallel and time-resolved RNA sequencing in single cells with scNT-seq. Nat. Methods 17, 991–1001 (2020).

7. Wolf, F. A. et al. PAGA: graph abstraction reconciles clustering with trajectory inference through a topology preserving map of single cells. Genome Biol. 20, 1–9 (2019).

8. Qiu, X. et al. Reversed graph embedding resolves complex single-cell trajectories. Nat. Methods 14, 979–982 (2017).

9. Saelens, W. et al. A comparison of single-cell trajectory inference methods. Nat. Biotechnol. 37, 547–554 (2019).

10. Trapnell, C. et al. The dynamics and regulators of cell fate decisions are revealed by pseudotemporal ordering of single cells. Nat. Biotechnol. 32, 381–386 (2014).

11. Sha, Y. et al. Inference and multiscale model of epithelial-to-mesenchymal transition via single-cell transcriptomic data. Nucleic Acids Res. 48, 9505–9520 (2020).

12. Bergen, V. et al. Generalizing RNA velocity to transient cell states through dynamical modeling. Nat. Biotechnol. 38, 1408–1414 (2020).

13. Weinreb, C. et al. Fundamental limits on dynamic inference from single-cell snapshots. Proc. Natl Acad. Sci. 115, E2467–E2476 (2018).

14. Xing, J. Reconstructing data-driven governing equations for cell phenotypic transitions: integration of data science and systems biology. Phys. Biol. 19, 061001 (2022).

15. Schiebinger, G. Reconstructing developmental landscapes and trajectories from single-cell data. Curr. Opin. Syst. Biol. 27, 100351 (2021).

16. Wang, S.-W. et al. CoSpar identifies early cell fate biases from single-cell transcriptomic and lineage information. Nat. Biotechnol. 40, 1066–1074 (2022).

17. Qiu, X. et al. Mapping transcriptomic vector fields of single cells. Cell 185, 690–711.e45 (2022).

18. Yeo, G. H. T., Saksena, S. D. & Gifford, D. K. Generative modeling of single-cell time series with PRESCIENT enables prediction of cell trajectories with interventions. Nat. Commun. 12, 3222 (2021).

19. Zhou, P. et al. Dissecting transition cells from single-cell transcriptome data through multiscale stochastic dynamics. Nat. Commun. 12, 5609 (2021).

20. Li, T. et al. On the mathematics of RNA velocity I: theoretical analysis. CSIAM Trans. Appl. Math. 2, 1–55 (2021).

21. Fischer, D. S. et al. Inferring population dynamics from single-cell RNA-sequencing time series data. Nat. Biotechnol. 37, 461–468 (2019).

22. Kantorovich, L. V. On the translocation of masses. Dokl. Akad. Nauk SSSR (NS) 37, 199–201 (1942).

23. Schiebinger, G. et al. Optimal-transport analysis of single-cell gene expression identifies developmental trajectories in reprogramming. Cell 176, 928–943. e22 (2019).

24. Benamou, J.-D. & Brenier, Y. A computational fluid mechanics solution to the Monge-Kantorovich mass transfer problem. Numer. Math. 84, 375–393 (2000).

25. Tong, A. et al. TrajectoryNet: a dynamic optimal transport network for modeling cellular dynamics. In Proc. 37th International Conference on Machine Learning (eds Damue, H. & Singh, A.) 9526–9536 (PMLR, 2020).

26. Huguet, G. et al. Manifold interpolating optimal-transport flows for trajectory inference. Adv. Neur. Inf. Process. Syst. 35, 29705–29718 (2022).

27. Lavenant, H., et al., Towards a mathematical theory of trajectory inference. Preprint at [https://arxiv.org/pdf/2102.09204.pdf](https://arxiv.org/pdf/2102.09204.pdf) (2021).

28. Zhang, S. et al. Optimal transport analysis reveals trajectories in steady-state systems. PLoS Comput. Biol. 17, e1009466 (2021).

29. Liberzon, A. et al. The molecular signatures database hallmark gene set collection. Cell Syst. 1, 417–425 (2015).

30. The Gene Ontology resource: enriching a GOld mine. Nucleic Acids Res. 49, D325–D334, 2021.

31. Chizat, L. et al. An interpolating distance between optimal transport and Fisher–Rao metrics. Found. Comput. Math. 18, 1–44 (2018).

32. Chizat, L. et al. Unbalanced optimal transport: dynamic and Kantorovich formulations. J. Funct. Anal. 274, 3090–3123 (2018).

33. Gangbo, W. et al. Unnormalized optimal transport. J. Comput. Phys. 399, 108940 (2019).

34. Chen, R. T. et al. Neural ordinary differential equations. Adv. Neural Inf. Process. Syst. 31, 6571–6583 (2018).

35. Zhuang, J. et al. Adaptive checkpoint adjoint method for gradient estimation in neural ODE. In Proc. 37th International Conference on Machine Learning (eds Damue, H. & Singh, A.) 11639–11649 (PMLR, 2020).

36. Zhuang, J. et al. MALI: a memory efficient and reverse accurate integrator for neural ODEs. Preprint at [https://arxiv.org/pdf/2102.04668.pdf](https://arxiv.org/pdf/2102.04668.pdf) (2021).

37. Pratapa, A. et al. Benchmarking algorithms for gene regulatory network inference from single-cell transcriptomic data. Nat. Methods 17, 147–154 (2020).

38. Kamimoto, K. et al. Dissecting cell identity via network inference and in silico gene perturbation. Nature 614, 742–751 (2023).

39. Weinreb, C. et al. Lineage tracing on transcriptional landscapes links state to fate during differentiation. Science 367, eaaw3381 (2020).

40. Herman, J. S. & Grün, D. FateID infers cell fate bias in multipotent progenitors from single-cell RNA-seq data. Nat. Methods 15, 379–386 (2018).

41. Cook, D. P. & Vanderhyden, B. C. Context specificity of the EMT transcriptional response. Nat. Commun. 11, 2142 (2020).

42. Bocci, F. et al. A mechanism-based computational model to capture the interconnections among epithelial-mesenchymal transition, cancer stem cells and Notch-Jagged signaling. Oncotarget 9, 29906 (2018).

43. Lecharpentier, A. et al. Detection of circulating tumour cells with a hybrid (epithelial/mesenchymal) phenotype in patients with metastatic non-small cell lung cancer. Br. J. Cancer 105, 1338–1341 (2011).

44. Debnath, P. et al. Epithelial–mesenchymal transition and its transcription factors. Biosci. Rep. 42, BSR20211754 (2022).

45. UniProt: the Universal Protein knowledgebase in 2023. Nucleic Acids Res. 51, D523–D531 (2023).

46. Jin, S. et al. Inference and analysis of cell-cell communication using CellChat. Nat. Commun. 12, 1088 (2021).

47. Bargaje, R. et al. Cell population structure prior to bifurcation predicts efficiency of directed differentiation in human induced pluripotent cells. Proc. Natl Acad. Sci. 114, 2271–2276 (2017).

48. Adolphe, C. et al. Patched1 functions as a gatekeeper by promoting cell cycle progression. Cancer Res. 66, 2081–2088 (2006).

49. Wheeler, D. L. et al. Database resources of the national center for biotechnology information. Nucleic Acids Res. 35, D5–D12 (2007).

50. Maksimowski, N. A. et al. Follistatin-Like-1 (FSTL1) is a fibroblast-derived growth factor that contributes to progression of chronic kidney disease. Int. J. Mol. Sci. 22, 9513 (2021).

51. Pan, G. & Thomson, J. A. Nanog and transcriptional networks in embryonic stem cell pluripotency. Cell Res. 17, 42–49 (2007).

52. Swaroop, M. et al. Yeast homolog of human SAG/ROC2/Rbx2/ Hrt2 is essential for cell growth, but not for germination: chip profiling implicates its role in cell cycle regulation. Oncogene 19, 2855–2866 (2000).

53. Yang, L. & Karniadakis, G. E. Potential flow generator with L 2 optimal transport regularity for generative models. IEEE Trans. Neural Netw. Learn. Syst. 33, 528–538 (2020).

54. Lee, W. et al. Generalized unnormalized optimal transport and its fast algorithms. J. Comput. Phys. 436, 110041 (2021).

55. McInnes, L., Healy, J., Saul, N. & Großberger, L. UMAP: uniform manifold approximation and projection. J. Open Source Softw. 3, 861 (2018).

56. Wan, W. et al. A scalable deep learning approach for solving high-dimensional dynamic optimal transport. SIAM J. Sci. Comput. 45, B544–B563 (2023).

57. Qiu, Y., Chen, W. & Nie, Q. A hybrid method for stiff reaction– diffusion equations. Discrete Continuous Dyn. Syst. Ser. B 24, 6387–6417 (2019).

58. Shi, J. et al. Energy landscape decomposition for cell differentiation with proliferation effect. Natl Sci. Rev. 9, nwac116 (2022).

59. Bocci, F., Zhou, P. & Nie, Q. spliceJAC: transition genes and statespecific gene regulation from single‐cell transcriptome data. Mol. Syst. Biol. 18, e11176 (2022).

60. Jiang, Q., Zhang, S. & Wan, L. Dynamic inference of cell developmental complex energy landscape from time series single-cell transcriptomic data. PLoS Comput. Biol. 18, e1009821 (2022).

61. Yang, L., Daskalakis, C. & Karniadakis, G. E. Generative ensemble regression: learning particle dynamics from observations of ensembles with physics-informed deep generative models. SIAM J. Sci. Comput. 44, B80–B99 (2022).

62. He, C., Zhou, P. & Nie, Q. exFINDER: identify external communication signals using single-cell transcriptomics data. Nucleic Acids Res. 51, e58 (2023).

63. Paszke, A. et al. PyTorch: an imperative style, high-performance deep learning library. Adv. Neural Inf. Process. Syst. 32, 8026–8037 (2019).

64. Stuart, T. et al. Comprehensive integration of single-cell data. Cell 177, 1888–1902.e21 (2019).

65. Kingma, D. P. & Ba, J. Adam: a method for stochastic optimization. In Proc. 3rd International Conference on Learning Representations (ICLR, 2014).

66. Zhang, L. et al. Noise drives sharpening of gene expression boundaries in the zebrafish hindbrain. Mol. Syst. Biol. 8, 613 (2012).

67. Sha, Y. yutongo/TIGON: TIGON v1.0.0 (v1.0.0). Zenodo [https://doi.org/10.5281/zenodo.10005456](https://doi.org/10.5281/zenodo.10005456)(2023).

## Acknowledgements

The work was supported by National Science Foundation grants DMS1763272 and MCB2028424, a grant from the Simons Foundation (594598 to Q.N.), National Institutes of Health grants R01AR079150 and U01AR073159 and a Chan Zuckerberg Initiative grant (AN-0000000062). Y.Q. would like to thank H. Cho for helpful discussions.

## Author contributions

All authors conceived this work and contributed to the original draft, review and editing. Y.S. performed experiments and analysed the data. Q.N. provided supervision and resources and acquired funding.

## Competing interests

The authors declare no competing interests.

## Additional information

**Supplementary information** The online version contains supplementary material available at [https://doi.org/10.1038/s42256-023-00763-w](https://doi.org/10.1038/s42256-023-00763-w).

**Correspondence and requests for materials** should be addressed to Qing Nie.

**Peer review information** Nature Machine Intelligence thanks Lin Wan, and the other, anonymous, reviewer(s) for their contribution to the peer review of this work.

**Reprints and permissions information** is available at [www.nature.com/reprints](http://www.nature.com/reprints).

**Publisher’s note** Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

**Open Access** This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons license, and indicate if changes were made. The images or other third party material in this article are included in the article’s Creative Commons license, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons license and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this license, visit [http://creativecommons.org/licenses/by/4.0/](http://creativecommons.org/licenses/by/4.0/).

© The Author(s) 2023, corrected publication 2023

# natureportfolio

Corresponding author(s): Qing Nie

Last updated by author(s): Oct 18, 2023

# Reporting Summary

Nature Portfolio wishes to improve the reproducibility of the work that we publish. This form provides structure for consistency and transparency in reporting. For further information on Nature Portfolio policies, see our Editorial Policies and the Editorial Policy Checklist.

## Statistics

For all statistical analyses, confirm that the following items are present in the figure legend, table legend, main text, or Methods section.

n/a | Confirmed

The exact sample size (n) for each experimental group/condition, given as a discrete number and unit of measurement

A statement on whether measurements were taken from distinct samples or whether the same sample was measured repeatedly

The statistical test(s) used AND whether they are one- or two-sided Only common tests should be described solely by name; describe more complex techniques in the Methods section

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

Data collection All data analyzed within this manuscript are publicly available. No additional software was used for the data collection process.

Data analysis

We performed the data analysis with newly developed package TIGON in this manuscript, which is available at https://github.com/yutongo/TIGON. TIGON is developed in Python 3.8 with a package dependency on pytorch (1.13.1), scipy (1.10.1), TorchDiffEqPack (1.0.1), torchdiffeq (0.2.3), numpy (1.23.5) ,seaborn (0.12.2), and matplotlib (3.5.3). The RNA velocity analysis was performed using scVelo (0.2.4). Reversible UMAP analysis was performed using umap-learn (0.5.3). Benchmarking analysis on GRN inference methods was performed using BEELINE (V1.0). Benchmarking analysis on trajectory inference methods was performed using dyneval (0.99), Seurat (v3), TrajectoryNet (0.2.4) and MIOFlow (0.0.1). The cell-cell communication analysis was performed using CellChat (1.5.0).

For manuscripts utilizing custom algorithms or software that are central to the research but not yet described in published literature, software must be made available to editors and reviewers. We strongly encourage code deposition in a community repository (e.g. GitHub). See the Nature Portfolio guidelines for submitting code & software for further information.

![](images/page_16_image_0.jpg)

## Data

Policy information about availability of data

All manuscripts must include a data availability statement. This statement should provide the following information, where applicable:

\- Accession codes, unique identifiers, or web links for publicly available datasets

\- A description of any restrictions on data availability

\- For clinical datasets or third party data, please ensure that the statement adheres to our policy

All data analyzed in this paper are publicly available and from previous publications, and no new experimental data is generated in this study. Data for the single-cell lineage tracing was downloaded from https://github.com/AllonKleinLab/paper-data/tree/master/Lineage\_tracing\_on\_transcriptional\_landscapes\_links\_state\_to\_fate\_during\_differentiation. Data for TGFB1 induced EMT from A549 cancer cell line was downloaded from https://github.com/dpcook/emt\_dynamics. Data for single-cell qPCR dataset of iPSCs toward cardiomyocytes was downloaded from https:// www.ncbi.nlm.nih.gov/pmc/articles/PMC5338498/bin/pnas.1621412114.sd02.xlsx

## Human research participants

Policy information about studies involving human research participants and Sex and Gender in Research

| Reporting on sex and gender | N/A. All human datasets used are publicly available and from previous publications, and no new experimental data is generated in this study. |
| --- | --- |
| Population characteristics | N/A. All human datasets used are publicly available and from previous publications, and no new experimental data is generated in this study. |
| Recruitment | N/A. All human datasets used are publicly available and from previous publications, and no new experimental data is generated in this study. |
| Ethics oversight | N/A. All human datasets used are publicly available and from previous publications, and no new experimental data is generated in this study. |

Note that full information on the approval of the study protocol must also be provided in the manuscript.

## Field-specific reporting

Please select the one below that is the best fit for your research. If you are not sure, read the appropriate sections before making your selection.

Life sciences

Behavioural & social sciences

For a reference copy of the document with all sections, see nature.com/documents/nr-reporting-summary-flat.pdf

## Life sciences study design

All studies must disclose on these points even when the disclosure is negative.

| Sample size | No biological experiment was conducted in this study. The size of data size is based on the available data from literature cited. The datasets included single-cell transcriptomics data from both mouse and human from different sequencing technologies. Therefore, it is sufficient to |
| --- | --- |
| Data exclusions | demonstrate the functionalities of TIGON. No biological experiment was conducted in this study. For single-cell lineage tracing dataset, we exclude cells without clones committing to neutrophils and monocytes fates. |
| Replication | No biological experiment was conducted in this study. For computational task, we repeated the programs independently with different |
| Randomization | random seeds. The code used to reproduce the results in this study is available at hhttps://github.com/yutongo/TIGON. No biological experiment was conducted in this study and randomization was not relevant for computational tasks in our study. |
| Blinding | No biological experiment was conducted in this study and blinding was not relevant for computational tasks in our study. |

## Reporting for specific materials, systems and methods

We require information from authors about some types of materials, experimental systems and methods used in many studies. Here, indicate whether each material, system or method listed is relevant to your study. If you are not sure if a list item applies to your research, read the appropriate section before selecting a response.

<table><tr><td colspan="2">Materials &amp; experimental systems</td><td colspan="2">Methods</td></tr><tr><td>n/a</td><td>Involved in the study</td><td>n/a</td><td>Involved in the study</td></tr><tr><td></td><td>Antibodies</td><td>ć</td><td>ChIP-seq</td></tr><tr><td></td><td>Eukaryotic cell lines</td><td></td><td>Flow cytometry</td></tr><tr><td></td><td>Palaeontology and archaeology</td><td>X</td><td>MRI-based neuroimaging</td></tr><tr><td></td><td>Animals and other organisms</td><td></td><td></td></tr><tr><td></td><td>Clinical data</td><td></td><td></td></tr><tr><td>X</td><td>Dual use research of concern</td><td></td><td></td></tr></table>