## Patterns

# Prewired static visual receptive fields for environment-agnostic perception

## Highlights

• Brains can readily adapt to domain shifts, unlike conventional deep neural networks

• Prewired receptive fields in the early layer enable environment-agnostic perception

• Stable filters lead to general representations, avoiding domain-specific clustering

• Intrinsic circuits prevent overfitting, enabling learning in dynamic environments

## Authors

Minjun Kang, Seungdae Baek, Se-Bum Paik

## Correspondence

[sbpaik@kaist.ac.kr](mailto:sbpaik@kaist.ac.kr)

## In brief

Deep neural networks often struggle with domain shifts whereas biological brains can flexibly adapt to changing sensory environments. This study shows that static, prewired receptive fields in early visual layers enable robust object recognition through domain-general, shape-based representations.

**Article**

# Prewired static visual receptive fields for environment-agnostic perception

Minjun Kang,<sup>1,3</sup> Seungdae Baek,<sup>2</sup> and Se-Bum Paik<sup>1,2,4</sup>,\*

<sup>1</sup>Department of Brain and Cognitive Sciences, Korea Advanced Institute of Science and Technology, Daejeon 34141, Republic of Korea <sup>2</sup>Department of Bio and Brain Engineering, Korea Advanced Institute of Science and Technology, Daejeon 34141, Republic of Korea <sup>3</sup>Present address: School of Biological Sciences, University of California San Diego, La Jolla, CA 92093, USA <sup>4</sup>Lead contact

\*Correspondence: [sbpaik@kaist.ac.kr](mailto:sbpaik@kaist.ac.kr)

[https://doi.org/10.1016/j.patter.2025.101475](https://doi.org/10.1016/j.patter.2025.101475)

**THE BIGGER PICTURE** The ability to continuously learn and adapt over time is essential for both animals and artificial intelligence. For instance, recognizing objects under various weather conditions requires adapting to different lighting environments with flexible adjustments to changing contexts. A key aspect of such adaptive learning is the ability to retain previously acquired knowledge while integrating new input distributions, a function that modern artificial neural networks often fail to achieve. Our study suggests that visual filters in the brain’s early visual layers, established before learning and maintained throughout life, may underline this adaptability. Leveraging these biological principles could inform the design of more resilient learning systems and provide deeper insight into how the brain achieves lifelong adaptability while preserving knowledge acquired through experience.

## SUMMARY

Biological brains can effortlessly adapt to continuously changing stimulus environments, whereas conventional deep neural networks (DNNs) remain highly susceptible to domain shifts. Here, we demonstrate that static, hard-wired receptive fields, which spontaneously emerge in the early visual pathway, facilitate environment-agnostic object recognition in the brain. To test this mechanism, we introduced pre-developed Gabor filters in the early layers of DNNs, keeping them fixed during training. Despite the reduced learning flexibility, our networks exhibited robust continual learning capabilities under significant domain shifts, unlike conventional DNNs, which fail to generalize under similar conditions. Our network achieved generalized representations across domains in the latent space, while conventional DNNs only captured domain-specific variance. The static visual filters helped prevent local texture biases, leading to shape-based perception similar to that of primates. These findings highlight an intrinsic biological strategy that enables reliable continual learning in dynamic and unpredictable environments.

## INTRODUCTION

Continuously adapting to evolving data streams is a fundamental feature of the biological brain.<sup>1–3</sup> This capability, called lifelong learning, allows animals to acquire new information while preserving old knowledge, helping them accommodate dynamically changing environments (Figures 1A and 1B, top). For example, prey detection in various types of weather or foraging under different lighting conditions<sup>4</sup> requires animals to accommodate perceptual alterations continuously. However, such adaptation is a long-lasting challenge in deep neural network (DNN) models.<sup>5,6</sup> When presented with data from a new distribution, DNNs frequently fail to recognize previously learned objects, resulting in a significant loss of performance<sup>5,7,8</sup> (Figure 1B, bottom). This limits the flexibility of DNNs in dynamic scenarios, such as driving in varying weather conditions<sup>9</sup> or identifying objects under different lighting.<sup>10</sup> Despite the large disparity between the two systems, the mechanisms enabling general visual perception of the biological neural networks remain elusive.

An important clue may lie in the structural differences between DNNs and the brain. Early layer filters of DNNs typically start as random noise<sup>14,15</sup> and adapt to match input statistics<sup>16</sup> (Figure 1C), whereas the early visual circuitry of the brain— from the retina to primary visual cortex (V1)—arises spontaneously and maintains its core structure throughout life<sup>12,17–19</sup> (Figure 1D). Even before eye-opening, V1 neurons show selectivity for specific visual features, such as orientation and spatial **Figure 1. Conventional deep neural networks and brains under dynamic domain shifts**

A

![](images/page_2_image_3.jpg)

B

C

![](images/page_2_image_6.jpg)

D

![](images/page_2_chart_8.jpg)

![](images/page_2_image_9.jpg)

![](images/page_2_image_10.jpg)

G

![](images/page_2_image_12.jpg)

(A) Illustration of learning under sequential domain shifts for brains and conventional deep neural networks (DNNs).

(B) Performance of each network. Brains can retain prior performance (top), whereas DNNs exhibit performance degradation (bottom).

(D) The brain’s early receptive fields remain stable throughout life. The receptive fields are illustrations inspired by the original papers (Ko, 2013<sup>11</sup>; Bonin, 2011<sup>12</sup>). These are not direct reproductions of the original figures.

(C) Early filters in DNNs are randomly initialized and trained depending on the dataset.

(E) Illustration of receptive field data (top). The receptive fields are illustrations inspired by the original paper (Ringach, 2002<sup>13</sup>). These are not direct reproductions of the original figures. Sampled Gabor filter parameters (bottom). See Figure S1 for more details.

(F) Modeled Gabor filters demonstrating variations in orientation and spatial frequency.

(G) Our model (GbDNN) contains fixed Gabor filters in the early layer, while the conventional DNN is fully trainable.

frequency,<sup>11,18,20–22</sup> organized into stable functional maps.<sup>23–26</sup> While not completely fixed, these maps can be modified by early visual experience, such as monocular deprivation<sup>27</sup> or altered input<sup>28</sup> during the critical period. In adulthood, V1 responses exhibit attention-gated plasticity during perceptual learning.<sup>29</sup> Together, these findings indicate that V1’s core structures remain largely stable, supporting robust feature encoding and resilience to environmental changes.

Here, we hypothesized that pre-developed, static filters in the early visual pathway enable environment-agnostic object recognition. To test this mechanism, we modeled the receptive fields of V1 neurons (Figure 1E) as Gabor filters (Figure S1A). Using biologically measured data<sup>13,30–32</sup> (Figures 1F and S1B), we introduced them into the first layer of the DNN<sup>16</sup> (Figures 1G and S1C; Table S1). In this model, called GbDNN, the Gabor filters are fixed during training without any modifications. This approach resulted in consistent object recognition across domain shifts, such as from photographs to sketches.<sup>33</sup> We observed that the model clusters object classes rather than image domains in the latent space, effectively resolving domain discrepancies. We also confirmed that the Gabor filters reduced the dimensionality of representations, preventing overfitting and enabling the networks to utilize global shape information instead of local texture features. Our findings highlight the biological strategies that facilitate reliable visual perception in dynamic environments.

## RESULTS

**Fixed Gabor filters enable environment-agnostic object recognition**

To simulate dynamic environments involving domain shifts, we trained networks using input images whose domain changes over time. We utilized the PACS (photo-art-cartoon-sketch) dataset,<sup>33</sup> which consists of seven common classes distributed across four distinct domains (Figure 2A; Table S2; Figure S2A). In this context, ‘‘class’’ refers to the semantic categories such as ‘‘dog’’ and ‘‘giraffe,’’ while ‘‘domain’’ pertains to the style of images, such as ‘‘photo’’ and ‘‘sketch.’’ We trained the networks sequentially on one domain followed by another, resulting in twelve unique domain pairs for the continuous training of both DNNs and GbDNNs (Figure 2B).

Our results demonstrate that GbDNNs robustly maintained their performance across domain shifts. After training on the first domain, both DNNs and GbDNNs achieved high accuracy optimized for that domain’s dataset (Figure 2C, top; Figure S2). This pattern persisted after training on the second domain, with both networks converging on the new dataset (Figure 2C, bottom). However, training on the second domain led to a notable performance drop for DNNs on the first domain. For instance, DNNs exhibited a complete loss of accuracy on photo images, which fell to chance level after sequential training on sketch images (Figure 2D, DNN vs. Chance, one-sample t test, n = 20, NS: p = 0.36). In contrast, GbDNNs preserved their initial accuracy

Final accuracy (PS)

A

![](images/page_3_image_5.jpg)

B

Two domain sequential training

![](images/page_3_image_8.jpg)

Domain features

C

Example learning curve (PS)

![](images/page_3_chart_11.jpg)

D

E

![](images/page_3_chart_14.jpg)

![](images/page_3_chart_15.jpg)

F

Final accuracy (all pairs)

![](images/page_3_chart_19.jpg)

G

![](images/page_3_chart_21.jpg)

H

I

![](images/page_3_chart_24.jpg)

KLD vs. Δacc

![](images/page_3_chart_26.jpg)

![](images/page_3_chart_27.jpg)

**Figure 2. Fixed Gabor filters facilitate environment-agnostic object recognition**

(A) Stimuli consisted of four domains and seven common classes.33 The images are available at [https://www.kaggle.com/datasets/nickfratto/pacs-dataset](https://www.kaggle.com/datasets/nickfratto/pacs-dataset).

(B) Our task involves sequential training on two different domains from the set. See Figure S2 for more details.

(C) Example learning curve for sequential training on photo followed by sketch domains: (top) validation accuracy for photo; (bottom) validation accuracy for sketch.

(D) Final photo accuracy after training on sketch. DNN performance dropped to the chance level (one-sample t test, $n = 20, \mathrm{NS}: p = 0.36$ , while GbDNNs maintained significantly higher performance (one-sample t test, $n = 20,   ^{\star}p < 0.001$

(E) Final accuracy across different filter controls. GbDNNs outperformed networks with fixed random, fixed shuffled Gabor, and unfixed Gabor filters (one-way $\mathsf { A N O V A } , n = 2 0 , \mathsf { P } < 0 . 0 0 1$

(F) For all domains, GbDNNs showed higher accuracy in the first domain than DNNs (Wilcoxon signed-rank test, $n = 240,   ^{\star}p < 0.001$ The dots represent each domain pair.

(G) (Top) Final accuracy for each pair. (Bottom) Final accuracy differences between GbDNNs and DNNs (Δacc). The larger differences involved the sketch domain. The shaded areas indicate the standard deviation.

(H) Domain visualization via PCA, with inter-domain distances measured using Kullback-Leibler divergence (KLD). (I) KLD and Δacc have a significant correlation (Pearson correlation, $r = 0 . 7 2 ,   p = 8 . 2 \times 1 0 ^ { - 3 }$ , with domain pairs involving sketch showing higher KLD (Wilcoxon rank-sum test, $n = 6,   ^ { \star } p < 0 . 0 5 )$ and Δacc (Wilcoxon rank-sum test, $n = 120, \quad \forall p < 0.001$ . The dots represent each domain pair, and the error bars indicate the standard deviation.

significantly above chance level (Figure 2D, GbDNN vs. Chance, one-sample t test, $n = 20,   ^{\star}p < 0.001$ , illustrating the robustness of our model under domain changes.

We found that both the fixed status and Gabor-like structure of early layer filters were critical for the observed effects. To assess the role of fixed filters, we simulated networks with trainable Gabor filters. We also compared networks with other types of fixed filters, including randomly initialized and spatially shuffled Gabor filters, to evaluate the importance of filter structure. Shuffled Gabor kernels were generated by randomly permuting pixel positions within each filter, testing whether GbDNN’s performance benefits arise from structured spatial correlations rather than fixed, sparse weights alone. GbDNNs significantly outperformed all other conditions in preserving performance on the first domain (Figure 2E; one-way ANOVA, n = 20, \*p < 0.001), indicating that both fixed status and Gabor-like structures, reflecting biological characteristics, are essential for maintaining accuracy under domain shifts.

Furthermore, we confirmed that the trend persisted across various domain pairs, with GbDNNs consistently outperforming conventional DNNs (Figure 2F, Wilcoxon signed-rank test, n = $240,   ^{\star}p < 0.001)$ . The accuracy differences between GbDNNs and DNNs (Δacc) remained above zero for most domain pairs (Figure 2G). Notably, Δacc varied depending on the specific domain pairs, being especially pronounced when the sketch domain was involved (Figure 2G, bottom). This suggests that larger differences between the trained domains may yield higher Δacc. To further explore this, we measured domain dissimilarity by estimating the Kullback-Leibler divergence<sup>34</sup> (KLD) using a k-nearest neighbor method<sup>35</sup> after applying principal component analysis (PCA) to the raw images (Figure 2H, see methods for details). Our analysis revealed that domain pairs involving the sketch domain, which exhibited larger Δacc, also showed higher KLD than the other pairs (Figure 2I, insets, Wilcoxon rank-sum test, $p < 0.05, \quad \forall p < 0.001$ . Since the larger domain distances can result in more significant performance degradations, pairs involving sketch precisely represent the issues we initially aimed to address. By measuring the correlation between KLD and Δacc, we could confirm significant positive correlations between them (Figure 2I, Pearson correlation, $r = 0 . 7 2 , p = 8 . 2 \times 1 0 ^ { - 3 }$ , highlighting the potential strength of GbDNNs under highly varying environments. Overall, GbDNNs demonstrate reliable object recognition under unexpected and abrupt environmental changes, which pose challenges for DNNs.

## The model clusters identical object classes across various domains

To understand how GbDNNs maintain performance under domain shifts, we evaluated their ability to produce general object representations across domains. We measured responses from the first fully connected layer, which is known for encoding categorical information.<sup>36</sup> The t-distributed stochastic neighbor embedding (t-SNE) analysis of the photo and sketch pairs revealed that conventional DNNs form tight clusters based on domains rather than object classes (Figure 3A, left). This indicates that distinct decision boundaries are required for each domain, limiting their ability to consistently recognize objects in changing environments. In contrast, GbDNNs grouped the same classes together, regardless of domain (Figure 3A, right). This result suggests that they rely on consistent, domain-invariant feature representations.

We quantified this clustering tendency using the silhouette index (SI),<sup>37</sup> where higher values indicate better clustering. The silhouette index calculates the ratio between within- and across-cluster distances, providing an objective measure across distinct latent spaces.38–40 Our analysis showed that DNNs exhibited significantly higher SI for domain clusters $( \mathbf { S } | _ { \mathsf { d o m a i n } } )$ compared to GbDNNs (Figure 3B, paired t test, $n = 2 0 ,$ $^ { \star } p < 0 . 0 0 1 )$ , while GbDNNs showed higher SI for class clusters $\left( \mathbf { S } \right| _ { \mathsf { c l a s s } } ;$ Figure 3C, paired t test, $n = 20,   p < 0.001$ . We further explored this trend across domain pairs involving the sketch domain, which was previously identified as problematic. While DNNs clustered by domain and achieved a higher SI<sub>domain</sub> (Figure 3D, Wilcoxon signed-rank test, $n = 120, \; \mathrm{sp} < 0.001$ GbDNNs again demonstrated superior grouping of the same object classes, exhibiting a higher $\mathbf { S l } _ { \mathsf { c l a s s } }$ (Figure 3E, Wilcoxon signed-rank test, $n = 120,   ^{\star}p < 0.001$ . These findings suggest that GbDNNs more effectively rely on domain-general representations than conventional DNNs.

Importantly, the measured SI demonstrated a strong correlation with performance. By analyzing the calculated accuracy differences (Figure 2G) and the differences between the SI for GbDNNs and DNNs, we found a negative correlation with differences of SI<sub>domain</sub> (Figure 3F, Pearson correlation, $n = 20, \mathrm{~r} =$ $-0.83,p=7.04 \times 10^{-4}$ and positive correlation with differences of $\mathbf { S l } _ { \mathtt { c l a s s } }$ (Figure 3G, Pearson correlation, $n = 20,   r = 0.88,   p =$ $1 . 5 7 \times 1 0 ^ { - 4 } )$ . These strong correlations suggest that the ability to create compact clusters of classes, rather than domains, may serve as a reliable indicator and predictor of the performance differences between GbDNNs and DNNs. Together, these results indicate that hard-wired Gabor filters enable networks to achieve reliable perception by generating universal object representations that are independent of image domains.

Next, to examine the contribution of Gabor filters in processing multiple domains, we analyzed the geometry of the representations in the first layer. We measured the activations of the first convolutional layer from networks trained on the same images (Figure 4A). Given that the responses are three-dimensional, we flattened them and applied PCA to extract eigenvalues (Figure 4B, left). A large eigenvalue indicates that the corresponding axis explains a substantial amount of variance in the representations. Thus, a sharper drop in the eigenvalue spectrum suggests that the representation tends to lie in a lowdimensional subspace, requiring fewer axes to explain the total variance (Figure 4B, right). We found that fixed Gabor filters reduce the dimensionality of representations; GbDNNs exhibited a steeper drop in eigenvalues (Figure 4C) compared to conventional DNNs. To quantify this, we calculated the knee points of the eigenvalue spectra by detecting the maximal curvature (the ‘‘knee’’) through locating where the difference between the normalized eigenvalue curve and the identity line is greatest. The results showed that GbDNNs consistently displayed earlier knee points than conventional DNNs across various domains (Figure $4 \mathbb { C } ,   n = 2 0$ , Wilcoxon signed-rank test, $^ { \star } p < 0 . 0 0 1 )$ . By integrating data from all domains, we confirmed that GbDNNs exhibit a steep drop in the spectrum and lower dimensions (Figure 4D, n = 80, Wilcoxon signed-rank test, $^ { \star } p < 0 . 0 0 1 )$ . This suggests that GbDNNs inherently produce low-dimensional (B) DNNs exhibit better domain clustering than GbDNNs, as measured by the silhouette index for domains (SI<sub>domain</sub>) (paired t test, $n = 20,   ^{\star}p < 0.001$

A

Latent space representations (PS)

![](images/page_5_image_5.jpg)

![](images/page_5_image_6.jpg)

B

C

![](images/page_5_chart_9.jpg)

F

D

E

SI <sub>domain</sub> (pairs with Sketch)

![](images/page_5_chart_14.jpg)

Δacc vs. ΔSI<sub>domain</sub>

G

Δacc vs. ΔSI<sub>class</sub>

SI <sub>class</sub> (pairs with Sketch)

![](images/page_5_chart_19.jpg)

![](images/page_5_chart_20.jpg)

![](images/page_5_chart_21.jpg)

![](images/page_5_chart_22.jpg)

Figure 3. GbDNNs cluster the same classes, while conventional DNNs cluster by domains

(A) Example latent space representations of different classes and domains. DNNs tend to cluster by domain, while GbDNNs cluster by class.

(C) GbDNNs showed a higher silhouette index of classes $( \mathbf { S } | _ { \mathtt { c l a s s } } )$ than DNNs (paired t test, $n = 20,   ^{\star}p < 0.001$

(D) For domain pairs involving sketch, DNNs demonstrate higher $\mathrm { S I } _ { \mathsf { d o m a i n } }$ than GbDNNs (Wilcoxon signed-rank test, $n = 120, \quad p < 0.001$ . The dots represent each domain pair.

(E) For domain pairs involving sketch, GbDNNs show higher $\mathbf { S l } _ { \mathsf { c l a s s } }$ than DNNs (Wilcoxon signed-rank test, $n = 120,   p < 0.001$ . The dots represent each domain pair.

$( \mathsf { F } ) \; \mathsf { S I } _ { \mathsf { d o m a i n } }$ differences and accuracy differences are negatively correlated (Pearson correlation, $n = 20, r = -0.83, p = 7.04 \times 10^{-4}$ . The error bars indicate the standard deviation.

$( \mathsf { G } )   \mathsf { S I } _ { \mathsf { c l a s s } }$ differences and accuracy differences showed a significant positive correlation (Pearson correlation, $n = 20, r = 0.88, p = 1.57 \times 10^{-4}$

The error bars indicate the standard deviation.

representations, which reduce the risk of overfitting to the training images.

## Fixed Gabor filters enable shape-based object classifications

Given that GbDNNs produce general representations, an important question arises: what specific features do GbDNNs encode? One hypothesis is that GbDNNs encode global shapes that remain invariant across domain changes, akin to biological organisms that prioritize shape recognition,<sup>19,41</sup> while conventional DNNs focus on local textures.<sup>42,43</sup> To test this hypothesis, we generated images that capture shape information while removing local textures (Figures 5A and S3). We used Frangi filters<sup>44</sup> that detect edges through Hessianbased methods (See methods for details). Additionally, we created texture-preserving images by randomly shuffling local patches, retaining local information while disrupting global shapes.<sup>45</sup> We then presented these image sets to networks trained on the original images to assess their object classification bias.

Our results demonstrated that GbDNNs exhibit shapebiased object recognition. We measured the accuracy loss of shape and texture images from the accuracy of original images (Figure 5B) and compared their tendencies. As a result, GbDNNs experienced a smaller drop in accuracy for shape images across all domains compared to DNNs (Figure 5C,

![](images/page_6_chart_0.jpg)

A

![](images/page_6_image_4.jpg)

Comparing conv1 activations

B

Knee point (KP) analysis

D

C

![](images/page_6_chart_10.jpg)

![](images/page_6_chart_11.jpg)

Wilcoxon signed-rank test, $n = 80,   p < 0.001$ , indicating that they better encode shapes and maintain performance. Conversely, for texture images, DNNs exhibited a smaller accuracy drop than GbDNNs (Figure 5D, Wilcoxon signed-rank

A

![](images/page_6_image_14.jpg)

C

D

E

Shape (Δs)

![](images/page_6_chart_19.jpg)

Texture (Δt)

![](images/page_6_chart_21.jpg)

B

![](images/page_6_chart_23.jpg)

Shape vs. Texture bias

![](images/page_6_chart_25.jpg)

## Figure 4. Fixed Gabor filters reduce the dimensionality of representations

(A) Comparison of conv1 activations between DNN and GbDNN.

(B) Illustration of the knee point detection analysis. After conducting PCA on conv1 activations, the eigenvalues were sorted in descending order. A sharper drop of eigenvalues indicates a lower knee point, indicating lower dimensionality.

(C) GbDNNs exhibited a sharper eigenvalue drop and lower dimension than DNNs, regardless of the training domain (Wilcoxon signed-rank test, $n =$ 20, $p < 0.001$ . All eigenvalues are scaled by dividing by the largest eigenvalue to compare their tendencies. The shaded areas indicate the standard deviation. The error bars indicate the standard deviation.

test, $n = 80,   ^{\star}p < 0.001$ , suggesting that DNNs prioritize texture information. When plotting both shape and texture accuracy loss together, we confirmed that GbDNNs exhibit a stronger bias toward shapes, while DNNs show a greater bias toward (D) Across all domains, GbDNNs show a sharper drop of eigenvalues and lower dimension than DNNs (Wilcoxon signed-rank test, $n \quad = \quad 8 0 ,$ ${ } ^ { \star } \pmb { \mathscr { p } } < 0 . 0 0 1 )$ . All eigenvalues are scaled by dividing by the largest eigenvalue to compare their tendencies. The error bars indicate the standard deviation.

**Figure 5. GbDNNs show shape-biased object recognition**

(A) Illustration of testing shape- and texturebiased object recognition. Networks trained on original images were evaluated on shape images, created using Frangi filters, and texture images, created by shuffling local patches. See Figure S3 for more details.

(B) Performance loss was measured for shape (Δs) and texture (Δt) images.

(C) For shape images, GbDNNs show lower accuracy loss than DNNs (Wilcoxon signed-rank test, $n = 8 0 ,$ \*p < 0.001). The dots represent each network.

(D) For texture images, DNNs show lower accuracy loss than GbDNNs (Wilcoxon signed-rank test, $n = 80,   ^{\star}p < 0.001$ . The dots represent each network.

(E) Scatterplots of zero-centered Δs and Δt demonstrate that GbDNNs are biased toward shape-based object classification, whereas DNNs exhibit a texture bias. The dotted line is a decision boundary of a support vector machine to classify DNNs and GbDNNs.

textures (Figure 5E). These findings emphasize our model’s capability to encode global and domain-general information effectively.

## DISCUSSION

Our results demonstrate that biologically inspired neural circuits enable reliable continual learning in dynamic environments. Notably, the brain can develop these functional filters during early developmental stages, without requiring learning from external input. The receptive fields of the retina and lateral geniculate nucleus (LGN)<sup>46</sup> can facilitate the spontaneous emergence of Gabor filters in the primary visual cortex (V1) through local convergence of ON- and OFF-centered Gaussian receptive fields.<sup>11,47</sup> Functional maps, which are basis sets of functional units representing orientation or spatial frequency tuning, can arise spontaneously from the interference of retinal afferents, even in the complete absence of learning.<sup>24–26,48</sup> Importantly, these emergent structures are not transient. Adult V1 receptive fields are highly stable,<sup>49</sup> reflecting the underlying anatomical connectivity from the retina to V1, which supports our use of fixed filters as a simplified model. The retina-LGN pathway exhibits sparse and stable connectivity, with only a small number of retinal ganglion cells converging onto each LGN cell, resulting in compact receptive fields that remain largely unchanged after the critical period.<sup>46,50</sup> Similarly, a few ON- and OFF-centered geniculate afferents can account for the orientation selectivity of V1 simple cells, and these connections remain stable throughout adulthood.<sup>11,21,24,51</sup> Together, these findings justify using fixed, idealized Gabor filters as a biologically plausible approximation of stable early visual processing.

The model neural network with early static filters qualitatively reproduces several key characteristics of biological vision. Specifically, the model generates domain-general object representations, exhibiting invariant neural activations in response to visual objects across various styles.<sup>52,53</sup> Additionally, our model exhibits shape-biased object classification, a phenomenon observed in both adults<sup>42,54</sup> and infants.<sup>55,56</sup> In contrast to machine learning approaches that attempt to implement shape bias through image augmentations<sup>57</sup> or adversarial training,<sup>42</sup> our approach reveals a biologically plausible mechanism for shape-biased perception without requiring further training or post-processing.

Our research presents several key distinctions from previous models that often merely apply brain-based filters to vision systems. First, our work addresses ecologically relevant scenarios, such as incremental learning in real-world environments. Although earlier models like HMAX<sup>58</sup> incorporated pre-defined filters, they are typically focused on how small-scale pattern recognition can be achieved from the biological filter sets, restricting their application to more complicated tasks with domain shifts. In addition, our work provides mechanistic explanations for the role of the innate filters that develop spontaneously in the brain. Prior models, such as the CORnet<sup>59</sup> and VOneBlock,<sup>30</sup> simply combine multiple brain-inspired components, which prevent examining the specific functional benefits of each neural component, such as intrinsic visual filters. Even models that adopted fixed filters<sup>60</sup> primarily focus on benchmarking the performance of the model, lacking clear explanations of how those filters contribute to the results. In contrast, our model demonstrates that the advantages of this circuit design arise from achieving domain-general object representations and shape-based classification.

Beyond biological plausibility, our method demonstrates advantages in practical environments that often encounter unexpected and substantial changes. Specifically, our model inherently reduces domain discrepancies and mitigates the risk of overfitting. The clustering results (Figure 3A, left) reveal clear separations between different domains, indicating that DNNs map each domain into distinct subspaces. In contrast, our networks display overlapping clusters across domains (Figure 3A, right), which facilitate the maintenance of decision boundaries and further reduce overfitting. As a result, our method is particularly effective under extreme domain shifts (Figure 2I). While the performance difference between GbDNNs and DNNs is minimal when domains are similar (e.g., art to cartoon), GbDNNs outperform DNNs when domains vary significantly (e.g., photo to sketch). In such scenarios, the incorporation of hard-wired static filters helps preserve network performance.

What factors specifically contribute to the functional advantages of our model? We propose that several physical characteristics of hard-wired Gabor filters provide valuable insights. First, Gabor filters function as spatial band-pass filters, effectively reducing high-frequency content and allowing the network to concentrate on global features. The use of multiple Gabor filters, each tuned to different orientations and spatial frequencies, enables the capture of structural information within images, ensuring that each filter identifies distinct aspects of the local image region without redundancy. Furthermore, stable filters in the early layers help stabilize the distribution of features in subsequent layers. By maintaining consistent initial feature extraction, the network can achieve more stable intermediate representations, thereby mitigating the effects of covariate shifts throughout the network.

Another key advantage of our model is its data-free nature, which allows universal application across domain-incremental learning without strong constraints. First, it is not susceptible to dataset biases. Unlike traditional transfer learning approaches<sup>61</sup> that rely on large pre-training datasets<sup>62</sup> and may inherit biases such as texture bias,<sup>42,43</sup> our brain-inspired, data-free methodology effectively mitigates these issues. Second, the model does not require access to past or future data. Conventional domain adaptation<sup>63–66</sup> assumes the availability of ‘‘target’’ domain images during source domain training, which is often unrealistic when future images are unknown. Replaybased methods<sup>67,68</sup> store previous images, which are often effective since they reintroduce the original task distribution. However, they require additional memory and frequent retraining, which can limit scalability. In contrast, our model operates effectively in diverse environments without relying on stored data. Finally, our approach does not require explicit task information. Parameter regularization methods, such as elastic weight consolidation,<sup>69</sup> rely on known task identity to preserve important weights and may struggle when task boundaries are unavailable. Together, these features demonstrate the model’s versatility, enabling generalization across domains without strong assumptions.

While our model provides functional benefits under domain shifts, there remain limitations. First, GbDNNs are constrained in handling task changes beyond domain shifts, whereas typical continual learning often involves changes in task structure or class identities. In such cases, the shape bias in GbDNN may be insufficient, lacking mechanisms to adapt to structural task changes. Second, reliance on global, shape-based perception may limit performance in tasks requiring high-level abstractions without strong global features, such as texture, pattern, or finegrained detail recognition. Standard DNNs with fully trainable filters can better capture these input-specific cues. Nonetheless, many real-world tasks involve domain shifts while preserving shape identity—e.g., changes in lighting or weather—naturally aligning with shape-biased perception and supporting the model’s applicability to ecologically valid tasks.

In summary, our findings suggest that a brain-inspired strategy, utilizing kernels from the early visual pathway, can facilitate environment-agnostic visual perception. These results may provide insights into achieving reliable object recognition for both biological and artificial neural network systems.

## METHODS

## Receptive fields data

The illustrations of receptive fields presented in Figure 1D (left), 1D (right), 1E are created based on the descriptions and data provided by Ko et al. (2013),<sup>11</sup> Bonin et al. (2011),<sup>12</sup> and Ringach (2002),<sup>13</sup> respectively.

**Gabor filter models**

$$
\begin{array} { r } { \mathbf { G } ( \mathbf { x } , \mathbf { y } ) = \mathbf { w } _ { r } ( \mathbf { x } , \mathbf { y } ) \mathbf { s } ( \mathbf { x } , \mathbf { y } ) = } \\ { \exp \left( - \frac { X _ { \theta } ^ { 2 } + \gamma { y _ { \theta } } ^ { 2 } } { 2 \sigma ^ { 2 } } \right) \exp \left( j \left( \frac { 2 \pi \mathbf { x } _ { \theta } } { \lambda } + \varphi \right) \right) . } \end{array}\tag{Equation 1}
$$

$$
x_{0} = xcos\theta + ysin\theta, \quad y_{\theta} = - xsin\theta + ycos\theta.\tag{Equation 2}
$$

The Gabor filter is defined by a complex sinusoidal wave localized in both frequency and orientation. It can be expressed as the multiplication of a complex sinusoid, known as the carrier (s(x,y)), and the Gaussian function as the envelope (w<sub>r</sub>(x,y)). First, σ determines the entire size of the filter and affects the spatial frequency. Second, γ controls the ratio between the x axis and y axis dispersion. Third, θ defines the specific orientation tuning. Fourth, φ represents the phase value. Finally, λ determines the wavelength of the filter.

In the first convolutional layer of GbDNN, 96 Gabor filters with distinct parameters were used (Figure S1A). To approximate biological characteristics,<sup>30</sup> spatial frequency,<sup>32</sup> orientation,<sup>31</sup> and Gaussian envelope<sup>13</sup> were randomly sampled from macaque V1 data distributions (Figure S1B). This procedure ensures that each network contains a unique set of Gabor filters while maintaining consistent distributional statistics (Figure S1C). Because spatial frequency was expressed in cycles per degree, we set one visual degree to correspond to 15 pixels, such that the image width (227 pixels) covered 15 visual degrees—sufficient for central vision. This scaling ensured that the filters incorporated both high- and low-frequency components, balancing representational capacity and generalizability. Using this conversion, cycles/degree values from the original paper<sup>32</sup> were translated into cycles/pixel by dividing by 15. Finally, filter sizes were increased from 11 × 11 pixels to 30 × 30 pixels to avoid aliasing and more accurately capture Gabor filter properties.

## Neural network model

We used AlexNet<sup>16</sup> as a neural network model to simulate the visual system. AlexNet consists of five convolutional layers with rectified linear units (ReLU), a pooling layer for feature extraction, and three fully connected layers for classification (Table S1). The network inputs were images of 227 × 227 pixels, and the outputs consisted of seven readouts, each corresponding to an image class. To enable comparison with GbDNNs, the filters of the first convolutional layer were also modified to 30 × 30 pixels in conventional DNNs. The network was initialized with all bias values set to zero, weight values randomly sampled from a Gaussian distribution with a zero mean, and the standard deviation set to balance the strength of input signals across the layers.<sup>15</sup> To train networks across different image domains, we employed hyperparameters that produced optimal performance using a standardized backpropagation method: optimizer—adaptive moment estimation (Adam); number of epochs = 90 per domain; batch size = 64; momentum = 0.9; gradient decay factor = 0.9; squared gradient decay factor = 0.999; initial learning rate = 0.0001; and learning rate decay factor = 0.1 every 30 epochs. Other parameters followed values from the original paper, such as a stride of 4 pixels, zero padding, and dropout properties. To enhance robustness against object positions, all images were randomly flipped along the x axis and translated within 10% of their original size in both the x and y axes. All simulations were conducted on twenty networks with different initializations.

We used the AlexNet architecture specifically to investigate the mechanistic role of fixed kernels in the feedforward visual circuit. First, we chose not to include recurrent or feedback connections to focus on feedforward processing. While these connections are present in biological visual systems, incorporating them would introduce dynamics and memory effects, complicating the isolation of early feedforward contributions. Second, very deep layers or residual connections, primarily designed to enhance performance, could further obscure the role of early layers. In deep architectures such as ResNet or DenseNet, representations from the first few layers are extensively transformed through subsequent layers and skip connections, making mechanistic interpretation difficult. In contrast, AlexNet provides a simpler and more interpretable architecture: its first convolutional layer has been extensively studied and functionally compared to V1.

## Image dataset

We utilized the PACS (photo-art-cartoon-sketch) dataset<sup>33</sup> to simulate dynamic environments that require continuous adaptation. This dataset comprises four domains, each containing seven common classes: dog, elephant, giraffe, guitar, horse, house, and person. For each domain, 1,670, 2,048, 2,344, and 3,928 images were in photo, art, cartoon, and sketch, respectively (Figure S2; Table S2). Among them, we used 90% of the images for training and the remaining images for validation. The accuracies reported in the main figures represent validation accuracy. For sequential training tasks, two domains were used for training out of the four available domains, resulting in 12 unique combinations. Each domain was trained for 90 epochs, resulting in a total of 180 epochs. The final accuracy for the first domain, as shown in Figure 2, was calculated at the $1 8 0 ^ { \mathrm { t h } }$ epoch after the full training process was completed.

## Domain distance calculation

To measure domain distances, we employed $\mathsf { K L D } ^ { 3 4 }$ within the PC space, which quantifies the divergence between two probability distributions. For PCA (Figure 2H), samples correspond to individual images across all domains, with features represented as flattened pixel values. The formula for KLD is given by:

$$
{ \mathsf { K L D } } \left( { \mathsf { p } } \| { \mathsf { q } } \right) = \int { \mathsf { p } } ( { \mathsf { x } } ) { \frac { { \mathsf { p } } ( { \mathsf { x } } ) } { { \mathsf { q } } ( { \mathsf { x } } ) } } d { \mathsf { x } } .\tag{Equation 3}
$$

where $p ( x )$ and $q ( x )$ are probability density functions for two continuous densities p and q. Since our images are represented as samples rather than distributions, we estimated the probability density of distributions using the k-nearest neighbor method proposed by Kozachenko-Leonenko.<sup>35</sup> Suppose p and q are continuous densities, and let $\{ X _ { 1 } ,   . . . ,   X _ { n } \}$ and $\{ Y _ { 1 } ,   . . . ,   Y _ { n } \}$ be i.i.d. samples drawn independently from p and $q ,$ respectively. The estimation of KLD becomes:

$$
\widehat { \mathsf { K L D } } ( \mathsf { p } \| \mathsf { q } ) = \frac { d } { n } \sum _ { i = 1 } ^ { n } \log \frac { v _ { k } ( i ) } { \rho _ { k } ( i ) } + \log \frac { m } { n - 1 } .\tag{Equation 4}
$$

where n and m are the number of samples in the two densities p and q, respectively, and $\rho _ { k } ( \hat { l } )$ <sub>i</sub>s the Euclidean distance between Xi and its k-nearest neighbor in $\left\{ X _ { j } \right\} _ { j \neq i } ,$ and $v _ { k } ( i )$ is the k-nearest neighbor in $\{ Y _ { j } \}$ . The hyperparameter k was set to 10, considering the high dimensionality of image PC spaces. All analyses were conducted after PCA was conducted on the original images, and we used axes that explained 99% of the variance.

## Clustering evaluation

To evaluate learned representations, we measured the responses from the first fully connected layer after the entire training sequence. For example, in networks trained on the photo followed by the sketch domain, we fed both photo and sketch images together to the trained networks and obtained activations. Then, dimensional reduction was performed along the feature axis using t-SNE (Figure 3A). For t-SNE, samples correspond to images from two sequentially trained domains, with features taken from activations of the first fully connected layer (fc6). The scatterplots in Figure 3A represent data from a single network with two example classes (elephant and house), while the silhouette index (SI) results (Figures 3B–3E) were calculated from twenty networks for each domain pair to provide the summary statistics.

The silhouette index (SI) was used to evaluate the quality of clustering. It estimates the consistency of data clustering by considering both the within-cluster distance and the acrosscluster distance for each point. The silhouette index for the i-th point (SI<sub>i</sub>) can be expressed as

$$
S I _ { i } = \frac { b _ { i } - a _ { i } } { \max ( a _ { i } , b _ { i } ) }\tag{Equation 5}
$$

where $a _ { i }$ and $b _ { i }$ refer to intra-class and inter-class distance, respectively. The intra-class distance is defined as the average distance between points from the same cluster, and the interclass distance is defined as the average distance between points from the other clusters. For domain and class SI calculation, cluster labels were assigned based on domain labels and class labels, respectively.

## Evaluation of representational dimension

To evaluate the generalizability of representations, we first obtained raw activations by feeding images into the first convolutional layer. Because conv1 produces three-dimensional activations, each activation was vectorized, and PCA was performed on the resulting activation matrix. The eigenvalues were then sorted in descending order and scaled by dividing by the largest eigenvalue for visualization (Figure 4). Finally, the knee point was computed from the raw eigenvalues as the point of maximal curvature, defined as the location where the difference between the normalized eigenvalue curve and the identity line is greatest.

## Shape and texture image generation

We utilized the Frangi filter,<sup>44</sup> which is commonly used for vessel enhancement, to generate the shape images. Frangi filter enhances tubular structures within 2D images by calculating eigenvalues of the Hessian matrix. The eigenvalues are combined into a single measure to enhance contours within images. We chose the Frangi filter for two reasons: (1) it helps eliminate the effect of low-level features like scale or position, and (2) it includes a hyperparameter for shape thickness, which suited our simulations better than traditional edge detectors that often produce very thin, one-pixel-wide edges. For implementation, we used the function ‘‘fibermetric’’ from MATLAB to apply this filter. Object polarity was set as dark, and line width as 5. Pixel values below 60% intensity were set to zero in order to reduce noisy lines for robust generation.

To generate texture images, we shuffled local patches after dividing the original images. Specifically, we first set the width of each local patch, whose width and height are 28 pixels (Figure S3), yielding 16 patches for a 227 × 227 pixel image. The patches were shuffled randomly and then joined together to create the shuffled images. To avoid bias from the class imbalance, we used the same number of images for both shape and texture images.

## Statistical analysis

All sample sizes, significance levels, and statistical methods are indicated in the corresponding text and figure legends. Twosided paired t tests were used for comparisons between 20 DNNs and 20 GbDNNs, except for comparisons with the chance level (one-sample t test, Figure 2D), comparisons across multiple networks (one-way ANOVA, Figure 2E), highly discrete values (Wilcoxon signed-rank test, Figure 4C), and various domain pairs (Wilcoxon signed-rank test, Figures 2F, 3D, 3E, 4D, 5C, and 5D; Wilcoxon rank-sum test, Figure 2I). We used 20 networks to balance computational feasibility and statistical power, confirmed via post-hoc power analysis to detect medium to large effect sizes (Figure 2D, Cohen’s d = 3.919; Figure 3B, Cohen’s d = 2.704; Figure $3 \mathbf { C } ,$ Cohen’s d = 2.445). Normality for all paired t tests was validated with the Lilliefors test (Figure 2D, $p =$

0.4289; Figure 3B, p = 0.3395; Figure 3C, p = 0.1021). Boxplots (Figures 2D–2F, 2I, 3B–3E, 5C, and 5D) show the interquartile range (Q1–Q3), with the horizontal line indicating the median and whiskers representing (Q1 − 1.5 × IQR, Q3 + 1.5 × IQR). Error bars and shaded areas (Figures 2G, 2I, 3F, 3G, 4C, and 4D) indicate standard deviation across 20 networks. Correlations were computed using Pearson correlation (Figures 2I, 3F, and 3G).

## RESOURCE AVAILABILITY

## Lead contact

Requests for further information and resources should be directed to and will be fulfilled by the lead contact, Se-Bum Paik ([sbpaik@kaist.ac.kr](mailto:sbpaik@kaist.ac.kr)).

## Materials availability

The study did not generate new unique reagents.

## Data and code availability

All data were produced by simulations using MATLAB (2023a). The MATLAB codes for generating the data are available at GitHub ([https://github.com/cogilab/Gabor.git](https://github.com/cogilab/Gabor.git)) and have been archived at Zenodo<sup>70</sup> ([https://doi.org/10.5281/zenodo.17573577](https://doi.org/10.5281/zenodo.17573577)). A complete set of Gabor parameters can also be found in the same link.

## ACKNOWLEDGMENTS

This work was supported by the National Research Foundation of Korea (NRF) grants (RS-2022-NR070602 and RS-2025-02304581 to S.-B.P.) and by the Singularity Professor Research Project of KAIST (to S.-B.P.).

## AUTHOR CONTRIBUTIONS

S.-B.P. conceived the project. M.K., S.B., and S.-B.P. designed the model. M.K. performed the simulations. M.K., S.B., and S.-B.P. analyzed the data. M.K. drafted the manuscript and designed the figures. All authors discussed and commented on the manuscript.

## DECLARATION OF INTERESTS

The authors declare that they have no competing interests.

## SUPPLEMENTAL INFORMATION

Supplemental information can be found online at [https://doi.org/10.1016/j.patter.2025.101475](https://doi.org/10.1016/j.patter.2025.101475).

Received: May 6, 2025 Revised: September 6, 2025 Accepted: December 10, 2025 Published: January 30, 2026

## REFERENCES

1. Kudithipudi, D., Aguilar-Simon, M., Babb, J., Bazhenov, M., Blackiston, D., Bongard, J., Brna, A.P., Chakravarthi Raja, S., Cheney, N., Clune, J., et al. (2022). Biological underpinnings for lifelong learning machines. Nat. Mach. Intell. 4, 196–210. [https://doi.org/10.1038/s42256-022-00452-0](https://doi.org/10.1038/s42256-022-00452-0).

2. Flesch, T., Balaguer, J., Dekker, R., Nili, H., and Summerfield, C. (2018). Comparing continual task learning in minds and machines. Proc. Natl. Acad. Sci. USA 115, E10313–E10322. [https://doi.org/10.1073/pnas.1800755115](https://doi.org/10.1073/pnas.1800755115).

3. Pisupati, S., and Niv, Y. (2022). The challenges of lifelong learning in biological and artificial systems. Trends Cogn. Sci. 26, 1051–1053. [https://doi.org/10.1016/j.tics.2022.09.022](https://doi.org/10.1016/j.tics.2022.09.022).

4. Placyk, J.S., and Graves, B. (2001). Foraging behavior of the red-backed salamander (Plethodon cinereus) under various lighting conditions. J. Herpetol. 35, 521–524. [https://doi.org/10.2307/1565976](https://doi.org/10.2307/1565976).

5. McCloskey, M., and Cohen, N.J. (1989). Catastrophic interference in connectionist networks: The sequential learning problem. In Psychology of Learning and Motivation, G.H. Bower, ed. (Academic Press), pp. 109–165. [https://doi.org/10.1016/s0079-7421(08)60536-8](https://doi.org/10.1016/s0079-7421%2808%2960536-8).

6. van de Ven, G.M., Tuytelaars, T., and Tolias, A.S. (2022). Three types of incremental learning. Nat. Mach. Intell. 4, 1185–1197. [https://doi.org/10.1038/s42256-022-00568-3](https://doi.org/10.1038/s42256-022-00568-3).

7. French, R.M. (1999). Catastrophic forgetting in connectionist networks. Trends Cogn. Sci. 3, 128–135. [https://doi.org/10.1016/s1364-6613(99)01294-2](https://doi.org/10.1016/s1364-6613%2899%2901294-2).

8. Robins, A. (1995). Catastrophic forgetting, rehearsal and pseudorehearsal. Conn. Sci. 7, 123–146. [https://doi.org/10.1080/09540099550039318](https://doi.org/10.1080/09540099550039318).

9. Mirza, M.J., Masana, M., Possegger, H., and Bischof, H. (2022). An efficient Domain-Incremental learning approach to drive in all weather conditions. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 3001–3011. [https://doi.org/10.1109/CVPRW56347.2022.00339](https://doi.org/10.1109/CVPRW56347.2022.00339).

10. [Lomonaco, V., and Maltoni, D. (2017). CORe50: A new dataset and benchmark for continuous object recognition. In Proceedings of the Conference on Robot Learning (CoRL), pp. 17–26](http://refhub.elsevier.com/S2666-3899%2825%2900323-X/sref10).

11. Ko, H., Cossell, L., Baragli, C., Antolik, J., Clopath, C., Hofer, S.B., and Mrsic-Flogel, T.D. (2013). The emergence of functional microcircuits in visual cortex. Nature 496, 96–100. [https://doi.org/10.1038/nature12015](https://doi.org/10.1038/nature12015).

12. Bonin, V., Histed, M.H., Yurgenson, S., and Reid, R.C. (2011). Local diversity and fine-scale organization of receptive fields in mouse visual cortex. J. Neurosci. 31, 18506–18521. [https://doi.org/10.1523/JNEUROSCI.2974-11.2011](https://doi.org/10.1523/JNEUROSCI.2974-11.2011).

13. Ringach, D.L. (2002). Spatial structure and symmetry of simple-cell receptive fields in macaque primary visual cortex. J. Neurophysiol. 88, 455–463. [https://doi.org/10.1152/jn.2002.88.1.455](https://doi.org/10.1152/jn.2002.88.1.455).

14. Lecun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998). Gradient-based learning applied to document recognition. Proc. IEEE 86, 2278–2324. [https://doi.org/10.1109/5.726791](https://doi.org/10.1109/5.726791).

15. He, K., Zhang, X., Ren, S., and Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on imagenet classification. In Proceedings of the IEEE International Conference on Computer Vision (ICCV), pp. 1026–1034. [https://doi.org/10.1109/ICCV.2015.123](https://doi.org/10.1109/ICCV.2015.123).

16. [Krizhevsky, A., Sutskever, I., and Hinton, G.E. (2012). ImageNet classification with deep convolutional neural networks. Adv. Neural Inf. Process. Syst. 25, 1097–1105](http://refhub.elsevier.com/S2666-3899%2825%2900323-X/sref13).

17. Niell, C.M., and Stryker, M.P. (2008). Highly selective receptive fields in mouse visual cortex. J. Neurosci. 28, 7520–7536. [https://doi.org/10.1523/JNEUROSCI.0623-08.2008](https://doi.org/10.1523/JNEUROSCI.0623-08.2008).

18. Gö decke, I., and Bonhoeffer, T. (1996). Development of identical orientation maps for two eyes without common visual experience. Nature 379, 251–254. [https://doi.org/10.1038/379251a0](https://doi.org/10.1038/379251a0).

19. Kourtzi, Z., Betts, L.R., Sarkheil, P., and Welchman, A.E. (2005). Distributed neural plasticity for shape learning in the human visual cortex. PLoS Biol. 3, e204. [https://doi.org/10.1371/journal.pbio.0030204](https://doi.org/10.1371/journal.pbio.0030204).

20. Hubel, D.H., and Wiesel, T.N. (1963). Receptive fields of cells in striate cortex of very young, visually inexperienced kittens. J. Neurophysiol. 26, 994–1002. [https://doi.org/10.1152/jn.1963.26.6.994](https://doi.org/10.1152/jn.1963.26.6.994).

21. Crair, M.C., Gillespie, D.C., and Stryker, M.P. (1998). The role of visual experience in the development of columns in cat visual cortex. Science 279, 566–570. [https://doi.org/10.1126/science.279.5350.566](https://doi.org/10.1126/science.279.5350.566).

22. Chapman, B., Stryker, M.P., and Bonhoeffer, T. (1996). Development of orientation preference maps in ferret primary visual cortex. J. Neurosci. 16, 6443–6453. [https://doi.org/10.1523/jneurosci.16-20-06443.1996](https://doi.org/10.1523/jneurosci.16-20-06443.1996).

23. Hubel, D.H., and Wiesel, T.N. (1974). Sequence regularity and geometry of orientation columns in the monkey striate cortex. J. Comp. Neurol. 158, 267–293. [https://doi.org/10.1002/cne.901580304](https://doi.org/10.1002/cne.901580304).

24. Paik, S.-B., and Ringach, D.L. (2011). Retinal origin of orientation maps in visual cortex. Nat. Neurosci. 14, 919–925. [https://doi.org/10.1038/nn.2824](https://doi.org/10.1038/nn.2824).

25. Song, M., Jang, J., Kim, G., and Paik, S.-B. (2021). Projection of orthogonal tiling from the retina to the visual cortex. Cell Rep. 34, 108581. [https://doi.org/10.1016/j.celrep.2020.108581](https://doi.org/10.1016/j.celrep.2020.108581).

26. Kim, G., Jang, J., and Paik, S.-B. (2021). Periodic clustering of simple and complex cells in visual cortex. Neural Netw. 143, 148–160. [https://doi.org/10.1016/j.neunet.2021.06.002](https://doi.org/10.1016/j.neunet.2021.06.002).

27. Hubel, D.H., Wiesel, T.N., and LeVay, S. (1977). Plasticity of ocular dominance columns in monkey striate cortex. Philos. Trans. R. Soc. Lond. B Biol. Sci. 278, 377–409. [https://doi.org/10.1098/rstb.1977.0050](https://doi.org/10.1098/rstb.1977.0050).

28. Hirsch, H.V., and Spinelli, D.N. (1970). Visual experience modifies distribution of horizontally and vertically oriented receptive fields in cats. Science 168, 869–871. [https://doi.org/10.1126/science.168.3933.869](https://doi.org/10.1126/science.168.3933.869).

29. Crist, R.E., Li, W., and Gilbert, C.D. (2001). Learning to see: experience and attention in primary visual cortex. Nat. Neurosci. 4, 519–525. [https://doi.org/10.1038/87470](https://doi.org/10.1038/87470).

30. [Dapello, J., Marques, T., Schrimpf, M., Geiger, F., Cox, D.D., and DiCarlo, J.J. (2020). Simulating a primary visual cortex at the front of CNNs improves robustness to image perturbations. Adv. Neural Inf. Process. Syst. 33, 13073–13087](http://refhub.elsevier.com/S2666-3899%2825%2900323-X/sref30).

31. De Valois, R.L., Yund, E.W., and Hepler, N. (1982). The orientation and direction selectivity of cells in macaque visual cortex. Vision Res. 22, 531–544. [https://doi.org/10.1016/0042-6989(82)90112-2](https://doi.org/10.1016/0042-6989%2882%2990112-2).

32. De Valois, R.L., Albrecht, D.G., and Thorell, L.G. (1982). Spatial frequency selectivity of cells in macaque visual cortex. Vision Res. 22, 545–559. [https://doi.org/10.1016/0042-6989(82)90113-4](https://doi.org/10.1016/0042-6989%2882%2990113-4).

33. Li, D., Yang, Y., Song, Y.-Z., and Hospedales, T.M. (2017). Deeper, broader and artier domain generalization. In Proceedings of the IEEE International Conference on Computer Vision (ICCV), pp. 5543–5551. [https://doi.org/10.1109/ICCV.2017.591](https://doi.org/10.1109/ICCV.2017.591).

34. Kullback, S., and Leibler, R.A. (1951). On information and sufficiency. Ann. Math. Statist. 22, 79–86. [https://doi.org/10.1214/aoms/1177729694](https://doi.org/10.1214/aoms/1177729694).

35. Wang, Q., Kulkarni, S.R., and Verdu, S. (2009). Divergence estimation for multidimensional densities via k-nearest-neighbor distances. IEEE Trans. Inf. Theory 55, 2392–2405. [https://doi.org/10.1109/tit.2009.2016060](https://doi.org/10.1109/tit.2009.2016060).

36. Bao, P., She, L., McGill, M., and Tsao, D.Y. (2020). A map of object space in primate inferotemporal cortex. Nature 583, 103–108. [https://doi.org/10.1038/s41586-020-2350-5](https://doi.org/10.1038/s41586-020-2350-5).

37. [Kaufman, L., and Rousseeuw, P.J. (2009). Finding Groups in Data: An Introduction to Cluster Analysis (John Wiley & Sons)](http://refhub.elsevier.com/S2666-3899%2825%2900323-X/sref37).

38. Baek, S., Song, M., Jang, J., Kim, G., and Paik, S.-B. (2021). Face detection in untrained deep neural networks. Nat. Commun. 12, 7328. [https://doi.org/10.1038/s41467-021-27606-9](https://doi.org/10.1038/s41467-021-27606-9).

39. Natekar, P., and Sharma, M. (2020). Representation based complexity measures for predicting generalization in deep learning. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2012.02775](https://doi.org/10.48550/arXiv.2012.02775).

40. Cheon, J., Baek, S., and Paik, S.-B. (2022). Invariance of object detection in untrained deep neural networks. Front. Comput. Neurosci. 16, 1030707. [https://doi.org/10.3389/fncom.2022.1030707](https://doi.org/10.3389/fncom.2022.1030707).

41. Sigala, N., and Logothetis, N.K. (2002). Visual categorization shapes feature selectivity in the primate temporal cortex. Nature 415, 318–320. [https://doi.org/10.1038/415318a](https://doi.org/10.1038/415318a).

42. [Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F.A., and Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. In Proceedings of the International Conference on Learning Representations (ICLR)](http://refhub.elsevier.com/S2666-3899%2825%2900323-X/sref42).

43. Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., and Wichmann, F.A. (2020). Shortcut learning in deep neural networks. Nat. Mach. Intell. 2, 665–673. [https://doi.org/10.1038/s42256-020-00257-z](https://doi.org/10.1038/s42256-020-00257-z).

44. Frangi, A.F., Niessen, W.J., Vincken, K.L., and Viergever, M.A. (1998). Multiscale vessel enhancement filtering. In Medical Image Computing and Computer-Assisted Intervention – MICCAI’98. Lect. Notes Comput. Sci. 1496, 130–137. [https://doi.org/10.1007/BFb0056195](https://doi.org/10.1007/BFb0056195).

45. [Zhang, T., and Zhu, Z. (2019). Interpreting adversarially trained convolutional neural networks. In Proceedings of the International Conference on Machine Learning (ICML), pp. 7502–7511](http://refhub.elsevier.com/S2666-3899%2825%2900323-X/sref45).

46. Tavazoie, S.F., and Reid, R.C. (2000). Diverse receptive fields in the lateral geniculate nucleus during thalamocortical development. Nat. Neurosci. 3, 608–616. [https://doi.org/10.1038/75786](https://doi.org/10.1038/75786).

47. Ringach, D.L. (2004). Haphazard wiring of simple receptive fields and orientation columns in visual cortex. J. Neurophysiol. 92, 468–476. [https://doi.org/10.1152/jn.01202.2003](https://doi.org/10.1152/jn.01202.2003).

48. Jang, J., and Paik, S.-B. (2017). Interlayer repulsion of retinal ganglion cell mosaics regulates spatial organization of functional maps in the visual cortex. J. Neurosci. 37, 12141–12152. [https://doi.org/10.1523/JNEUROSCI.1873-17.2017](https://doi.org/10.1523/JNEUROSCI.1873-17.2017).

49. Sengpiel, F., Gö decke, I., Stawinski, P., Hü bener, M., Lö wel, S., and Bonhoeffer, T. (1998). Intrinsic and environmental factors in the development of functional maps in cat visual cortex. Neuropharmacology 37, 607–621. [https://doi.org/10.1016/s0028-3908(98)00034-3](https://doi.org/10.1016/s0028-3908%2898%2900034-3).

50. Chen, C., and Regehr, W.G. (2000). Developmental remodeling of the retinogeniculate synapse. Neuron 28, 955–966. [https://doi.org/10.1016/s0896-6273(00)00166-5](https://doi.org/10.1016/s0896-6273%2800%2900166-5).

51. Jin, J., Wang, Y., Swadlow, H.A., and Alonso, J.M. (2011). Population receptive fields of ON and OFF thalamic inputs to an orientation column in visual cortex. Nat. Neurosci. 14, 232–238. [https://doi.org/10.1038/nn.2729](https://doi.org/10.1038/nn.2729).

52. Tsao, D.Y., Freiwald, W.A., Knutsen, T.A., Mandeville, J.B., and Tootell, R.B.H. (2003). Faces and objects in macaque cerebral cortex. Nat. Neurosci. 6, 989–995. [https://doi.org/10.1038/nn1111](https://doi.org/10.1038/nn1111).

53. Singer, J.J.D., Cichy, R.M., and Hebart, M.N. (2023). The spatiotemporal neural dynamics of object recognition for natural images and line drawings. J. Neurosci. 43, 484–500. [https://doi.org/10.1523/JNEUROSCI.1546-22.2022](https://doi.org/10.1523/JNEUROSCI.1546-22.2022).

54. Elder, J.H., and Velisavljevic, � L. (2009). Cue dynamics underlying rapid detection of animals in natural scenes. J. Vis. 9, 7. [https://doi.org/10.1167/9.7.7](https://doi.org/10.1167/9.7.7).

55. Needham, A. (1999). The role of shape in 4-month-old infants’ object segregation. Infant Behav. Dev. 22, 161–178. [https://doi.org/10.1016/s0163-6383(99)00008-9](https://doi.org/10.1016/s0163-6383%2899%2900008-9).

56. Quinn, P.C., Eimas, P.D., and Tarr, M.J. (2001). Perceptual categorization of cat and dog silhouettes by 3- to 4-month-old infants. J. Exp. Child Psychol. 79, 78–94. [https://doi.org/10.1006/jecp.2000.2609](https://doi.org/10.1006/jecp.2000.2609).

57. Lee, S., Hwang, I., Kang, G.-C., and Zhang, B.-T. (2022). Improving robustness to texture bias via shape-focused augmentation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW), pp. 4322–4330. [https://doi.org/10.1109/cvprw56347.2022.00478](https://doi.org/10.1109/cvprw56347.2022.00478).

58. Serre, T., Wolf, L., Bileschi, S., Riesenhuber, M., and Poggio, T. (2007). Robust object recognition with cortex-like mechanisms. IEEE Trans. Pattern Anal. Mach. Intell. 29, 411–426. [https://doi.org/10.1109/TPAMI.2007.56](https://doi.org/10.1109/TPAMI.2007.56).

59. [Kubilius, J., Schrimpf, M., Hong, H., Majaj, N., Rajalingham, R., Issa, E.B., Kar, K., Bashivan, P., Prescott-Roy, J., Schmidt, K., et al. (2019). Brain-like object recognition with high-performing shallow recurrent ANNs. Adv. Neural Inf. Process. Syst. 32, 12785–12796](http://refhub.elsevier.com/S2666-3899%2825%2900323-X/sref59).

60. Evans, B.D., Malhotra, G., and Bowers, J.S. (2022). Biological convolutions improve DNN robustness to noise and generalisation. Neural Netw. 148, 96–110. [https://doi.org/10.1016/j.neunet.2021.12.005](https://doi.org/10.1016/j.neunet.2021.12.005).

61. Weiss, K., Khoshgoftaar, T.M., and Wang, D. (2016). A survey of transfer learning. J. Big Data 3, 9. [https://doi.org/10.1186/s40537-016-0043-6](https://doi.org/10.1186/s40537-016-0043-6).

62. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., and Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 248–255. [https://doi.org/10.1109/cvpr.2009.5206848](https://doi.org/10.1109/cvpr.2009.5206848).

63. Farahani, A., Voghoei, S., Rasheed, K., and Arabnia, H.R. (2020). A Brief Review of Domain Adaptation. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2010.03978](https://doi.org/10.48550/arXiv.2010.03978).

64. [Yaroslav Ganin, V.L. (2015). Unsupervised domain adaptation by backpropagation. In Proceedings of the International Conference on Machine Learning (ICML), pp. 1180–1189](http://refhub.elsevier.com/S2666-3899%2825%2900323-X/sref64).

65. Lao, Q., Jiang, X., Havaei, M., and Bengio, Y. (2020). Continuous domain adaptation with variational domain-agnostic feature replay. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2003.04382](https://doi.org/10.48550/arXiv.2003.04382).

66. Hoffman, J., Darrell, T., and Saenko, K. (2014). Continuous manifold based adaptation for evolving visual domains. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 867–874. [https://doi.org/10.1109/cvpr.2014.116](https://doi.org/10.1109/cvpr.2014.116).

67. [Rolnick, D., Ahuja, A., Schwarz, J., Lillicrap, T.P., and Wayne, G. (2019). Experience replay for continual learning. Advances in Neural Information Processing Systems, 32 (NeurIPS). paper 8458](http://refhub.elsevier.com/S2666-3899%2825%2900323-X/sref67).

68. van de Ven, G.M., Siegelmann, H.T., and Tolias, A.S. (2020). Brain-inspired replay for continual learning with artificial neural networks. Nat. Commun. 11, 4069. [https://doi.org/10.1038/s41467-020-17866-2](https://doi.org/10.1038/s41467-020-17866-2).

69. Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A.A., Milan, K., Quan, J., Ramalho, T., Grabska-Barwinska, A., et al. (2017). Overcoming catastrophic forgetting in neural networks. Proc. Natl. Acad. Sci. USA 114, 3521–3526. [https://doi.org/10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114).

70. Kang, M. (2025). Source Code for Paper: Prewired static visual receptive fields for environment-agnostic perception. Zenodo. [https://doi.org/10.5281/zenodo.17573577](https://doi.org/10.5281/zenodo.17573577).