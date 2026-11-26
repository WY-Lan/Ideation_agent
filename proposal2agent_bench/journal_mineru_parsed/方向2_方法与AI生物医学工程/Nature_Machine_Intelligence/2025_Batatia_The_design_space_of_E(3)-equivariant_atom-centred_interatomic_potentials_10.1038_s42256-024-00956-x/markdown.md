**Article**

[https://doi.org/10.1038/s42256-024-00956-x](https://doi.org/10.1038/s42256-024-00956-x)

# The design space of E(3)-equivariant atom-centred interatomic potentials

Received: 8 December 2022

Accepted: 13 November 2024

Published online: 15 January 2025

Check for updates

**Ilyes Batatia**<strong><sup>1,2,8</sup></strong> **, Simon Batzner  3,8, Dávid Péter Kovács**<strong><sup>1</sup></strong>**, Albert Musaelian**<strong><sup>3</sup></strong>, **Gregor N. C. Simm**<strong><sup>1,7</sup></strong>**, Ralf Drautz**<strong><sup>4</sup></strong>**, Christoph Ortner**<strong><sup>5</sup></strong>**, Boris Kozinsky  3,6 & Gábor Csányi  1**

Molecular dynamics simulation is an important tool in computational materials science and chemistry, and in the past decade it has been revolutionized by machine learning. This rapid progress in machine learning interatomic potentials has produced a number of new architectures in just the past few years. Particularly notable among these are the atomic cluster expansion, which unified many of the earlier ideas around atom-density-based descriptors, and Neural Equivariant Interatomic Potentials (NequIP), a message-passing neural network with equivariant features that exhibited state-of-the-art accuracy at the time. Here we construct a mathematical framework that unifies these models: atomic cluster expansion is extended and recast as one layer of a multi-layer architecture, while the linearized version of NequIP is understood as a particular sparsification of a much larger polynomial model. Our framework also provides a practical tool for systematically probing different choices in this unified design space. An ablation study of NequIP, via a set of experiments looking at in- and out-of-domain accuracy and smooth extrapolation very far from the training data, sheds some light on which design choices are critical to achieving high accuracy. A much-simplified version of NequIP, which we call BOTnet (for body-ordered tensor network), has an interpretable architecture and maintains its accuracy on benchmark datasets.

There has been a revolution in atomistic modelling over the past decade, leading to the widespread adoption of machine learning interatomic potentials, particularly in materials science. A broad range of different model architectures have been proposed in the literature. These models are typically constructed to start with a descriptor (an array of numbers) to represent the environment of an atom. The key to the success of these models was making this descriptor invariant under the symmetry group of Euclidean symmetries (translation, rotation and reflection) of three-dimensional space (E(3)), as well as under the permutations of atoms of the same element in the environment<sup>1</sup>. Two examples of such descriptors are the atom-centred symmetry functions (ACSF)<sup>2</sup> and the smooth overlap of atomic positions (SOAP)<sup>3</sup>. Many interatomic potentials have been built using these descriptors and subsequently used to model materials (see corresponding recent reviews<sup>4–6</sup>). More recently, it has been recognized that both of these methods can be understood as special cases of the Atomic Cluster Expansion (ACE)<sup>7,8</sup>. The key idea of ACE was to introduce a complete set of basis functions (using spherical harmonics and an orthogonal radial basis) for the atomic environment that is built using the body-order expansion hierarchy. Many previously proposed descriptors fit into the ACE framework, with the key differences being the maximum order of the body-order expansion (three-body for ACSF and SOAP, four-body for the bispectrum<sup>9</sup> and so on) and specific choices of the radial basis functions<sup>1,7</sup>. An alternative way of defining features analogous to ACE is used by moment tensor potentials<sup>10</sup>, which construct a spanning set for the atomic environment using Cartesian tensors that can be expressed as a linear transformation of the ACE basis. ACE naturally extends to equivariant features and to include variables beyond geometry, such as charges or magnetic moments<sup>11</sup>. For a given descriptor, the atomic energy is fitted using a simple linear map<sup>12</sup>, a Gaussian process<sup>9</sup> or a feed-forward neural network<sup>2</sup>. Other descriptor-based models have been built for entire molecules or structures directly, rather than decomposed into atomic contributions<sup>13–15</sup>.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Engineering Laboratory, University of Cambridge, Cambridge, UK. Department of Chemistry, ENS Paris-Saclay, Université Paris-Saclay, Gif-sur-Yvette, France. John A. Paulson School of Engineering and Applied Sciences, Harvard University, Cambridge, MA, USA. ICAMS, Ruhr-Universität Bochum, Bochum, Germany. <sup>5</sup>Department of Mathematics, University of British Columbia, Vancouver, British Columbia, Canada. <sup>6</sup>Robert Bosch LLC Research and Technology Center, Watertown, MA, USA. Present address: Microsoft Research AI for Science, Cambridge, UK. These authors contributed equally: Ilyes Batatia, Simon Batzner.  e-mail: [ib467@cam.ac.uk](mailto:ib467@cam.ac.uk); [gc121@cam.ac.uk](mailto:gc121@cam.ac.uk)</span></small>

In parallel to the development of models using descriptors of atom-centred environments, other groups explored the use of message-passing neural networks (MPNNs) to fit interatomic potentials. These models represent the atomic structure as a graph in which an edge connects two nodes (atoms) if their distance is smaller than a fixed cutoff. The models then apply a series of convolution or message-passing operations on this graph to learn a representation of the environment of each atom. This learned representation is mapped to the site energy via a readout function (see the Methods for a more detailed description of message-passing potentials). Early models in this class, such as SchNet<sup>16</sup>, Message Passing Neural Networks (MPNN)<sup>17</sup>, PhysNet<sup>18</sup> and DimeNet<sup>19</sup>, used internal features that are invariant under rotations of the input structure.

A key innovation of the Cormorant network<sup>20</sup>, tensor-field networks<sup>21</sup> and steerable 3D convolutional neural networks (CNNs)<sup>22</sup> was to create equivariant internal features that transform (under the symmetry operations of the input) like the irreducible representations of the symmetry group and construct invariants only at the very last step. For example, features inside the network can rotate with the structure just like a Euclidean vector would. To create these equivariant features inside the network, these networks introduced a type of non-linear operation—an equivariant tensor product that couples features via the Clebsch–Gordan coefficients—resulting in output features of a desired symmetry. The idea of coupling equivariant operations with message passing on the graph of atoms was introduced with Neural Equivariant Interatomic Potentials (NequIP)<sup>23</sup> and improved on the state-of-the-art accuracy at the time by a factor of about two across multiple datasets. Several equivariant message-passing models were subsequently published (for example, EGNN<sup>24</sup>, PaiNN<sup>25</sup>, NewtonNet<sup>26</sup>, GemNet<sup>27</sup>, TorchMD-Net<sup>28</sup> and SEGNN<sup>29</sup>). An alternative equivariant deep learning interatomic potential was also introduced recently that does not make use of atom-centred message passing<sup>30</sup> and explicitly demonstrated the scalability of equivariant models to millions of atoms.

In this Article we describe a framework called Multi-ACE with the aim of unifying the mathematical construction of MPNNs and ACE. The construction can be understood as a MPNN using ACE as the convolution in each layer of the network. We set out a comprehensive design space for creating machine learning interatomic potentials that incorporates most previously published models. Previous work has identified a connection between body order and MPNNs<sup>31</sup>. Simultaneously with release of the preprint version of our work<sup>32</sup>, ref. 33 investigated the formal connection between message-passing networks and atomic-density-based descriptors. The authors made the connection by interpreting message-passing networks as multicentred atomic-density representations. Our work extends these ideas by defining a comprehensive design space for atom-centred interatomic potentials and by giving a detailed analysis of each of the components of the framework. We also demonstrate how previously published models correspond to different points in the design space and comprehensively analyse all components of the models.

![](images/page_1_image_6.jpg)

Fig. 1 | Construction of high-body-order ACE features. First a neighbourhood graph is constructed with each node labelled with its state. The one-particle basis is then computed for each edge. After that, a pooling operation is performed to create permutation-invariant A functions of semi-local environments. To construct higher-body-order features, the product basis is formed by taking the tensor products of all coupled indices of the A functions. Finally, to create equivariant messages, the B basis is formed by first specifying the required equivariance and then evaluating the corresponding symmetrization integral. The invariant B basis is shown here.

Two recent papers have demonstrated the usefulness of the Multi-ACE design space. ML-ACE<sup>34</sup> used a fully coupled, invariant stack of Multi-ACE layers corresponding to a point in the design space. They made a connection between MPNNs and ACE via the power-series expansion of the electronic structure Hamiltonian. The second recent paper, building on the preprint<sup>32</sup> of this work, introduced MACE<sup>35</sup>, which uses a tensor-decomposed, equivariant stack of Multi-ACE layers, and showed that just two such layers could reach state-of-the-art accuracy at a reduced computational cost.

Using the Multi-ACE framework, it is possible to systematically probe different modelling choices. We demonstrate this through examples using a code called BOTNet<sup>36</sup> (Body Ordered Tensor Network; described in detail in the Supplementary Information) and present a detailed study on which innovations and ‘tricks’ of the NequIP model are essential to achieving its high accuracy.

## Multi-ACE

In this section, we show how multiple equivariant ACE layers can be combined to build a message-passing model<sup>34,35</sup> (see the Methods for a general introduction to message-passing interatomic potentials and the standard ACE and its equivariant version). The resulting framework encompasses most equivariant MPNN-based interatomic potentials. If a single message-passing layer is used, the framework can be reduced to linear ACE or the other atom-centred descriptor-based models.

![](images/page_2_image_2.jpg)

Fig. 2 | Block structure of weight matrices for an equivariant linear operation. As only linear combinations of features of the same representations $( l _ { 0 } , l _ { 1 } , l _ { 2 } )$ are allowed to interact, the weight matrix is block diagonal.

Using $\sigma _ { i } ^ { ( t ) }$ for a node state and $m _ { i } ^ { ( t ) }$ for an aggregated message at iteration t of central atom $i ,$ we can define the Multi-ACE model as follows. First we identify the message with the output of an equivariant ACE layer and specify how it is used to form the next node state $\sigma _ { i } ^ { ( t + 1 ) }$ The states of the atoms are updated by assigning the output of the previous layer to the feature $\dot { h } _ { i } ^ { ( t + 1 ) } ;$

$$
\begin{array} { r } { \boldsymbol { \sigma } _ { i } ^ { ( t + 1 ) } = \left( \mathbf { r } _ { i } , \theta _ { i } , h _ { i } ^ { ( t + 1 ) } \right) , } \\ { h _ { i } ^ { ( t + 1 ) } = U _ { t } \left( \boldsymbol { \sigma } _ { i } ^ { ( t ) } , m _ { i } ^ { ( t ) } \right) , } \end{array}\tag{1}
$$

where $\mathbf { r } _ { i }$ is the Cartesian position vector of $i ,$ θ are immutable node attributes (e.g. one-hot encoding of atomic numbers), $m _ { i } ^ { ( t ) }$ is a set of messages as defined in equation (21) and $U _ { t } \mathbf { i }$ s the update function for each layer. In most MPNNs, the k channel of the message corresponds to the dimension of the learned embedding of the chemical elements $\S ^ { 1 6 , 2 3 }$ We need to extend the one-particle basis, φ, of equivariant ACE (from equation (13); Methods) to incorporate the dependence on the output of the previous layer, which can be achieved by making it an argument of the $T _ { k c }$ functions:

$$
\phi _ { k v L } ^ { ( t ) } \left( \sigma _ { i } ^ { ( t ) } , \sigma _ { j } ^ { ( t ) } \right) = R _ { k c l _ { 1 } L } ^ { ( t ) } ( r _ { j i } ) Y _ { l _ { 1 } } ^ { m _ { 1 } } ( \hat { \mathbf { r } } _ { j i } ) T _ { k c L } ^ { ( t ) } \left( h _ { j } ^ { ( t ) } , \theta _ { i } , \theta _ { j } \right) ,\tag{2}
$$

where R are radial functions, Y are spherical harmonics, T are generic node embedding functions and v is the local correlation order of each layer $( v   \equiv   l _ { \mathrm { { i } } } m _ { \mathrm { { i } } } c ) , k , c ,$ l are indices, t is the number of message-passing layers, j are neighbouring atoms, $, \theta _ { i }$ are chemical attributes and l is the internal order of the spherical harmonic expansion within the layer in the one-particle basis. We have also added the index L to the one-particle basis to enable a different set of one-particle basis functions to be included for messages $m _ { i , k L M }$ with different symmetry corresponding to L. The one-particle basis can be further extended to encompass attention-based models by adding additional arguments to the $T _ { k c }$ function as $T _ { k c L } ^ { ( t ) } ( h _ { j } ^ { ( t ) } , \{ h _ { k , l = 0 } ^ { ( t ) } \} _ { k \in \mathcal { N } ( i ) } , \theta _ { i } , \theta _ { j } )$ , where 𝒩𝒩(i) represents the neighbours of atom i.

We now relate the equations of the MPNN framework to those of the Multi-ACE framework. First we identify the message function $M _ { t }$ with the one-particle basis of equation (2):

$$
M _ { t } \left( \sigma _ { i } ^ { ( t ) } , \sigma _ { j } ^ { ( t ) } \right) : = M _ { k v L } ^ { ( t ) } \left( \sigma _ { i } ^ { ( t ) } , \sigma _ { j } ^ { ( t ) } \right) = \phi _ { k v L } ^ { ( t ) } \left( \sigma _ { j } ^ { ( t ) } , \sigma _ { i } ^ { ( t ) } \right) .\tag{3}
$$

Next we define the permutation-invariant pooling operation $\textstyle \bigoplus _ { j \in { \mathcal { N } } ( i ) }$

of equation (23). To obtain a symmetric many-body message $m _ { i , k L M } ^ { ( t ) }$ of correlation order ν, the pooling operation must map the one-particle basis that is two-body to a set of many-body symmetric features that can be combined in a learnable way to form the message on each node. This is what the equivariant ACE formalism of ref. 7 achieves. In this way, we obtain the central equation of Multi-ACE:

$$
\left\{ \begin{aligned} m _ { i , k L M } ^ { ( t ) } = & \bigoplus _ { j \in \mathcal { N } ( i ) } M _ { t } \left( \sigma _ { i } ^ { ( t ) } , \sigma _ { j } ^ { ( t ) } \right) \\ = & \sum _ { \eta } w _ { i , k \eta L } ^ { ( t ) } \sum _ { \pmb { v } } \mathcal { C } _ { \eta , \pmb { v } } ^ { L M } \prod _ { \xi = 1 } ^ { \nu } \sum _ { j \in \mathcal { N } ( i ) } \phi _ { k v _ { \xi } L } ^ { ( t ) } \left( \sigma _ { i } ^ { ( t ) } , \sigma _ { j } ^ { ( t ) } \right) , \end{aligned} \right.\tag{4}
$$

where $w _ { i , k \eta l } ^ { ( t ) }$ are learnable weights and ν equals the body order minus 1. $\mathcal { C } _ { \eta , \nu } ^ { L M }$ denotes the generalized Clebsch–Gordan coefficients defined in equation (20) and η enumerates all the combinations for a given symmetry. The general scheme of higher-order message passing is illustrated in Fig. 1.

The update function U<sub>t</sub> from equation (24) corresponds to a learnable linear combination of the uncoupled channels of the symmetrized message and can be written as:

$$
h _ { i , k L M } ^ { ( t + 1 ) } = U _ { t } \left( \sigma _ { i } ^ { ( t ) } , m _ { i } ^ { ( t ) } \right) = \sum _ { \tilde { k } } W _ { k \tilde { k } L } ^ { ( t ) } m _ { i , \tilde { k } L M } ^ { ( t ) }\tag{5}
$$

where $W ^ { ( t ) }$ is a block diagonal weight array (Fig. 2) of dimension $[ N _ { \mathrm { c h a n n e l s } } \times$ $N _ { \mathrm { c h a n n e l s } } \times L _ { \mathrm { m a x } } ] , N _ { \mathrm { c h a n n e l s } }$ is the number of uncoupled k channels in the message and $L _ { \mathrm { m a x } }$ is the maximum order of symmetry in the message that is passed from one layer to the next. $U _ { t }$ can also depend on the attributes (such as the chemical element) of the central atom via a so-called self-connection (see below for details). The update functions acting on equivariant features can also be nonlinear, but for that to occur, the functions must have a particular form (see ref. 22 and the Supplementary Information). After the Tth layer, a learnable (linear or nonlinear) readout function (that can depend on the final message or all previous ones) gives the site energy of atom i.

We illustrate the choices for the message function, symmetric pooling and update function for three different models in Extended Data Table 1.

## Coupling of channels

One important design choice in ACE models is how channels interact when forming the product basis. This choice affects the scaling of the number of features substantially and is therefore an essential part of the design space. This is best illustrated by considering the degree of freedom regarding the handling of different chemical elements. In the case of general linear ACE, and other similar descriptors such as SOAP, the element channel of the one-particle basis is a discrete index. When forming the higher-order many-body basis functions that will produce the features, these channels are coupled, forming all possible combinations. For example, if there are four different chemical elements, the number of three-body basis functions will be proportional to 4<sup>3</sup>. The alternative approach, employed by most MPNNs, is to map the chemical elements to a set of fixed-length vectors via a learnable transformation. When the higher-order features are formed during the message-passing phase, these channels are not coupled; hence the number of features does not depend on the number of chemical elements. Instead, the channels are mixed during the update phase. These uncoupled channels can also be understood in terms of a tensor decomposition of the fully coupled form as demonstrated in ref. 37.

Similar choices can be made for the radial basis functions. Linear ACE uses orthonormal radial basis functions and forms all possible combinations (up to truncation by the maximum polynomial degree) for the higher-order features. For example, for the three-body functions, the radial part has the form $R _ { 1 } ( r _ { i j } ) R _ { 2 } ( r _ { i k } )$ for all allowed combinations of R. By contrast, NequIP learns a separate (nonlinear) combination of radial features for each one-particle basis, as shown in equation (6). There is therefore a single learnable radial basis function $R _ { k l _ { 1 } l _ { 2 } l } ^ { ( i ) }$ for each channel k, spherical harmonic $l _ { \nu }$ neighbour feature symmetry $l _ { 2 }$ and output symmetry L. The uncoupled channels k are mixed only during the update phase.

Table 1 | Different choices in the Multi-ACE formalism lead to different models in the literature

|  | l<sub>max</sub> | Update L<sub>max</sub> | ν | T | Total correlation order | Tk(<sup>t</sup>c)(hj(<sup>t</sup>),θ<sub>i</sub>,θ<sub>j</sub>) | Coupling (v) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SOAP<sup>3</sup> | ≥3 | 0 | 2 | 1 | ≥3 | δ<sub>ziθi</sub>δ<sub>zjθj</sub> | nlm |
| Linear ACE<sup>12</sup> | ≥1 | 0 | ≥2 | 1 | ≥3 | δ<sub>ziθi</sub>δ<sub>zjθj</sub> | nlm |
| TrACE<sup>37</sup> | ≥2 | 0 | ≥1 | 1 | ≥2 | ∑zWkzδzzi | lm |
| SchNet<sup>16</sup> | 0 | 0 | 1 | ≥ 2 | T | h(j<sup>t</sup>,)kl=0 (scalars) | ∅ |
| DimeNet<sup>19</sup> | 0 | 0 | 2 | ≥ 2 | 2T | h(j<sup>t</sup>,)l=0 (scalars) | ∅ |
| Cormorant<sup>20</sup> | ≥1 | ≥1 | 1 | ≥ 2 | T | <sup>h</sup>(j<sup>t</sup>,)klm (spherical vectors) | lm |
| NequIP<sup>23</sup> | ≥1 | ≥1 | 1 | ≥ 2 | T | <sup>h</sup>(j<sup>t</sup>,)klm (spherical vectors) | l<sub>1</sub>m<sub>1</sub>l<sub>2</sub>m<sub>2</sub> |
| GemNet<sup>27</sup> | ≥1 | ≥1 | 3 | ≥ 2 | T | <sup>h</sup>(j<sup>t</sup>,)klm (spherical vectors) | l<sub>1</sub>m<sub>1</sub>l<sub>2</sub>m<sub>2</sub> |
| MACE<sup>35</sup> | ≥1 | ≥0 | ≥1 | ≥ 1 | ~ν<sup>T</sup> + T | <sup>h</sup>(j<sup>t</sup>,)klm (spherical vectors) | l<sub>1</sub>m<sub>1</sub>l<sub>2</sub>m<sub>2</sub> |
| NewtonNet<sup>26</sup> | 1 | 1 | 1 | ≥ 2 | T | Cartesian vectors | - |
| EGNN<sup>24</sup> | 1 | 1 | 1 | ≥ 2 | T | Cartesian vectors | - |
| PaINN<sup>25</sup> | 1 | 1 | 1 | ≥ 2 | T | Cartesian vectors | - |
| TorchMD-Net<sup>28</sup> | 1 | 1 | 1 | ≥ 2 | T | Cartesian vectors | - |

The interna $. l _ { \mathrm { m a x } }$ specifies the angular information contained on the messaging function Mt indexed by the highest weights of the irreducible representations of O(3). The update $L _ { \mathsf { m a x } }$ specifies the angular information in the update function. The total correlation order corresponds to the correlation order of the entire model as a function of individual atoms. The top nine models correspond to spherical equivariant interatomic potentials, whereas the bottom four models correspond to Cartesian equivariant interatomic potentials. –, not applicable.

The analysis within the design space leads to the question of the optimal amount of coupling within the product basis in the spectrum between the full coupling of linear ACE and lack of coupling in NequIP.

## Interpreting models as Multi-ACE

The Multi-ACE framework includes many of the previously published equivariant message-passing networks. The most basic specification of a Multi-ACE model considers $T , \nu , l _ { \operatorname* { m a x } }$ and $L _ { \mathrm { m a x } }$ . Other choices include the types of feature (Cartesian or spherical basis) and the type of dependence of the radial basis on kcl in equation (2). Note that the pointwise nonlinearities present in some of those models affect both the local correlation and the total correlation, as discussed below. For simplicity, we chose not to consider them in the following discussion. A comparison of the design choices in different models is summarized in Table 1.

The convolution of the SchNet network can be obtained by considering $T \geq 2,   V = 1,   L = 0$ and $l _ { \mathrm { m a x } } = 0$ . The DimeNet invariant message-passing network includes higher-correlation-order messages (more precisely, three-body messages by incorporating angular information), meaning that $T \geq 2, v = 2, L_{ max } = 0$ and $l _ { \mathrm { m a x } } = 5 .$ NequIP corresponds to $T \geq 2, \; \nu = 1, L_{ max } \geq$ 1 and $l_{\max} = L_{\max}$ where the symmetrization of equation (4) can be simplified using ordinary Clebsch-Gordan coefficients, C:

$$
m _ { i , k L M } ^ { ( t ) } = \sum _ { l _ { 1 } m _ { 1 } l _ { 2 } m _ { 2 } } C _ { l _ { 1 } m _ { 1 } , l _ { 2 } m _ { 2 } } ^ { L M } \sum _ { j \in \mathcal { N } ( i ) } R _ { k l _ { 1 } l _ { 2 } L } ^ { ( t ) } ( r _ { j i } ) Y _ { l _ { 1 } } ^ { m _ { 1 } } ( \hat { \mathbf { r } } _ { j i } ) h _ { j , k l _ { 2 } m _ { 2 } } ^ { ( t ) }\tag{6}
$$

The MACE model<sup>35</sup> follows the Multi-ACE message of equation (4) and combines high local correlation order with equivariant messages in a spherical basis.

The models in the lower part of the table do not use a spherical harmonics expansion but work with Cartesian tensors. Nonetheless, they fit into this framework by considering the equivalence of vectors and l = 1 spherical tensors. The coordinate displacements present in EGNN<sup>24</sup> and NewtonNet<sup>26</sup>, for example, can thus be rewritten as an l = 1 spherical expansion of the environment via a change of basis.

![](images/page_3_image_13.jpg)

Fig. 3 | Receptive field of MPNNs. Comparison of the clusters formed by two iterations of message passing with cutoff $\mathbf { \dot { r } _ { c u t } }$ at each iteration on the left for an MPNN and the clusters formed by ACE with cutoff ${ } ^ { \circ } 2 r _ { \mathrm { c u t } }$ on the right. In principle, both methods incorporate information from a distance of up to $2 r _ { \mathrm { c u t } }$ but in the case of the MPNN, only atoms that can be reached through a chain of closer intermediates contribute.

Based on the models presented in Table 1, the Multi-ACE framework lets us identify two main routes that have been taken thus far in building interatomic potentials. The models have either few layers and high local correlation order, like linear ACE (and other descriptor-based models), or many layers and low local correlation order, similar to NequIP.

## Message passing as a chemically inspired sparsification

One central aspect of message-passing models is the treatment of semi-local information: while in approaches such as ACE the atomic energy is only influenced by neighbouring atoms within the local cutoff sphere, the message-passing formalism iteratively propagates information, allowing semi-local information to be communicated. Equivariant MPNNs like NequIP update atom states on the basis of a tensor product between edge features and neighbouring atoms’ states, which leads to ‘chain-like’ information propagation.

Specifically, consider a much-simplified message-passing architecture with a single channel k and an update U that is just the identity:

Table 2 | Root-mean-square error on the 3BPA dataset with NequIP networks of different chemical embedding size

| $N _ { \mathrm { c h a n n e l s } }$ |  | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- |
| Number of parameters |  | 437,336 | 1,130,648 | 3,415,832 | 11,580,440 |
| 300K | E (meV) | 3.7 | 3.1 | 3.0 (0.2) | 2.9 |
|  | F(meVÅ-1) | 12.9 | 11.9 | 11.6 (0.2) | 10.6 |
| 600K | E (meV) | 12.9 | 12.7 | 11.9 (1.1) | 10.7 |
|  | F (meVÅ-1) | 32.1 | 30.3 | 29.4 (0.8) | 26.9 |
| 1,200K | E (meV) | 48.6 | 49.5 | 49.8 (4.0) | 46.0 |
|  | F (meVÅ-1) | 104.2 | 101.6 | 97.1 (5.6) | 86.6 |

Energy (E) and force (F) errors are shown for NequIP networks of increasing feature vector size, trained and tested on configurations of the flexible drug-like molecule 3-(benzyloxy) pyridin-2-amine (3BPA) at the temperatures indicated. All models were trained at 300 K. All results were generated with the nequip code base. Bold numbers correspond to lowest error in each row. Three models were trained (using different random seeds to initialise the weights) with 64 channels, and the standard deviation of the errors are shown in parentheses in the corresponding column.

$$
h _ { i , L M } ^ { ( t + 1 ) } = \sum _ { l _ { 1 } m _ { 1 } l _ { 2 } m _ { 2 } } C _ { l _ { 1 } m _ { 1 } , l _ { 2 } m _ { 2 } } ^ { L M } \sum _ { j \in \mathcal { N } ( i ) } R _ { l _ { 1 } l _ { 2 } L } ^ { ( t ) } ( \boldsymbol { r } _ { j i } ) Y _ { l _ { 1 } } ^ { m _ { 1 } } ( \hat { \mathbf { r } } _ { j i } ) h _ { j , l _ { 2 } m _ { 2 } } ^ { ( t ) } .\tag{7}
$$

We can write out the simple example of a two-layer update explicitly:

$$
\begin{aligned} &h_{i,LM}^{(2)} \\&= \sum_{l_1 m_1 l_2 m_2} C_{l_1 m_1, l_2 m_2}^{LM} \sum_{j_1 \in \mathcal{N}(i)} R_{l_1 l_2 L}^{(t)}(\boldsymbol{r}_{ji}) Y_{l_1}^{m_1}(\hat{\mathbf{r}}_{ji}) h_{j_1, l_2 m_2}^{(1)} \\&= \sum_{l_1 m_1 l_2 m_2} C_{l_1 m_1, l_2 m_2}^{LM} \sum_{j_1 \in \mathcal{N}(i)} R_{l_1 l_2 L}^{(t)}(\boldsymbol{r}_{ji}) Y_{l_1}^{m_1}(\hat{\mathbf{r}}_{ji}) \\&\quad \sum_{j_2 \in \mathcal{N}(j_1)} R_{l_2}^{(t)}(\boldsymbol{r}_{ji}) Y_{l_2}^{m_2}(\hat{\mathbf{r}}_{ji}) h_{j_2}^{(0)}\end{aligned}\tag{8}
$$

where we have assumed that $h _ { j _ { 2 } } ^ { ( 0 ) }$ is a scalar, learnable embedding of the chemical elements, such that it does not possess l.

This defines a pattern of information flow in which the state o $\mathbf { f } j _ { 2 }$ is first passed on to atom j<sub>1</sub>, resulting in the $( j _ { 2 } j _ { 1 } )$ correlation being captured. This is then passed on to atom i, which encodes the three-body interaction between atoms $( i , j _ { 1 } j _ { 2 } )$ on atom i. This scheme induces a chain-wise propagation mechanism $( j _ { 2 }   \rightarrow j _ { 1 }   \rightarrow i )$ , which is different from local models like ACE, in which the three-body correlation on atom i stems from an interaction between $( i _ { j _ { 1 } } )$ and $( i , j _ { 2 } )$

One can then, under the assumption of linearity, view equivariant MPNNs as a sparsification of an equivalent one-layer ACE model that instead has a larger cutoff radius $\mathbf { r } _ { \mathrm { c u t , A C E } } = \mathbf { T } \times \mathbf { r } _ { \mathrm { c u t , M P N N } } ,$ where $r _ { \mathsf { c u t , A C E } }$ is the maximal distance of atoms that can see each other in a T-layer MPNN. While in a one-layer ACE, all clusters with central atom i would be considered, the MPNN formalism sparsifies this to only include walks along the graph (the topology of which is induced by local cutoffs) of length T that end on atom i.

In practice, for typical settings of $T , r _ { \mathrm { c u t } }$ and ν, a local model like ACE with a cutoff of T × $r _ { \mathrm { c u t } }$ would be impractical due to the large number of atoms in the neighbourhood. Moreover, the clusters created by atom-centred representations for an equivalent cutoff to MPNNs are less physical, as illustrated in Fig. 3. Most physical interactions in chemistry are short-range and semi-local information propagates in a chain-like mechanism, thus making the message-passing sparsification correspond to the chemical bond topology. A more in-depth discussion on the relationship between message passing and semi-local information can be found in refs. 33,34.

## Choices in the equivariant interatomic potential design space

To render the Multi-ACE theory set out above of practical use, we analysed the design space of E(3)-equivariant interatomic potentials. We focused on two equivariant message-passing models: NequIP<sup>23</sup> and its linearized body-order version, BOTNet<sup>36</sup> (see the Supplementary Information for the precise architecture of BOTNet). We show how specific choices in the design space affect the performance of the models in terms of in-domain accuracy and smooth extrapolation and compare them with linear ACE, which is at a very different point of the framework.

## One-particle basis

The one-particle basis is at the core of any message-passing interatomic potential (Methods). In the most general case, the one-particle basis is denoted $\phi _ { k v L } ^ { ( t ) } ( \sigma _ { i } ^ { ( t ) } , \sigma _ { j } ^ { ( t ) } )$ as introduced in equation (2). Below, we analyse some of the choices that can be made regarding the treatment of the chemical elements via the $T _ { k c L } ^ { ( t ) } ( h _ { j } ^ { ( t ) } , \theta _ { i } , \theta _ { j } )$ functions and the treatment of $R _ { k c l _ { 1 } L } ^ { ( t ) } ( \boldsymbol { r } _ { j i } ) .$

**Treatment of the chemical elements.** The continuous embedding used in MPNNs is analogous to having many separate linear ACEs that are all sensitive to the chemical elements in a different learnable way. After each message-passing step, the chemical element channels are mixed via a learnable transformation. It is interesting to note that the chemical identity of the neighbouring atom (the sender) only enters directly at iteration t = 0 when $h _ { i } ^ { ( 0 ) }$ is the one-hot encoding of the chemical elements; after this it is only indirectly dependent on the sender element via the output of the previous layer.

In this section we analyse the effect of increasing $k ,$ which corresponds to the dimension of the chemical element embedding. Table 2 compares NequIP models with increasing k. The number of uncoupled (chemical) channels substantially affects the number of parameters. However, the scaling is nearly linear with the number of channels, rather than a power law (equal to the correlation order) with the number of different elements, which would be the case if a discrete chemical element index and the complete linear ACE basis were used. The formal relationship between the fully coupled and uncoupled treatments of the chemical elements is described in ref. 37. It is also interesting to note that, as is typical in deep learning, over-parameterized models often achieve better results<sup>38</sup> not only in-domain (at low temperature) but also when extrapolating out-of-domain (at high temperature).

A further advantage of the element embedding approach is that it allows some alchemical learning. The embeddings can learn a latent representation of the chemical elements and provide meaningful pre-dictions for combinations of elements that do not appear simultaneously in the training set<sup>39</sup>. A demonstration of this alchemical learning is also presented in the Supplementary Information to compare NequIP and BOTNet to the non-element-embedded linear ACE. The experiment shows how the element embedding leads to physically sensible dimer curves, even for interactions that are not present in the training set.

**Radial basis.** There is considerable freedom in choosing a functional form for $R _ { k c l _ { 1 } L } ^ { ( t ) } ( \boldsymbol { r } _ { j i } )$ . In the context of atom-density-based environment representations such as SOAP<sup>3</sup>, ACSF<sup>2</sup> and the bispectrum $( \mathrm { S N A P } ) ^ { 4 0 }$ the importance of the radial basis has been long known, and many strategies have been developed to improve it. Adopting the best radial basis has been a continuous source of improvement for models in the past. For example, in the case of SOAP, improving the radial basis led to models that were more efficient, smoother and faster<sup>41–45</sup>.

The most straightforward choice for a radial basis, used (for example) by linear ACE, is a set of fixed orthogonal polynomial basis functions that are the same for each chemical element and do not depend on l. The dependence on the atom types only enters via the distance transform<sup>12,46</sup>. This distance transform scales the interatomic distances to be in the domain of the orthogonal radial basis. Its form can be dependent on the chemical elements of the two atoms, accounting for the differences in atomic radii.

Table 3 | Root-mean-square energy and force errors on the 3BPA dataset for different choices of nonlinear and linear models

<table><tr><td colspan="2">Model</td><td>NequlP tanh</td><td>NequlP Silu</td><td>NequlP linear</td><td>BOTNet linear</td><td>BOTNet</td></tr><tr><td colspan="2">Code</td><td>botnet</td><td>nequip</td><td>botnet</td><td>botnet</td><td>botnet</td></tr><tr><td rowspan="2">300K</td><td>E(meV)</td><td>4.8</td><td>3.0 (0.2)</td><td>3.7</td><td>3.3</td><td>3.1 (0.13)</td></tr><tr><td>F (meVÅ-1)</td><td>18.5</td><td>11.6 (0.2)</td><td>13.9</td><td>12.0</td><td>11.0 (0.14)</td></tr><tr><td rowspan="2">600K</td><td>E (meV)</td><td>20.1</td><td>11.9 (1.1)</td><td>15.4</td><td>11.8</td><td>11.5 (0.6)</td></tr><tr><td>F(meVÅ-1)</td><td>42.5</td><td>29.4 (0.8)</td><td>34.1</td><td>30.0</td><td>26.7 (0.29)</td></tr><tr><td rowspan="2">1,200K</td><td>E(meV)</td><td>75.7</td><td>49.8 (4.0)</td><td>61.92</td><td>53.7</td><td>39.1 (1.1)</td></tr><tr><td>F(meVÅ-1)</td><td>156.1</td><td>97.1 (5.6)</td><td>109.5</td><td>97.8</td><td>81.1 (1.5)</td></tr></table>

Models in the first two columns of data use $\lambda = \sqrt { \left\langle \# \mathcal { N } ( k ) \right\rangle _ { k } }$ and the models in the remaining columns use $\lambda = \left\langle \# \mathcal { N } ( k ) \right\rangle _ { k }$ (Supplementary Information). Linear models refer to models without any nonlinear activation. Bold numbers correspond to lowest error in each row.

Recently, much work has shown that it can be advantageous to optimize the radial basis in a data-driven way. This can be done a priori<sup>47</sup> or can be optimized during the training of the model<sup>48</sup>.

NequIP also uses a learnable radial basis that is dependent on the tuple $( k ,   l _ { 1 } ,   l _ { 2 } ,   L )$ , where l1 corresponds to the representation of the spherical harmonics $Y _ { l _ { 1 } } ^ { m _ { 1 } } ( \hat { \mathbf { r } } _ { j i } ) , l _ { 2 }$ to the representation of the equivariant message $h _ { j , l _ { 2 } m _ { 2 } } ^ { ( t ) }$ and there is a different radial basis for each L:

$$
R _ { k l _ { 1 } l _ { 2 } L } ^ { ( t ) } ( r _ { j i } ) = \mathrm { M L P } \left( R _ { n } ( r _ { j i } ) f _ { \mathrm { c u t } } ( r _ { j i } ) \right) ,\tag{9}
$$

where MLP is a multi-layer perceptron. Typically, the number of layers used in this MLP is three. $R _ { n }$ are a set of Bessel basis polynomials and $f _ { \mathrm { c u t } } ( r _ { j i } )$ is a cutoff function such that lim $r _ { j i } { \scriptstyle \rightarrow 0 } f _ { \mathrm { c u t } } ( r _ { j i } ) = 0$ but orthogonality of the different basis functions is not enforced. This type of radial basis allows improved flexibility in spatial resolution when combining features of different symmetries. We refer to this radial basis as the element-agnostic radial basis, as it is independent of the chemical elements.

BOTNet uses a similar learnable radial basis, but it is also dependent on the sender atom chemical element. This is achieved by forming radial basis functions with the k multi-index running over $N _ { \mathrm { c h a n n e l s } } = N _ { \mathrm { e m } }$ $\scriptstyle { \mathsf { b e d d i n g } } \times { \mathsf { N } } _ { \mathrm { e l e m e n t s } } .$ This means that BOTNet will have a separate radial basis in each chemical embedding channel for each neighbour chemical element and that the $T _ { k c }$ function will pick up the appropriate one via its dependence on θ<sub>j</sub> (see equation (2)). This radial basis can be written as:

$$
R _ { k l _ { 1 } l _ { 2 } L } ^ { ( t ) } ( \boldsymbol { r } _ { j i } ) = \sum _ { n } W _ { k n ( l _ { 1 } l _ { 2 } L ) } ^ { ( t ) } R _ { n } ( \boldsymbol { r } _ { j i } ) f _ { \mathrm { c u t } } ( \boldsymbol { r } _ { j i } ) ,\tag{10}
$$

where $W _ { k n ( l _ { 1 } l _ { 2 } L ) } ^ { ( t ) }$ is an array of weights of dimensions $[ N _ { \mathrm { c h a n n e l s } } , N _ { \mathrm { b a s i s } } , N _ { \mathrm { p a t h s } } ] ,$ $N _ { \mathsf { b a s i s } }$ is the number of Bessel basis functions $R _ { n }$ and $N _ { \mathrm { p a t h s } }$ is the number of combination of products of a given symmetry between the equivariant feature $h _ { j , l _ { 2 } m _ { 2 } }$ and the spherical harmonics. We refer to this type of radial basis as the element-dependent radial basis because it explicitly depends on the chemical element of atom j via the weight array.

We have observed that the element-dependent radial basis gives better training and validation accuracy. However, for extreme extrapolation (such as with bond breaking), we have found that the agnostic radial basis is a better choice, particularly with the correct normalization (as discussed in the Supplementary Information).

## Nonlinear activations

The body ordering, as defined in the Methods, is a central property of classical force fields and has proved to be a very successful approximation of quantum mechanical systems<sup>8</sup>. The linear version of ACE is body ordered by construction, but most other machine learning approaches do not have this structure. The use of body-ordered models was thought to be beneficial because it enforces the learning of low-dimensional representations of the data, which is an excellent inductive bias for better extrapolation. In the following, we analyse different nonlinear activations and their effects on body ordering.

The ACE message-passing equation in equation (4) is a nonlinear operation and is fundamentally related to the tensor product of the O(3) group. The effect of this tensor-product nonlinearity is to increase the body order of each layer by ν. Most previously published MPNN architectures have ν = 1. Beyond the tensor product, it is possible to include other types of nonlinearity in $U _ { t }$ of equation (1) by taking $U _ { t } = \left( \sigma _ { i } ^ { ( t ) } , m _ { i } ^ { ( t ) } \right) = \mathcal { F } \left( W ^ { ( t ) } m _ { i } ^ { ( t ) } \right)$ where ℱ is a generic nonlinear function and $W ^ { ( t ) }$ is an $[ N _ { \mathrm { c h a n n e l s } } \times N _ { \mathrm { c h a n n e l s } } \times ( L _ { \mathrm { m a x } } + 1 ) ]$ learnable weight matrix that linearly mixes k. It is important to note that ℱ does not preserve equivariance when applied to equivariant features. A common strategy is to use gated equivariant nonlinearities, which are summarized in the Supplementary Information. In the following, when we compare non-linearities the models differ only in the choice of nonlinearities applied to the invariant parts of the models; the equivariant nonlinearities are always kept the same.

If the model is explicitly body-ordered and equivariant, only a smaller subset of nonlinearities that preserve the equivariance can then be used. The central remark is that a nonlinearity preserves body ordering if it admits a finite Taylor expansion. A detailed example showing how the Sigmoid Linear Unit (SiLU) nonlinearity destroys the body-ordered structure is presented in the Supplementary Information. Two types of nonlinearity preserve the body-ordered structure; the first is known as the kernel trick and consists of using nonlinearities with a finite Taylor expansion (such as the squared norm) to raise the body order of the representation<sup>3</sup>.

The approach taken in designing BOTNet was to create a bodyordered model during the first five message-passing layers by removing all nonlinear activations from the update but making the last readout nonlinear with an infinite body order. In this way, the last readout function is responsible for representing the residual of the body-order expansion not captured by the first five layers. This energy decomposition enforces the learning of low-dimensional structures because the low-body-order part of the energy appears explicitly. The corresponding energy expansion of BOTNet is:

$$
{ \pmb E } = { \pmb E } ^ { ( 0 ) } + \sum _ { i = 1 } ^ { N } { \pmb E } _ { i } ^ { ( 0 ) } ( { \pmb r } _ { i } ) + \sum _ { 1 \le i < j \le N } ^ { N } { \pmb E } _ { i , j } ^ { ( 1 ) } ( { \pmb r } _ { i } , { \pmb r } _ { j } ) + \cdots + { \pmb E } _ { \mathrm { r e s t } } ,\tag{11}
$$

where $\pmb { E } _ { \mathrm { r e s t } } = \mathcal { F } ( \pmb { m } ^ { ( T ) } ( \pmb { \mathbf { r } } _ { i _ { 1 } } , \dots , \pmb { \mathbf { r } } _ { i _ { n } } ) )$ is a general nonlinear term that accounts for all of the missing contributions not captured by the pre-vious body-ordered layers.

Models that use different nonlinearities are compared in Table 3. It is clear that in the case of NequIP, the choice of nonlinearity is crucial; using tanh instead of SiLU makes the results significantly worse. This is probably because the tanh function has 0 gradient for large positive and negative inputs, which makes the optimization difficult due to vanishing gradients<sup>49</sup>. This makes models with tanh nonlinearity even worse than not using any nonlinearities at all (other than the tensor product). In the case of BOTNet, we can see that adding a nonlinear layer to a strictly body-ordered model to account for the higher-order terms in the truncated body-ordered expansion significantly improves the results. The normalization row indicates the type of data normalization used for the experiments (for further information on normalization, see the Supplementary Information).

## Discussion

In this Article we have introduced Multi-ACE, a framework in which many previously published E(3)-equivariant (or invariant) machine learning interatomic potentials can be understood. Using this framework, we have identified a large design space and have systematically studied how different choices made in the different models affect the accuracy, smoothness and extrapolation of the fitted interatomic potentials. In the Supplementary Information we show the performance of the equivariant graph neural network models in a broader context, comparing them with earlier approaches.

We used NequIP as an example to probe each of the design choices and created the BOTNet model, which retains the most crucial elements of NequIP (the equivariant tensor product and the learnable residual architecture) but makes different choices for the radial basis, the use of nonlinear activations and readouts, making it an explicitly body-ordered MPNN model. Our study also highlights the crucial importance of internal normalization and the effect of data normalization on both accuracy and extrapolation. One particularly interesting region of the design space relates to the use of locally many-body features in a message-passing model, which has been the subject of investigation in some studies<sup>34,35</sup>.

## Methods

**Equivariant ACE with continuous embedding and uncoupled channels**

ACE<sup>7,8</sup> was originally proposed as a framework for deriving an efficient body-ordered symmetric polynomial basis to represent functions of atomic neighbourhoods. It has been shown that many of the previously proposed symmetrized atomic field representations<sup>1</sup>, such as ACSF<sup>2</sup>, SOAP<sup>3</sup>, moment tensor potential basis functions10 and the hyperspherical bispectrum<sup>9</sup> used by SNAP<sup>40</sup>, can be expressed in terms of the ACE basis<sup>7,8,11,50</sup>.

In the following we present a version of the ACE formalism for deriving E(3)-invariant and equivariant basis functions that incorporates a continuous embedding of chemical elements and will serve as an important building block of the Multi-ACE framework.

**One-particle basis.** The first step in constructing the ACE framework is to define the one-particle basis, which is used to describe the spatial arrangement of atoms j around the atom i:

$$
\phi _ { n l m z _ { i } z _ { j } } ( r _ { j i } ) = R _ { n l z _ { i } z _ { j } } ( r _ { j i } ) Y _ { l } ^ { m } ( \hat { \mathbf { r } } _ { j i } ) ,\tag{12}
$$

where the indices zi and $z _ { j }$ refer to the chemical elements of atoms i and j. The one-particle basis functions are formed as the product of a set of orthogonal radial basis functions $R _ { n l }$ and spherical harmonics Y m. The positional argument $r _ { j i }$ in equation (12) can be obtained from $( \stackrel { i } { \sigma _ { i } ^ { ( t ) } } , \stackrel { } { \sigma _ { i } ^ { ( t ) } } )$ , meaning that the value of the one-particle basis function depends on the states of two atoms.

The formulation in equation (12) uses discrete chemical element labels. The drawback of this approach is that the number of different basis functions rapidly increases with the number of chemical elements in the system. Given S different chemical elements and maximum body order N, the number of basis functions is proportional to S<sup>N</sup>. By contrast, MPNNs typically leverage a learnable mapping from the discrete chemical element labels to a continuous fixed-length representation. Using such an embedding with ACE eliminates the scaling of the number of basis functions with the number of chemical elements. The one-particle basis can be generalized to allow this continuous embedding via a set of functions whose two indices we explain below:

$$
\phi _ { k v } ( \sigma _ { i } , \sigma _ { j } ) = R _ { k c l } ( r _ { j i } ) Y _ { l } ^ { m } ( \hat { \mathbf { r } } _ { j i } ) T _ { k c } ( \theta _ { i } , \theta _ { j } ) ,\tag{13}
$$

where $T _ { k c }$ is a generic function of the chemical attributes $\theta _ { i }$ and θ and is endowed with two indices, k and c, and the radial basis likewise. Of these, c, together with l and m, will be coupled together when we form many-body basis functions (see equation (15)). These coupled indices are collected into a single multi-index (v ≡ lmc) for ease of notation. We refer to k as the uncoupled index.

Beyond the chemical element labels, $T _ { k c }$ can account for the dependence of the one-particle basis functions on other attributes of the atoms, such as the charge, magnetic moment<sup>11</sup> or learnable features. Furthermore, the output of $T _ { k c }$ can be invariant or equivariant to rotations. In the case of equivariant outputs, k (in the uncoupled case) or c (in the coupled case) will themselves be multi-indices that contain additional indices (for example, l′ and m′) that describe the transformation properties of these outputs.

To recover equation (12) with the discrete element labels, we set $\theta _ { i } { , } \theta _ { j }$ to $z _ { i } { , } z _ { j }$ and assume that k ≡ 1 (that is, there are no uncoupled indices). Furthermore, we set c to be a multi-index $( c   \equiv   n z _ { i } z _ { j } )$ with $T _ { k c }$ being an index selector $T _ { k c } = T _ { 1 n z _ { i } z _ { j } } = \delta _ { z _ { i } \theta _ { i } } \delta _ { z _ { j } \theta _ { j } }$ . In this case, the index n of $R _ { n l z _ { i } z _ { j } }$ in equation (12) is also part of c.

In the language of MPNNs, the values of the one-particle basis functions would be thought of as edge features of a graph neural network model. This graph would be directed, as the one-particle basis functions are not symmetric with respect to the swapping of the central atom i and the neighbouring atom j.

**Higher-order basis functions.** A key innovation of ACE was the construction of a complete many-body basis, which can be computed at a constant cost per basis function<sup>51</sup>. The high-body-order features can be computed without having to explicitly sum over all triplets, quadruplets and so on, which is achieved by what came to be called the density trick<sup>1</sup>, introduced originally for the fast evaluation of high-body-order descriptors<sup>3,9</sup>. This allows any E(3)-equivariant function of an atomic neighbourhood to be expanded using a systematic body-ordered expansion at a low computational cost<sup>8</sup>.

The next step of the ACE construction is analogous to traditional message passing: we sum the values of the one-particle basis functions evaluated on the neighbours to form the atomic or A basis. This corresponds to a projection of the one-particle basis on the atomic density. Therefore, in the atomic environment representation literature, this step is often referred to as the density projection<sup>1</sup>:

$$
A _ { i , k \upsilon } = \sum _ { j \in \mathcal { N } ( i ) } \phi _ { k \upsilon } ( \sigma _ { i } , \sigma _ { j } ) .\tag{14}
$$

The A basis is invariant with respect to the permutations of the neighbouring atoms, and its elements are two-body functions in the sense of the definition in equation (27). This means that this basis can represent functions that depend on all neighbours’ positions but can be decomposed into a sum of two-body terms.

Then, to create basis functions with higher body order, we form products of the A basis functions to obtain the product basis, $, A _ { i , k v ^ { \bullet } }$

$$
A _ { i , k \mathbf { v } } = \prod _ { \xi = 1 } ^ { \nu } A _ { i , k \upsilon _ { \xi } } , \quad \mathbf { v } = ( \upsilon _ { 1 } , \dots , \upsilon _ { \nu } ) ,\tag{15}
$$

where ν denotes the correlation order and the array index v collects the multi-indices of the individual A-basis functions, representing a ν tuple. The product basis is a complete basis of permutation-invariant functions of the atomic environment.

Taking the product of νA basis functions results in basis functions of correlation order ν, which thus have body order ν + 1 due to the central atom. In the language of density-based representations, these tensor products correspond to ν correlations of the density of atoms in the atomic neighbourhood<sup>33</sup>.

For example, the $\nu   =   3 ,$ four-body basis functions have the form:

$$
A _ { i , k \mathbf { v } } = A _ { i , k v _ { 1 } } A _ { i , k v _ { 2 } } A _ { i , k v _ { 3 } } ,\tag{16}
$$

where $\mathbf { v }   =   ( v _ { 1 } v _ { 2 } v _ { 3 } )$ . This illustrates the difference between the uncoupled k channels (dimension) and the coupled v channels: we did not form products with respect to the indices collected in k. Note that in linear ACE, as described in refs. 7,8,12, the tensor product is taken with respect to all of the indices (radial, angular and chemical elements) in v, and no uncoupled indices are used.

**Symmetrization of basis functions.** The product basis constructed in the previous section linearly spans the space of permutationally and translationally invariant functions but does not account for rotational invariance or equivariance of the predicted properties or intermediate features. To create rotationally invariant or equivariant basis functions, the product basis must be symmetrized with respect to O(3). The symmetrization takes its most general form as an averaging over all possible rotations of the neighbourhood. In the case of rotationally invariant basis functions, this averaging is expressed as an integral of the product basis over rotated local environments:

$$
B _ { i , k v } : = { \int } _ { O ( 3 ) } A _ { i , k \mathbf { v } } \left( \left\{ Q \cdot \left( \sigma _ { i } , \sigma _ { j } \right) \right\} _ { j \in \mathcal { N } ( i ) } \right) \mathsf { d } Q ,\tag{17}
$$

where we explicitly define the dependence of the product basis on the atomic states, and $Q \cdot ( \sigma _ { i } , \sigma _ { j } ) = ( Q \cdot \sigma _ { i } , Q \cdot \sigma _ { j } )$ denotes the action of the rotation on a pair of atomic states. The above integral is purely formal. To explicitly create a spanning set of the symmetric B functions above, one can instead use tensor contractions as the angular dependence of the product basis is expressed using products of spherical harmonics (see equation (20) below).

The construction of equation (17) is readily generalized if equivariant features are required $\mathbf { l } ^ { 1 1 , 5 2 , 5 3 }$ . If the action of a rotation Q on a feature h is represented by a matrix D(Q), then we can write the equivariance constraint as:

$$
D ( Q ) ^ { - 1 } h \left( \left\{ Q \cdot \left( \sigma _ { i } , \sigma _ { j } \right) \right\} _ { j \in \mathcal { N } ( i ) } \right) = h \left( \left\{ \sigma _ { i } , \sigma _ { j } \right\} _ { j \in \mathcal { N } ( i ) } \right) .\tag{18}
$$

To linearly expand h, the basis functions must satisfy the same symmetries. This is achieved by defining the symmetrized basis as:

$$
B _ { i , k \upsilon , \alpha } = \int _ { \phantom { 0 } O ( 3 ) } ( { D ( Q ) } ^ { - 1 } e _ { \alpha } ) A _ { i , k \upsilon } \left( \left\{ Q \cdot \left( \sigma _ { i } , \sigma _ { j } \right) \right\} _ { j \in \mathcal { N } ( i ) } \right)   \mathsf { d } Q ,\tag{19}
$$

where $e _ { \alpha }$ is a basis of the feature space h. This approach can be applied to parameterize tensors of any order, both in Cartesian and spherical coordinates. For instance, if h represents a Euclidean three vector, $e _ { \alpha }$ can just be the three Cartesian unit vectors, x̂, ŷ and ẑ.

From here we focus on features with spherical L equivariance and label them $h _ { L }$ accordingly, with the corresponding basis functions denoted $B _ { i , k \alpha L M ^ { \prime } }$ The matrices D(Q) become the Wigner-D matrices; that is, $D ^ { L } ( Q )$

The integration over the rotations can be reduced to recursions of products of Wigner-D matrices and carried out explicitly as a tensor contraction<sup>8,53</sup>. It is then possible to create a spanning set of L-equivariant features of the integrals of the types of equations (17) and (19) using linear operations. This can be done by introducing the generalized coupling coefficients:

$$
B _ { i , k \eta , L M } = \sum _ { \mathbf { v } } \mathcal { C } _ { \eta , \mathbf { v } } ^ { L M } A _ { i , k \mathbf { v } } ,\tag{20}
$$

where the output index η enumerates the different possible combinations of $\dot { \mathbf { \nabla } } A _ { i , k \mathbf { v } }$ that have L. For a detailed discussion of the invariant case, see ref. 8.

Using spherical coordinates for the features, $\mathcal { C } _ { \eta , \mathbf { v } } ^ { L M }$ corresponds to the generalized Clebsch–Gordan coefficients and L corresponds to the usual labelling of the O(3) irreducible representations. An additional degree of freedom can be introduced by having a different $A _ { i , k \mathbf { v } L }$ product basis for each L (for example, by choosing different one-particle basis functions depending on L). This is a choice made for NequIP. The creation of symmetric high-body-order basis functions is summarized in Fig. 1.

The functions $B _ { i , k \eta , L M }$ form a spanning set, meaning that all (ν + 1)-body functions with symmetry L of the atomic environment can be represented as a linear combination of B functions<sup>8</sup>. The values of the B functions can be combined into an output $m _ { i , k L M }$ on each atom i and each channel k via a learnable linear transformation:

$$
m _ { i , k L M } = \sum _ { \eta } w _ { k \eta L } B _ { i , k \eta , L M } .\tag{21}
$$

Finally, to generate the target output for atom i, k can be mixed via a learnable (linear or nonlinear) function $\varPhi _ { i , L } = \mathcal { F } ( m _ { i , L } )$ ).

## MPNN potentials

In this section we summarize the MPNN framework<sup>17,54,55</sup> for fitting interatomic potentials and use this framework to elucidate the connections between linear ACE and MPNNs. The comparison of a wide range of models within this framework helps to identify and explain their key similarities and differences.

MPNNs are a class of graph neural networks that can parameterize a mapping from the space of labelled graphs to a vector space of features. They can be used to parameterize interatomic potentials by making atoms correspond to the nodes of the graph, and an edge connects two nodes if their distance is less than $r _ { \mathrm { c u t } } .$ The model maps a set of atoms with element types positioned in the three-dimensional Euclidean space to the total potential energy. Typically, $r _ { \mathrm { c u t } }$ is several times larger than the length of a covalent bond. Thus, the corresponding graph is quite different from the typically drawn bonding graph of a molecule; instead, it represents the spatial relationships between atoms on a larger length scale. We denote the set of neighbours of an atom i (that is, atoms within the cutoff distance) 𝒩𝒩(i).

## Semi-local states

We denote the state of an atom i as the tuple $\sigma _ { i } ^ { ( t ) } ;$

$$
\sigma _ { i } ^ { ( t ) } = \left( \mathbf { r } _ { i } , \theta _ { i } , h _ { i } ^ { ( t ) } \right) ,\tag{22}
$$

where ri denotes the atom’s Cartesian position vector, $, \theta _ { i } ;$ set of its fixed attributes such as the chemical element (typically represented by a one-hot encoding), and $h _ { i } ^ { ( t ) }$ its learnable features. These features, unlike the attributes, are updated after each message-passing iteration t on the basis of the states of the atoms connected to atom i. We refer to the states as semi-local, as the features will ultimately depend on the states of atoms far away (around 10 to 40 Å, depending on the local neighbourhood cutoff and the number of iterations). A smooth cutoff mechanism is employed such that the updates are continuous when atoms leave or enter each other’s local neighbourhood.

## Message-passing formalism

We reformulate the original MPNN equations<sup>17</sup> for atomic states. In general, an MPNN potential consists of a message-passing phase and a readout phase. In the message-passing phase, $\bar { h } _ { i } ^ { ( t ) }$ are updated based on $m _ { i } ^ { ( t ) }$ derived from the states of the neighbouring atoms within the set 𝒩𝒩(i):

$$
m _ { i } ^ { ( t ) } = \frac { 1 } { \lambda } \bigoplus _ { j \in \mathcal { N } ( i ) } M _ { t } \left( \sigma _ { i } ^ { ( t ) } , \sigma _ { j } ^ { ( t ) } \right) ,\tag{23}
$$

where $\textstyle \bigoplus _ { j \in { \mathcal { N } } ( i ) }$ refers to a permutation-invariant pooling operation over the neighbours of atom i, and λ can correspond to, for example, the average number of neighbours across the training set (see the Supplementary Information for a detailed analysis of the role of this normalization). $M _ { t }$ denotes a learnable function acting on the states of atoms i and j. The most widely used permutation-invariant pooling operation is the sum over the neighbours. This operation creates $m _ { i } ^ { ( t ) } ,$ which are two-body in nature—that is, linear combinations of functions that simultaneously depend on the features of only two atoms. Then $m _ { i } ^ { ( t ) }$ can be combined with the features of atom i by a learnable update function, $U _ { t ^ { * } }$

$$
\begin{array} { r } { \boldsymbol { \sigma } _ { i } ^ { ( t + 1 ) } \equiv \left( \mathbf { r } _ { i } , \theta _ { i } , h _ { i } ^ { ( t + 1 ) } \right) = \left( \mathbf { r } _ { i } , \theta _ { i } , U _ { t } \left( \boldsymbol { \sigma } _ { i } ^ { ( t ) } , \boldsymbol { m } _ { i } ^ { ( t ) } \right) \right) . } \end{array}\tag{24}
$$

In $U _ { t } ,$ it is possible to form higher-body-order messages by (for example) applying a square function to the message to obtain a linear combination of three-body functions that simultaneously depend on the central atom and two of its neighbours. Both $M _ { t }$ and $U _ { \nu }$ depend on the iteration index t.

In the readout phase, learnable functions $\mathcal { R } _ { t }$ map the atomic states onto atomic site energies:

$$
E _ { i } = \sum _ { t } \mathcal { R } _ { t } \left( \sigma _ { i } ^ { ( t ) } \right) .\tag{25}
$$

At this point, some models use the atomic states from every iteration, while others use only a single readout function that takes the state after the final iteration and maps it to the site energy.

## Equivariant messages

Physical properties, such as the energy or the dipole moment, transform in specific ways under the action of certain symmetry operations, such as translations and rotations of the atomic coordinates. For atomistic modelling, the E(3) symmetry group is of special interest. For example, if a molecule is rotated in space, the predicted dipole moment should rotate accordingly, whereas the energy should remain unchanged. Here we restricted ourselves to rotational and reflectional symmetries, the O(3) group, as translation invariance can be ensured by working with interatomic displacement vectors $\mathbf { f } _ { j i }   : =   \mathbf { f } _ { j }   -   \mathbf { f } _ { i }$

A straightforward and convenient way to ensure that the outputs of models transform correctly is to impose constraints on the internal representations of the model to respect these symmetries. We categorize the features of an equivariant neural network based on how they transform under the symmetry operations of the inputs. Formally we can think of $m _ { i , L } ^ { ( t ) }$ as a function of the input positions $\mathrm { i }   { \bf r } _ { i }   ($ (here the dependence on attributes $\theta _ { i }$ is suppressed for the sake of brevity). Then we say that $m _ { i , L } ^ { ( t ) }$ is rotationally equivariant (with L) if it transforms according to the irreducible representation L of the symmetry group:

$$
\begin{array} { r l } & { m _ { i , L } ^ { ( t ) } \left( Q \cdot ( \mathbf { r } _ { 1 } , \dots , \mathbf { r } _ { N } ) \right) = D ^ { L } ( Q ) m _ { i , L } ^ { ( t ) } ( \mathbf { r } _ { 1 } , \dots , \mathbf { r } _ { N } ) , } \\ & { \forall Q \in   \mathbf { O } \left( 3 \right) } \end{array}\tag{26}
$$

where $Q \cdot ( \mathbf { r } _ { 1 } , . . . , \mathbf { r } _ { N } )$ denotes the action of an arbitrary rotation matrix Q on the set of atomic positions $( \mathbf { r } _ { 1 } , . . . , \mathbf { r } _ { N } )$ and $D ^ { L } ( Q )$ is the corresponding Wigner-D matrix, the irreducible representations of the O(3) group<sup>56</sup>. Hence, a message indexed by L transforms like the spherical harmonic $Y _ { L } ^ { M }$ under rotation.

An important practical choice for implementing equivariant neural networks is the basis in which features and messages are expressed. For the rest of this Article, we will assume that they are encoded in spherical coordinates. This is in line with many equivariant models such as SOAP-GAP<sup>3</sup>, SNAP<sup>40</sup>, ACE<sup>7,11</sup> and its recursive implementations such as ref. 50, NICE<sup>53</sup>, NequIP<sup>23</sup>, equivariant transformer<sup>28</sup> and SEGNNs<sup>29</sup>. By contrast, some equivariant MPNNs (such as NewtonNet<sup>26</sup>, EGNN<sup>24</sup> or PaINN<sup>25</sup>) express the features in Cartesian coordinates. Given that models in this latter class use Euclidean vectors, which correspond to L = 1 spherical vectors, they fit into the same framework through a change of basis. Spherical vectors transform according to $D _ { 1 } ( Q )$ which correspond to 3 × 3 rotation matrices. Some models, such as SchNet<sup>16</sup> and DimeNet<sup>19</sup>, employ only invariant messages (that is, L = 0 equivariance).

## Body-ordered messages

The body-order expansion of a general multivariate function is

$$
\begin{align*}F\Big(\{r_i\}_{i=1}^N\Big) ={}& f^{(0)} + \sum_{i=1}^N f^{(1)}(r_i) + \sum_{1 \leq i < j \leq N} f^{(2)}(r_i, r_j) \\& \cdots + \sum_{1 \leq i_1 < \cdots < i_N \leq N} f^{(N)}(r_{(i_1)}, r_{(i_2)}, \ldots, r_{(i_N)}).\end{align*}\tag{27}
$$

If the magnitude of higher-order terms is sufficiently small that they can be truncated, this expansion can be a powerful tool for approximating high-dimensional functions. The concept of body ordering also appears in quantum mechanics<sup>57,58</sup>, and there is ample empirical evidence that a body-ordered expansion of the potential energy converges rapidly for many systems<sup>8</sup>.

By explicitly controlling the body order, one can efficiently learn low-dimensional representations corresponding to low-body-order terms. This is suggested to lead to interatomic potentials with enhanced generalization abilit $\mathbf { y } ^ { 5 9 }$ . For a message $m ^ { ( t ) }$ , the body order can be defined as the largest integer 𝒯𝒯 such that:

$$
\frac { \partial ^ { \mathcal { T } } \pmb { m } ^ { ( t ) } } { \partial r _ { i _ { 1 } } \dots \partial r _ { i _ { \mathcal { T } } } } \neq 0 , \quad \forall \mathrm { d i s t i n c t } ( i _ { 1 } , \dots , i _ { \mathcal { T } } )\tag{28}
$$

holds, where the elements in the tuple $( i _ { 1 } , \dots , i _ { \mathcal { T } } )$ are all distinct, and for all $\tau > \mathcal { T }$ the left-hand side of equation (28) is identically zero<sup>8,60</sup>.

We call a model body-ordered if it can be written explicitly in the form of equation (27) with all terms up to 𝒯𝒯 present. This is in contrast to non-body-ordered models, in which either the expansion is infinite or only a subset of terms is present. To achieve body ordering in an MPNN model one needs linear update and readout functions. This is because nonlinear activation functions, such as the hyperbolic tangent function (tanh), the exponential function and vector normalizations, have infinite Taylor-series expansions, which make the body order infinite without all the terms in equation (27) being explicitly present.

## Data availability

The datasets used in the computational experiments are described in the Supplementary Information and are available via Zenodo at [https://doi.org/10.5281/zenodo.14013500](https://doi.org/10.5281/zenodo.14013500) (ref. 61).

## Code availability

Two different codes were used to conduct the experiments. All experiments labelled ‘nequip’ in Table 3 were conducted with NequIP ([github. com/mir-group/nequip](https://github.com/mir-group/nequip)) version 0.5.4, which is available via Zenodo<sup>62</sup>, in conjunction with version 0.4.4 of the e3nn library<sup>63</sup> and PyTorch version 1.10.0 (ref. 64). All experiments labelled ‘botnet’ in Table 3 were conducted with BOTNet<sup>65</sup>, which is available via GitHub at [github.com/ gncs/botnet](https://github.com/gncs/botnet) and was used in conjunction with version 0.3.2 of the e3nn libra $\mathbf { f y } ^ { 6 3 }$ and version 1.8.0 of PyTorch<sup>64</sup>. If the code is not explicitly specified (in the benchmark section of the Supplementary Information), we used the eponymous code for each model.

## References

1. Musil, F. et al. Physics-inspired structural representations for molecules and materials. Chem. Rev. 121, 9759–9815 (2021).

2. Behler, J. & Parrinello, M. Generalized neural-network representation of high-dimensional potential-energy surfaces. Phys. Rev. Lett. 98, 146401 (2007).

3. Bartók, A. P., Kondor, R. & Csányi, G. On representing chemical environments. Phys. Rev. B 87, 184115 (2013).

4. Behler, J. Four generations of high-dimensional neural network potentials. Chem. Rev. 121, 10037–10072 (2021).

5. Deringer, V. L. et al. Gaussian process regression for materials and molecules. Chem. Rev. 121, 10073–10141 (2021).

6. Cheng, B. et al. Mapping materials and molecules. Acc. Chem. Res. 53, 1981–1991 (2020).

7. Drautz, R. Atomic cluster expansion for accurate and transferable interatomic potentials. Phys. Rev. B 99, 014104 (2019).

8. Dusson, G. et al. Atomic cluster expansion: completeness, efficiency and stability. J. Comput. Phys. 454, 110946 (2022).

9. Bartók, A. P., Payne, M. C., Kondor, R. & Csányi, G. Gaussian approximation potentials: the accuracy of quantum mechanics, without the electrons. Phys. Rev. Lett. 104, 136403 (2010).

10. Shapeev, A. V. Moment tensor potentials: a class of systematically improvable interatomic potentials. Multisc. Model. Sim. 14, 1153–1173 (2016).

11. Drautz, R. Atomic cluster expansion of scalar, vectorial, and tensorial properties including magnetism and charge transfer. Phys. Rev. B 102, 024104 (2020).

12. Kovács, D. P. et al. Linear atomic cluster expansion force fields for organic molecules: beyond RMSE. J. Chem. Theor. Comput. 17, 7696–7711 (2021).

13. Keith, J. A. et al. Combining machine learning and computational chemistry for predictive insights into chemical systems. Chem. Rev. 121, 9816–9872 (2021).

14. Faber, F. A., Christensen, A. S., Huang, B. & von Lilienfeld, O. A. Alchemical and structural distribution based representation for universal quantum machine learning. J. Chem. Phys. 148, 241717 (2018).

15. Zhu, L. et al. A fingerprint based metric for measuring similarities of crystalline structures. J. Chem. Phys. 144, 034203 (2016).

16. Schütt, K. et al. SchNet: a continuous-filter convolutional neural network for modeling quantum interactions. In Advances in Neural Information Processing Systems Vol. 30 (eds Guyon, I. et al.) (Curran Associates, Inc., 2017); [https://proceedings.neurips.cc/paper/2017/file/303ed4c69846ab36c2904d3ba8573050-Paper.pdf](https://proceedings.neurips.cc/paper/2017/file/303ed4c69846ab36c2904d3ba8573050-Paper.pdf)

17. Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O. & Dahl, G. E. Neural message passing for quantum chemistry. In Proc. 34th International Conference on Machine Learning Vol. 70 (eds Precup, D. & Teh, Y. W.) 1263–1272 (PMLR, 2017); [https://proceedings.mlr.press/v70/gilmer17a.html](https://proceedings.mlr.press/v70/gilmer17a.html)

18. Unke, O. T. & Meuwly, M. PhysNet: a neural network for predicting energies, forces, dipole moments, and partial charges. J. Chem. Theor. Comput. 15, 3678–3693 (2019).

19. Gasteiger, J., Groß, J. & Günnemann, S. Directional message passing for molecular graphs. In Proc. International Conference on Leaning Representations (2020); [https://iclr.cc/virtual\_2020/poster\_B1eWbxStPH.html](https://iclr.cc/virtual_2020/poster_B1eWbxStPH.html)

20. Anderson, B., Hy, T. S. & Kondor, R. Cormorant: covariant molecular neural networks. In Proc. 33rd Conference on Neural Information Processing Systems (eds Larochelle, H. et al.) (Curran Associates, 2019); [https://proceedings.neurips.cc/paper/2019/file/03573b32b2746e6e8ca98b9123f2249b-Paper.pdf](https://proceedings.neurips.cc/paper/2019/file/03573b32b2746e6e8ca98b9123f2249b-Paper.pdf)

21. Thomas, N. et al. Tensor field networks: rotation- and translationequivariant neural networks for 3d point clouds. Preprint at [http://arxiv.org/abs/1802.08219](http://arxiv.org/abs/1802.08219) (2018).

22. Weiler, M., Geiger, M., Welling, M., Boomsma, W. & Cohen, T. 3D steerable CNNs: learning rotationally equivariant features in volumetric data. In Proc. 31st Conference on Neural Information Processing Systems (eds Bengio, S. et al.) (Curran Associates, 2018).

23. Batzner, S. et al. E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials. Nat. Commun. 13, 2453 (2022).

24. Satorras, V. G., Hoogeboom, E. & Welling, M. E(n) equivariant graph neural networks. In Proc. 38th International Conference on Machine Learning Vol. 139 (eds Meila, M. & Zhang, T.) 9323–9332 (PMLR, 2021).

25. Schütt, K. T., Unke, O. T. & Gastegger, M. Equivariant message passing for the prediction of tensorial properties and molecular spectra. In Proc. 38th International Conference on Machine Learning Vol. 139 (eds Meila, M. & Zhang, T.) 9377–9388 (PMLR, 2021).

26. Haghighatlari, M. et al. NewtonNet: a Newtonian message passing network for deep learning of interatomic potentials and forces. Digit. Discov. 1, 333–343 (2022).

27. Klicpera, J., Becker, F. & Günnemann, S. Gemnet: universal directional graph neural networks for molecules. In Advances in Neural Information Processing Systems 34 (NeurIPS 2021) (eds Ranzato, M. et al.) 6790–6802 (Curran Associates, 2021).

28. Thölke, P. & Fabritiis, G. D. Equivariant transformers for neural network based molecular potentials. In International Conference on Learning Representations (2022); [https://openreview.net/forum?id=zNHzqZ9wrRB](https://openreview.net/forum?id=zNHzqZ9wrRB)

29. Brandstetter, J., Hesselink, R., van der Pol, E., Bekkers, E. J. & Welling, M. Geometric and physical quantities improve E(3) equivariant message passing. In International Conference on Learning Representations (2021).

30. Musaelian, A. et al. Learning local equivariant representations for large-scale atomistic dynamics. Nat. Commun. 14, 579 (2023).

31. Kondor, R. N-body networks: a covariant hierarchical neural network architecture for learning atomic potentials. Preprint at [https://arxiv.org/abs/1803.01588](https://arxiv.org/abs/1803.01588) (2018).

32. Batatia, I. et al. The design space of E(3)-equivariant atom-centered interatomic potentials. Preprint at [https://arXiv.org/abs/2205.06643](https://arXiv.org/abs/2205.06643)(2022).

33. Nigam, J., Pozdnyakov, S., Fraux, G. & Ceriotti, M. Unified theory of atom-centered representations and message-passing machine-learning schemes. J. Chem. Phys. 156, 204115 (2022).

34. Bochkarev, A., Lysogorskiy, Y., Ortner, C., Csányi, G. & Drautz, R. Multilayer atomic cluster expansion for semilocal interactions. Phys. Rev. Res. 4, L042019 (2022).

35. Batatia, I., Kovacs, D. P., Simm, G. N. C., Ortner, C. & Csanyi, G. MACE: Higher order equivariant message passing neural networks for fast and accurate force fields. In Advances in Neural Information Processing Systems (NeurIPS2022) (eds Koyejo,S. et al.) Curran Associates, 2022); [https://proceedings.neurips.cc/paper\_files/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html)

36. Batatia, I. et al. Code for the paper titled "The Design Space of E(3)-Equivariant Atom-Centered Interatomic Potentials". Github [https://github.com/gncs/botnet/tree/v1.0.1](https://github.com/gncs/botnet/tree/v1.0.1) (2024).

37. Darby, J. P. et al. Tensor-reduced atomic density representations. Phys. Rev. Lett. 131, 028001 (2023).

38. Allen-Zhu, Z., Li, Y. & Liang, Y. Learning and generalization in overparameterized neural networks, going beyond two layers. In Neural Information Processing Systems (2018).

39. Lopanitsyna, N., Fraux, G., Springer, M. A., De, S. & Ceriotti, M. Modeling high-entropy transition metal alloys with alchemical compression. Phys. Rev. Mater. 7, 045802 (2023).

40. Thompson, A., Swiler, L., Trott, C., Foiles, S. & Tucker, G. Spectral neighbor analysis method for automated generation of quantumaccurate interatomic potentials. J. Comput. Phys. 285, 316–330 (2015).

41. Caro, M. A. Optimizing many-body atomic descriptors for enhanced computational performance of machine learning based interatomic potentials. Phys. Rev. B 100, 024112 (2019).

42. Musil, F. et al. Efficient implementation of atom-density representations. J. Chem. Phys. 154, 114109 (2021).

43. Himanen, L. et al. DScribe: library of descriptors for machine learning in materials science. Comp. Phys. Commun. 247, 106949 (2020).

44. Goscinski, A., Musil, F., Pozdnyakov, S., Nigam, J. & Ceriotti, M. Optimal radial basis for density-based atomic representations. J. Chem. Phys. 155, 104106 (2021).

45. Bigi, F., Huguenin-Dumittan, K. K., Ceriotti, M. & Manolopoulos, D. E. A smooth basis for atomistic machine learning. J. Chem. Phys. 157, 243101 (2022).

46. Witt, W. C. et al. ACEpotentials.jl: a Julia implementation of the atomic cluster expansion. J. Chem. Phys. 159, 164101 (2023); [https://pubs.aip.org/aip/jcp/article/159/16/164101/2918010/ACEpotentials-jl-A-Julia-implementation-of-the](https://pubs.aip.org/aip/jcp/article/159/16/164101/2918010/ACEpotentials-jl-A-Julia-implementation-of-the)

47. Goscinski, A., Musil, F., Pozdnyakov, S., Nigam, J. & Ceriotti, M. Optimal radial basis for density-based atomic representations. J. Chem. Phys. 155, 104106 (2021).

48. Bochkarev, A. et al. Efficient parametrization of the atomic cluster expansion. Phys. Rev. Mater. 6, 013804 (2022).

49. Elfwing, S., Uchibe, E. & Doya, K. Sigmoid-weighted linear units for neural network function approximation in reinforcement learning. Neural Networks 107, 3–11 (2018); [https://doi.org/10.1016/j.neunet.2017.12.012](https://doi.org/10.1016/j.neunet.2017.12.012)

50. Lysogorskiy, Y. et al. Performant implementation of the atomic cluster expansion (PACE) and application to copper and silicon. npj Comput. Mater. 7, 97 (2021).

51. Kaliuzhnyi, I. & Ortner, C. Optimal evaluation of symmetry-adapted n-correlations via recursive contraction of sparse symmetric tensors. J. Numerical Mathematics (2024); [https://doi.org/10.1515/jnma-2024-0025](https://doi.org/10.1515/jnma-2024-0025)

52. Zhang, L. et al. Equivariant analytical mapping of first principles Hamiltonians to accurate and transferable materials models. npj Comput. Mater. 8, 158 (2022); [https://www.nature.com/articles/s41524-022-00843-2](https://www.nature.com/articles/s41524-022-00843-2)

53. Nigam, J., Pozdnyakov, S. & Ceriotti, M. Recursive evaluation and iterative contraction of N-body equivariant features. J. Chem. Phys. 153, 121101 (2020).

54. Battaglia, P. W. et al. Relational inductive biases, deep learning, and graph networks. Preprint at [https://arxiv.org/abs/1806.01261](https://arxiv.org/abs/1806.01261)(2018).

55. Bronstein, M. M., Bruna, J., Cohen, T. & Velićković, P. Geometric deep learning: grids, groups, graphs, geodesics, and gauges. Preprint at [https://arxiv.org/abs/2104.13478](https://arxiv.org/abs/2104.13478) (2021).

56. Weyl, H. The Classical Groups: Their Invariants and Representations (Princeton Univ. Press, 1939).

57. Thomas, J., Chen, H. & Ortner, C. Body-ordered approximations of atomic properties. Arch. Rational Mech. Anal. 246, 1–60 (2022); [https://doi.org/10.1007/s00205-022-01809-w](https://doi.org/10.1007/s00205-022-01809-w)

58. Drautz, R. & Pettifor, D. G. Valence-dependent analytic bond-order potential for transition metals. Phys. Rev. B 74, 174117 (2006).

59. van der Oord, C., Dusson, G., Csányi, G. & Ortner, C. Regularised atomic body-ordered permutation-invariant polynomials for the construction of interatomic potentials. Mach. Learn. Sci. Technol. 1, 015004 (2020).

60. Drautz, R., Fähnle, M. & Sanchez, J. M. General relations between many-body potentials and cluster expansions in multicomponent systems. J. Phys. Condens. Matter 16, 3843 (2004).

61. Kovács, D. P. et al. BOTNet datasets: v0.1.0. Zenodo [https://doi.org/10.5281/zenodo.14013500](https://doi.org/10.5281/zenodo.14013500) (2024).

62. Musaelian, M. et al. NEquIP: v0.5.4. Zenodo [https://doi.org/10.5281/zenodo.14013469](https://doi.org/10.5281/zenodo.14013469) (2024).

63. Geiger, M. et al. E3NN v0.5.4. Zenodo [https://doi.org/10.5281/zenodo.5292912](https://doi.org/10.5281/zenodo.5292912) (2020).

64. Paszke, A. et al. Pytorch: an imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems Vol. 32 (eds Wallach, H. et al.) 8026–8037 (Curran Associates, Inc., 2019).

65. Sim, G. & Batatia, I. Body-ordered Tensor Network (BOTNet). Zenodo [https://doi.org/10.5281/zenodo.14052468](https://doi.org/10.5281/zenodo.14052468) (2024).

## Acknowledgements

This work was performed using resources provided by the Cambridge Service for Data Driven Discovery (CSD3), which is operated by the University of Cambridge Research Computing Service ([www.csd3.cam.ac.uk](http://www.csd3.cam.ac.uk)) provided by Dell EMC and Intel using Tier-2 funding from the Engineering and Physical Sciences Research Council (capital grant number EP/T022159/1) and DiRAC funding from the Science and Technology Facilities Council ([www.dirac.ac.uk](http://www.dirac.ac.uk)). D.P.K. acknowledges support from AstraZeneca and the Engineering and Physical Sciences Research Council. C.O. is supported by Leverhulme Research Project grant number RPG-2017-191 and by the Natural Sciences and Engineering Research Council of Canada (NSERC) under funding reference number IDGR019381. Work at Harvard University was supported by Bosch Research, the US Department of Energy, Office of Basic Energy Sciences, under award number DE-SC0022199, the Integrated Mesoscale Architectures for Sustainable Catalysis (IMASC), an Energy Frontier Research Center, under award number DE-SC0012573 and by the NSF through Harvard University Materials Research Science and Engineering Center grant number DMR-2011754. A.M. is supported by US Department of Energy, Office of Science, Office of Advanced Scientific Computing Research, Computational Science Graduate Fellowship under award number DE-SC0021110. We acknowledge computing resources provided by the Harvard University FAS Division of Science Research Computing Group.

## Author contributions

I.B., S.B., G.C. and B.K. conceived the research and planned the collaboration. I.B. and G.N.C.S. implemented the BOTNet software. Numerical experiments were performed by I.B. (BOTNet code), S.B. and A.M. (NequIP code) and D.P.K. (linear ACE). I.B. and D.P.K. produced the datasets. S.B., A.M. and B.K. proposed the theoretical connections between ACE and NequIP. G.C., R.D. and C.O. suggested the principles of Multi-ACE and I.B., D.P.K. and C.O. developed the equations. I.B., D.P.K., C.O. and G.C.N.S. drafted the manuscript text and figures. All authors edited the manuscript.

## Competing interests

G.C. and C.O. have equity stakes in Symmetric Group LLP, which licenses force fields commercially. G.C. has an equity stake in Ångström AI, Inc. R.D. has an equity interest in ACEworks GmbH. All other authors declare no competing interests.

## Additional information

**Extended data** is available for this paper at [https://doi.org/10.1038/s42256-024-00956-x](https://doi.org/10.1038/s42256-024-00956-x).

**Supplementary information** The online version contains supplementary material available at [https://doi.org/10.1038/s42256-024-00956-x](https://doi.org/10.1038/s42256-024-00956-x).

**Correspondence and requests for materials** should be addressed to Ilyes Batatia or Gábor Csányi.

**Peer review information** Nature Machine Intelligence thanks Mihail Bogojeski, Guillaume Fraux and Ryan-Rhys Griffiths for their contribution to the peer review of this work.

**Reprints and permissions information** is available at [www.nature.com/reprints](http://www.nature.com/reprints).

**Publisher’s note** Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

**Open Access** This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence,

and indicate if changes were made. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit [http://creativecommons.org/licenses/by/4.0/](http://creativecommons.org/licenses/by/4.0/).

© The Author(s) 2025

Extended Data Table 1 | Different machine learning potentials in the framework of MPNNs

|  | SchNet | NequIP | Linear ACE |
| --- | --- | --- | --- |
| Message function M<sub>t</sub> | R(k<sup>t</sup>) (\|\|r <sub>j</sub> - r<sub>i</sub>\|\|)h(j<sup>t</sup>,)k | R(ktl)1l2L(r ji)Yml1 1(r̂ji)h(jt,)kl2m2 | Rn(r ji)Yml (r̂ji)δziθiδz jθj |
| Symmetric pooling ⨁j∈𝒩𝒩(i) | ∑j∈𝒩𝒩(i) | ∑l1m1l2m2 𝒞𝒞lL1Mm1l2m2∑j∈𝒩𝒩(i) | ∑ηwη ∑v 𝒞𝒞η0,0v ∏νξ=1 ∑j∈𝒩𝒩(i) |
| Update function U<sub>t</sub> | h(i<sup>t</sup>) + tanh(W(<sup>t</sup>)m(i<sup>t</sup>) +b(<sup>t</sup>)) | h(i<sup>t</sup>) + tanh(∥ W(<sup>t</sup>)m(i<sup>t</sup>)∥<sup>2</sup>)W(<sup>t</sup>)m(i<sup>t</sup>) | - |

We identify SchNet, NequIP, and ACE as examples of MPNNs and exhibit their explicit components in the design space: the message, symmetric pooling, and update functions. Note that in NequIP, the choice of nonlinearity is not fixed, and we have chosen a normed activation with tanh to be shown here. In each case, learnable parameters (weights) are shown as W and biases as b.