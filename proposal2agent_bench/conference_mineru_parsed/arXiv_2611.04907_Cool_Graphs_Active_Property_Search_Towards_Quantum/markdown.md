# Cool Graphs: Active Property Search Towards Quantum Nano-Refrigerators

**Sofia Blyufer** Schulich Faculty of Chemistry Technion – Israel Institute of Technology Haifa, Israel sofiablyufer@campus.technion.ac.il

**Amir Kleiner**<sup>∗</sup> Department of Molecular Chemistry and Materials Science Weizmann Institute of Science Rehovot, Israel amir.kleiner@weizmann.ac.il

**Uri Peskin**<sup>∗</sup> Schulich Faculty of Chemistry and Helen Diller Quantum Center Technion – Israel Institute of Technology Haifa, Israel uri@technion.ac.il

## Abstract

Nanodevices that absorb energy from their thermal environment can act as quantum refrigerators. Finding suitable configurations, however, is a needle-in-a-haystack problem: the many-body state space scales exponentially with the size of the device, where each candidate configuration requires an expensive quantum-chemical computation. We introduce a search framework that couples a Graph Variational Autoencoder (GVAE) with an uncertainty-driven Active Learning (AL) loop to efficiently identify energy-absorbing configurations in electronic junctions with a 2D "working material" to be optimized. The GVAE maps physical parameters - site energies, coupling matrices, temperature - into a smooth latent space that distinguishes cooling from dissipative parameter regimes, achieving a classification discriminability of 0.920 ± 0.004 on held-out configurations and 0.895 ± 0.010 on unseen extrapolation topologies. An AL pipeline based on Monte Carlo dropout then targets the decision boundary, iteratively selecting the candidates where the model is least certain for simulation. Over 32 AL cycles, the uncertainty-driven strategy discovers energy absorbing systems at rates consistently exceeding the random baseline across all tested topologies (where only 1.9-8.4% of configurations exhibit the desired property), providing a data-efficient pathway for navigating a combinatorically large design space. The learned latent space organizes configurations along physically interpretable axes, that correlate with underlying microscopic model parameters. This hints at the existence of "cooling coordinates" - low-dimensional, physically interpretable quantities separating cooling from non-cooling regimes. Our framework, thus, paves a new way towards effective cooling of nanoscale electronic information processing devices, to reduce the environmental footprint of high performance computing.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Corresponding authors.</span></small>

## 1 Introduction

As electronic devices shrink to the nanoscale, classical heat-dissipation strategies reach fundamental limits [1–3]. In this regime, energy transport is governed by the dynamics of open quantum systems, whose discrete electronic states couple to fermionic reservoirs (electrodes) and bosonic (e.g. phonon) heat baths [4, 5]. Theoretical studies have shown that certain nanoscale junctions show unique transport features that differ significantly from those of macroscopic devices. Of particular interest are energy pumps that can extract heat from their environment opposing an external temperature gradient [4, 5], suggesting the plausibility of nanoscale refrigeration based on quantum transport principles [6, 7]. Quantum absorption refrigeration has been demonstrated experimentally in a trapped-ion system [8]. Most propositions for quantum refrigerators rely on a few level systems, whose embedding in realistic devices remains a remarkable challenge.

Here we focus on nanoscale conductors undergoing charge and energy transport. Our aim is to explore and identify system configurations capable of absorbing energy from their (bosonic) environment in nonequilibrium conditions, as potential candidates for cooling devices. Discovering such configuration in complex quantum conductors is, however, a formidable search problem. Calculating the steady state energy currents into (or out of) a quantum system of N single particle states (orbitals) involves the solution of a master equation in the electronic Fock space, whose dimension is $\dot { 2 } ^ { N }$ . Consequently, the computational effort scales exponentially with the system size [9]; measured timings for our oracle are given in Appendix K.1. Worse, system configurations involving energy absorption turn out to be rare. Considering 2D systems of different sizes and shapes, we found that under uniform random sampling of the physical parameter space, only 1.2-9.2% of configurations exhibit positive bosonic energy flux, with the higher rates corresponding to the simpler and smaller systems, falling to 1.2% for the larger 2D grids. Exhaustive or random search is therefore inefficient [6, 7, 4, 5], where physics-based guiding principles are limited to the smallest model systems.

Active learning has emerged as a key strategy for reducing the cost of computational screening in materials discovery [10–12]. Graph neural networks provide natural representations for molecular and crystalline systems [13, 14], and variational graph autoencoders [15, 16] offer smooth latent spaces suitable for optimization and uncertainty quantification. Equivariant architectures such as SchNet, DimeNet, PaiNN, and NequIP [17–20] have become standard for predicting quantum-chemical properties from atomic geometries. Our graphs instead encode the parameters of a model Hamiltonian (on-site energies and couplings) rather than atomic coordinates, so their symmetry constraints do not directly apply. Gómez-Bombarelli et al. [21] demonstrated that property-conditioned latent spaces enable targeted molecular search, and at larger scale Merchant et al. [22] used deep learning to accelerate inorganic crystal discovery. Closer to our application, Erdman and Noé [23] used modelfree reinforcement learning to optimize the driving cycles of quantum heat engines and refrigerators: we address a complementary problem, searching over static device configurations for those having refrigeration potential, namely that can absorb energy from their boson surroundings during operation. Generative flow networks [24, 25] offer another route to rare-candidate discovery by sampling diverse high-reward objects, and are a natural complement to the generative use of our decoder.

In this work, we frame the discovery task of energy-absorbing nano-systems as a guided search problem in the space of the candidate system Hamiltonians and propose a framework that combines three ingredients: **(i)** A physics-based oracle that solves the steady-state master equation for any candidate junction. **(ii)** A Graph Variational Autoencoder (GVAE) that learns a compressed latent space separating energy absorbing from energy dissipating regimes, where the variational formulation is chosen deliberately so that the latent space is semantic and continuous with the underlying physical parameters, making it potentially interpretable and therefore a source of physical insight. **(iii)** An Active Learning (AL) loop that uses Monte Carlo (MC) dropout uncertainty to select the most informative candidates for simulation, concentrating expensive oracle calls where they matter most. To the best of our knowledge, this is the first work to combine graph-based latent representations with active learning for the discovery of refrigeration regimes in quantum conductors.

## 2 The Physical System and Motivation to the Search Problem

We consider a 2D system of $n = n _ { \mathrm { r o w } } \times n _ { \mathrm { c o l } }$ electronic sites arranged in a grid, connected to two fermionic electrodes (left/right) and n local bosonic heat baths. The single-particle Hamiltonian reads $[ \hat { h } _ { \mathrm { s y s } } ] _ { i j }   =   \alpha _ { i } \delta _ { i j } + \beta _ { 0 }   e ^ { - \lambda _ { M } ( r _ { i j } - 1 ) } ( 1 - \delta _ { i j } )$ , where $\alpha _ { i }$ is the on-site energy, $\beta _ { 0 }$ the inter-site coupling parameter, $\lambda _ { M }$ a spatial decay constant, and $r _ { i j }$ the Euclidean distance between sites. Each site (i) couples to the left/right electrode $( J )$ with effective strength $\eta ^ { i , J } = \eta _ { 0 } ^ { J } e ^ { - 2 \lambda _ { E } ( r _ { i , J } - 1 ) }$ , and to the bosonic baths via a normalized coupling matrix W (see Appendix $\mathrm { A ) }$ . To simplify this proof of concept electron-electron interactions are neglected, and only rectangular grids were considered; the graph formulation itself supports electron-electron interactions and non-rectangular geometries. The system and all couplings are illustrated in figure 1(a).

To account for the reduced quantum dynamics and energy fluxes we invoke the Born-Markov and secular approximations [26, 27], applicable in the limit of non-degenerate system Hamiltonian and weak coupling between the system and the external reservoirs. This is an intentional choice as it preserves the transport features controlled by the device’s internal structure, whereas strong coupling hybridizes system and reservoir states and washes those features out. Fixed and equal reservoir temperatures are assumed following the same reasoning, since internal reservoir relaxation is faster than charge and energy exchange with the system, where the reservoirs remain nearly at the ambient equilibrium temperature even during transport.

Working in the many-body Fock space of dimension $2 ^ { N }$ , we construct rate matrices for fermionic $( K _ { L / R } ^ { \mathrm { f e r } } )$ and bosonic $( K ^ { \dot { \mathrm { b o s } } } )$ induced transitions between the many-body eigenstates of the system Hamiltonian (see Appendix B). Each rate depends on the Fermi-Dirac or Bose-Einstein distributions, respectively [26, 27]. The vector of steady-state populations of many-body eigenstates $P ^ { s s }$ satisfies $\bar { K _ { \mathrm { t o t } } }   P ^ { s s } \stackrel { \cdot } { = } 0$ with $K _ { \mathsf { t o t } } = K _ { L } ^ { \mathrm { f e r } } + K _ { R } ^ { \mathrm { f e r } } + \dot { K } ^ { \mathsf { b o s } }$ , and the bosonic energy flux is $F _ { E } = \mathbf { E } ^ { \top } K ^ { \mathsf { b o s } } P ^ { s s }$ where E is the vector of many-body state energies (see Appendix C). A positive $F _ { E }$ indicates energy absorption from the bosonic environment, which is a necessary condition for a nano-refrigerator operation.

Analysis of a minimal two-site model (see Appendix D) reveals that positive fluxes can be obtained when the steady state population ratio between a high-energy orbital and a low energy one is kept at a sub-Boltzmann level (considering the reservoirs’ temperature), resulting in a constant energy current from the boson reservoirs. Such sub-Boltzmann orbital populations can be obtained under a potential bias, where the low/high energy orbital is coupled to the electrode with the high/low chemical potential, which implies that the system orbitals must be localized in different spatial regions. Yet, the efficiency of the energy absorption also depends on the local overlap between the two orbitals, resulting in a narrow parameter regime, in which the two conflicting demands are simultaneously met. For larger, realistic systems, formulation of the necessary conditions for energy absorption in the vast parameter space becomes intractable, motivating a data-driven approach.

## 3 Methods

Each data point is generated by sampling physical parameters from the ranges in Table 1, constructing and solving the many-body master equation (see Appendices $\mathrm { ~ \bf ~ A ~ } \cdot \mathrm { ~ \bf ~ C ~ }$ for the full derivation and computational procedure), and recording the resulting $F _ { E }$ . To avoid ambiguities arising from nearzero flux values, we define the binary label as positive only for systems with substantial energy absorption, setting the threshold at $\dot { F _ { E } } > 1 0 ^ { 5 } \; \mathrm { e \dot { V } / s } ;$ this value lies well below typical positive-flux magnitudes $( 1 0 ^ { 7 } \mathrm { { - } \tilde { 1 } 0 ^ { 1 0 } \; e V / s ) }$ while clearly excluding the dissipative regime (see Appendix F for the full flux distribution). The threshold also mitigates the dependence on the oracle’s precision: the sensitivity near $F _ { E } \approx 0$ comes from the steady-state null vector, and since that vector is positive and normalized, problematic relative errors arise mainly when its entries become nearly uniform, which does not typically occur in the finite-bias, finite-temperature regime considered here.

The physical system is mapped to an undirected graph $\mathcal { G } = ( \mathcal { V } , \mathcal { E } )$ following [28]: molecular sites and bosonic baths become nodes with features $\mathbf { x } _ { i } = [ \alpha _ { i } ,   T ,   \overleftrightarrow { \eta ^ { ( i , L ) } } ,   \eta ^ { ( i , R ) } ] ^ { \top }$ (bath nodes set non-T features to zero), and edges carry weights from $\hat { h } _ { \mathrm { s y s } }$ (site-site) or $W$ (site-bath), as illustrated in Figure 1b. To handle the wide dynamic range of $F _ { E }$ , all features are normalized via a signed-log1p transform followed by z-scoring.

The role of the GVAE (Figure 2a) is to learn a smooth, low-dimensional landscape over which the search can operate; rather than searching directly in the high-dimensional physical parameter space, the AL pipeline queries an organized latent space where nearby points share similar transport properties. Beyond the classification task, the variational formulation is chosen to yield a structured latent space amenable to subsequent physical interpretation and uncertainty quantification, both of which are essential for the active learning loop. This approach follows a growing body of work demonstrating that property-conditioned VAE latent spaces enable targeted search in molecular [21, 29] and materials [30] design. A multi-head Graph Attention Network (GAT) [31] encoder maps node features and edge attributes to contextualized embeddings, which are projected to variational parameters $\mu _ { i }$ and log $\sigma _ { i }$ defining $q _ { \phi } ( \mathbf { z } _ { i } \mid \mathcal { G } )$ . Auxiliary $\mathbf { M } \mathbf { L } \mathbf { \bar { P } }$ decoders reconstruct node features and edge weights from the latent embeddings, serving as regularizers that encourage the latent space to retain physical information. Attention-based pooling [32, 33] assigns learnable importance weights to node embeddings to produce a fixed-size graph representation $\mathbf { z } _ { \mathcal { G } }$ , from which an MLP classification head maps to the positive-flux probability, providing the decision boundary that the AL pipeline targets. The total loss balances reconstruction, Kullback-Leibler (KL) regularization [34, 35], and prediction (classification): $\mathcal { L }   =   \beta _ { \mathrm { r e c o n } }   \mathcal { L } _ { \mathrm { r e c o n } }   +   \beta _ { \mathrm { K L } }   \mathcal { L } _ { \mathrm { K L } }   +   \beta _ { \mathrm { p r e d } }   \mathcal { L } _ { \mathrm { p r e d } }$ Training proceeds in two stages: pure autoencoder pretraining $( \beta _ { \mathrm { K L } } { = } \beta _ { \mathrm { p r e d } } { = } 0 )$ , followed by full multi-objective training. Hyperparameters were selected via Bayesian optimization (Optuna [36]) maximizing validation area under the precision-recall curve (PR-AUC) on the validation dataset (see Appendix G for the full search space), yielding latent dimension 32, hidden dimension 128, $\beta _{\mathrm{recon}}=2.67,\beta _{\mathrm{KL}}=5.9\times 10^{-3}$ $\beta _ { \mathrm { p r e d } } { = } 6 5 . 8$

a)

Table 1: Sampling ranges for data generation. $T ,   \beta _ { 0 } ,   \lambda _ { M } ,   \lambda _ { E } ,   \eta _ { 0 } ^ { L / R }$ and $\mu _ { L / R }$ are as defined in Section 2. The on-site energies are generated by sampling a base value $\alpha _ { \mathrm { b a s e } }$ and a spacing $\Delta \alpha$ setting $\alpha _ { i } = \alpha _ { \mathsf { b a s e } } + \pi ( i ) \Delta \alpha ,$ where π randomly permutes the sites so that the energy ordering is uncorrelated with position.

| Parameter | Range |
| --- | --- |
| Grid sizes (train) | 1×2, 1×3, 1×4, 2×2, 2×3, 2×4, 3×2, 3×3 |
| Grid sizes (extrap.) | 1×5, 3×4, 4×2 |
| T | [150, 500] K |
| β<sub>0</sub> | [-0.15, -0.01] eV |
| λ<sub>M</sub>, λ<sub>E</sub> | [5, 1000] |
| η0L/R | 10<sup>x</sup>, x∈[log<sub>10</sub> 0.01, log<sub>10</sub> 0.2] eV |
| W<sub>scale</sub> | 10<sup>x</sup>, x∈[log<sub>10</sub> 0.001, log<sub>10</sub> 0.2] eV (Appendix E) |
| W˜ pattern | 10 bath-connectivity patterns (Appendix E) |
| αbase | [-0.1, 1.2] eV |
| ∆α | [-2\|β<sub>0</sub>\|, 2\|β<sub>0</sub>\|] eV |
| µ<sub>L</sub>, µ<sub>R</sub> | 4, 0 eV (fixed, not sampled) |

![](images/page_3_image_4.jpg)

Figure 1: System-to-graph mapping. (a) The physical junction with two fermionic electrodes (with chemical potentials $\mu _ { L }$ and $\mu _ { R } )$ , electronic sites $( \alpha _ { 0 } ,   \alpha _ { 1 } )$ , inter-site coupling $( \beta _ { 0 } )$ , bosonic bath couplings $( W _ { i j } )$ , and electrode couplings $( \eta ^ { ( i , J ) } )$ at temperature T. (b) The corresponding attributed graph: site nodes carry features $[ \alpha _ { i } , T , \eta ^ { ( i , L ) } , \eta ^ { ( i , R ) } ]$ , bath nodes carry $[ 0 , 0 , 0 , T ]$ , and edges carry coupling strengths from $\hat { h } _ { \mathrm { s y s } }$ and W.

To efficiently expand the training set toward rare positive-flux configurations, we employ an uncertainty-driven AL loop (Figure 2b). In each cycle, a large pool of unlabeled candidate systems is sampled from the parameter distributions, and $T { = } 2 0$ stochastic forward passes are performed through the GVAE with MC dropout [37] to estimate the predictive variance $\begin{array} { r } { \dot { \sigma ^ { 2 } } = \frac { 1 } { T } \sum _ { t } ^ { 1 } ( \hat { y } _ { t } - \bar { y } ) ^ { 2 } } \end{array}$ for each candidate. The k candidates with highest $\sigma ^ { 2 }$ are selected, their $F _ { E }$ values are computed via the master-equation solver, and the newly labeled points are added to the training set before retraining the GVAE. A single active-learning run proceeds for 32 cycles; in each cycle 10,000 candidates are freshly sampled, the 500 with the highest acquisition score are simulated, and the model is retrained on the enlarged pool, at a median cost of 57 minutes per cycle (hardware, software stack and model size in Appendix K). We call one such complete run of 32 cycles and 16,000 oracle calls a trajectory, and repeat each acquisition strategy for three independent trajectories that differ only in the random seed. MC dropout is inexpensive but can at times yield poorly calibrated uncertainty estimates [38]; to mitigate this, we also run the loop with a five-member deep ensemble [39] as the source of acquisition uncertainty, under the same protocol and budget. Acquisition is purely uncertainty-driven; periodically replacing an acquisition with random selection, as an exploration safeguard, is examined as an ablation in Appendix H. Predictive results are reported as mean ± sample standard deviation over five training seeds, scored on a fixed stratified split so that every model and search strategy is evaluated on the same held-out sets. Active-learning results are reported as mean ± sample standard deviation over the three trajectories of each strategy. As a non-graph baseline we also run Gaussian-process Bayesian optimization at the same acquisition budget. A Gaussian process requires a fixed-dimensional input, so one independent GP is fitted per topology over the continuous parameters of Table 1 with a Matérn-5/2 plus white-noise kernel, and the 16,000 calls are divided evenly across the eight training topologies. At each step the GP scores a fresh pool of 1,200 candidates drawn from the same sampler the AL loop uses and the highest-scoring one is simulated, so both methods draw candidates from the same distribution, though the surrogates ranking them differ in what they have seen: the graph model starts from the 28,000-graph pool, while each GP begins from 12 randomly drawn points in its own topology, paid out of the same 16,000-call budget, and is refitted on at most 300 points at a time. The objective is a signed-log transform of $F _ { E }$ ; the kernel hyper-parameters are re-optimized every 25 steps and the posterior updated at every step. We report both expected improvement (EI) and upper confidence bound (UCB), each over three trajectories of 16,000 calls with different random seeds, as for the active-learning strategies. The held-out rows of Table 3 are produced identically for every strategy: a GVAE is retrained from scratch on the initial 28,000-graph pool plus that strategy’s 16,000 acquisitions, under the protocol above, and scored on the same frozen held-out sets, so those rows differ only in which points were acquired.

![](images/page_4_image_0.jpg)

(a) GVAE architecture with losses $\mathcal { L } _ { \mathrm { r e c o n } } , \mathcal { L } _ { \mathrm { K L } }$ , and $\mathcal { L } _ { \mathrm { p r e d } }$

![](images/page_4_image_2.jpg)

(b) Active learning loop.

Figure 2: Model and search pipeline. (a) The GVAE encodes graphs into a variational latent space; auxiliary decoders $( \mathcal { L } _ { \mathrm { r e c o n } } )$ regularize the representation while a classification head $( \mathcal { L } _ { \mathrm { p r e d } } )$ learns the positive-flux decision boundary, balanced by KL regularization $( \mathcal { L } _ { \mathrm { K L } } )$ . (b) The AL loop uses MC-dropout uncertainty to select maximally informative candidates for expensive master-equation simulation, iteratively enriching the training set.

## 4 Results and Discussion

The system was investigated in 11 distinct topologies, ranging from 1D chains of up to 5 sites to 2D grids of up to 3×4 sites. Under uniform random sampling, positive-flux configurations are exceedingly rare, with positive hit rates ranging from 9.2% down to 1.2% with the hit rates of 2D grids consistently lower than the 1D chains (Table 2), a trend that is expected to continue for larger systems. The training set is drawn from this natural distribution: 40,000 graphs across the 8 training topologies $( 1 { \times } 2 , 1 { \times } \bar { 3 } , 1 { \times } 4 , 2 { \times } 2 , 2 { \times } 3 , 2 { \times } 4 , 3 { \times } 2 , 3 { \times } 3 )$ with an overall positive rate of 4.25%. The remaining 3 topologies were held out entirely and form the extrapolation test set (15,000 graphs); a stratified split of the 8 training topologies supplies the validation set and the interpolation test set (6,000 graphs each).

Table 2: Positive-flux hit rates under random sampling, illustrating the scarcity of the target regime.

<table><tr><td>Topology</td><td>Samples</td><td>Hit rate</td><td>Topology</td><td>Samples</td><td>Hit rate</td></tr><tr><td>1×4</td><td>5000</td><td>8.38%</td><td> $2   \times   3$ </td><td>5000</td><td>3.52%</td></tr><tr><td>1×3</td><td>5000</td><td>6.58%</td><td>3×3</td><td>5000</td><td>1.86%</td></tr><tr><td> $1   \times   2$ </td><td>5000</td><td>4.08%</td><td> $3   \times   2$ </td><td>5000</td><td>2.08%</td></tr><tr><td> $2   \times   4$ </td><td>5000</td><td>3.80%</td><td> $2   \times   2$ </td><td>5000</td><td>3.66%</td></tr><tr><td colspan="6">Extrapolation topologies, absent from training</td></tr><tr><td>1×5</td><td>6000</td><td>9.15%</td><td> $4   \times   2$ </td><td>6000</td><td>1.18%</td></tr><tr><td>3×4</td><td>3000</td><td>1.93%</td><td></td><td></td><td></td></tr></table>

The GVAE achieves a receiver operating characteristic area under the curve (ROC-AUC) of 0.920 ± 0.004 on the interpolation test set and $0 . 8 9 5 \pm 0 . 0 1 0$ on the extrapolation test set $( 1 { \times } 5 , 3 { \times } 4 , 4 { \times } 2 ;$ 15,000 graphs, 678 positives, 4.52%) entirely absent from training, one of which $( 3   \times   4 )$ reaches $N { = } 1 2$ against a maximum of $N { = } 9$ in training. The Latent space representation of the systems was visualized by means of principal component analysis $( \mathrm { P C A } )$ , where the first three principal components, capturing 72.2% of the total variance, were chosen for visualization purposes. Figure 3a shows the positive (negative) flux labels of the systems by color-coding them blue (red).

Positive-flux systems occupy a restricted parameter regime of, among others, small $| \beta _ { 0 } |$ and narrow α ranges, consistent with the two-level localization intuition. Training is confined to systems of at most $N { = } 9$ orbitals, where the oracle remains affordable (Appendix K.1); the extrapolation set reaches N=12.

Although the model did not train to predict the system’s physical parameters, most of them are, nevertheless, linearly decodable from the latent space, and are ordered mostly monotonically along a leading principal component. For example consider the temperature, with linear relation of $R ^ { 2 ^ { \widetilde { } } } =$ $0 . 9 9 5   \pm   0 . 0 0 2$ and primary component rank correlation of $0 . 9 \bar { 8 4 }   \pm   0 . 0 1 4$ over five seeds.Appendix H). The latent space interpertability of the inter-site couplings and mean on-site energy as well as temperature are illustrated in figure 3.

Considering that trained networks have been shown to be readable for the physics they have learned [40], our present results suggest that the cooling regime could be characterized by interpretable, dimensionless quantities extracted from the latent space.

Our central results are summarized in Table 3. Over 32 cycles and 16,000 oracle calls, uncertaintydriven acquisition discovers $4 4 7 7 \pm 1 0 5$ positive-flux configurations against $6 7 0 \pm 1 4$ for random acquisition at the same budget (mean ± s.d. over three trajectories), so each expensive masterequation evaluation is 6.68× more likely to return a refrigerating configuration. Enrichment holds on every topology and is largest where positives are rarest: 8.35× on 3×3 (1.86% base rate) against 4.20× on the 1×4 chain (8.38%). For comparison, a model was also trained adding 16,000 points acquired at random, giving a second pool of 44,000 graphs at the sampler’s 4.2% positive rate. The discovered points also improve the decision boundary: at the same final pool size, test ROC-AUC reaches $0 . 9 4 6 \pm 0 . 0 1 1$ against $0 . 9 3 2 \pm 0 . 0 0 2$ for random acquisition and extrapolation ROC-AUC $0 . 9 3 4 \pm 0 . 0 0 6$ against $0 . 9 1 1 \pm 0 . 0 0 6 .$ Against Gaussian-process Bayesian optimization at the same acquisition budget, uncertainty-driven acquisition finds 1.46-1.53× more positives and is markedly more reproducible: the Gaussian-process trajectories span 2547-3695 positives under UCB and 1855-4007 under EI, against 4374-4584 for MC dropout. The held-out rows separate discovery from learning. Both Gaussian-process pools carry over four times the random strategy’s positives, raising the training pool’s positive rate from 4.2% to 9.4% and 9.7%, yet neither trains a better classifier than random acquisition: test ROC-AUC is $0 . 9 2 4 \pm 0 . 0 1 2$ and $0 . 9 2 3 \pm 0 . 0 1 2$ against $0 . 9 3 2 \pm 0 . 0 0 2$ differences within the spread across trajectories. Were the number of positives the operative variable, the Gaussian-process strategies would be expected to recover much of the gap; they recover none of it. This suggests that positives acquired near the decision boundary are more informative to the model than an equal or larger number acquired by objective-driven search—a hypothesis this experiment motivates but does not establish, since testing it requires pools matched on positive count, which we leave to future work.

(a) Energy flux label

![](images/page_6_image_1.jpg)

(b) Temperature T

T (K)

![](images/page_6_image_4.jpg)

ā(eV)

(c) Inter-site coupling βo

β₀ (eV)

![](images/page_6_image_8.jpg)

(d) Mean on-site energy ā

![](images/page_6_image_10.jpg)

![](images/page_6_image_11.jpg)

Figure 3: PCA projection of the graph-level latent space $\mathbf { z } _ { \mathcal { G } }$ for one GVAE seed on the interpolation test set; the three components capture 40.1%, 22.6% and 9.5% of the variance (72.2% in total), and all three axes are principal components. (a) Positive (refrigerating, blue; $n   =   2 5 4 )$ and negative (dissipative, red; $n = 5 7 4 6 )$ configurations. (b-d) The same projection colored by physical parameters, none of which is supplied as a training target.

Three structural asymmetries qualify the comparison. The budgets are matched on acquisition only: every active-learning strategy, random included, starts from the same 28,000-graph labelled pool, which the Gaussian process does not use, so by the end the graph surrogate has seen 28,000 more oracle evaluations than the GP. A Gaussian process also requires a fixed-dimensional input, so one is fitted per topology: the baseline shares no information between geometries and cannot be applied to an unseen one at all, whereas the graph surrogate transfers. It divides its budget evenly across topologies while the active-learning loop reallocates, though Appendix J shows this does not account for the gap — the loop spends more of its budget on 1×4 and still loses there, and less on the 2D grids and still wins. Conversely, the baseline examines far more candidates per acquired point than the loop does, 1,200 against 20, so the candidate budget does not handicap it. The baseline is a standard Gaussian-process implementation run cold: seeded from twelve random points per topology, refitted on at most 300 of its accumulated evaluations, and driven by acquisitions that maximize the flux rather than seek its threshold. Warm-starting it from the existing labelled pool, replacing the exact GP with a sparse approximation, or adopting a level-set acquisition matched to the counting metric would each strengthen it, and none is tested here.

Table 3: Search results at a matched budget of 16,000 oracle calls, three independent trajectories per strategy. The held-out rows are obtained by retraining a GVAE from scratch on the shared 28,000-graph initial pool plus that strategy’s 16,000 acquisitions, giving a 44,000-graph pool in every case, so they isolate which points were acquired rather than how many; the rows above them concern the search itself, which for GP-BO uses no initial pool. Enrichment is the ratio of positives found to the random strategy at the same budget. The two GP-BO columns are the same Gaussian-process surrogate under different acquisition functions; it divides its budget evenly across the eight topologies, because a Gaussian process requires a fixed-dimensional input space, whereas the active-learning loop reallocates (Appendix J).

|  | Random | MC-dropout | GP-BO (EI) | GP-BO (UCB) | Deep ensemble |
| --- | --- | --- | --- | --- | --- |
| Positives found | 670 ± 14 | 4477 ± 105 | 2923 ± 1076 | 3073 ± 580 | 4925 ± 47 |
| Oracle calls per positive | 23.88 ± 0.49 | 3.58 ± 0.08 | 6.04 ± 2.36 | 5.33 ± 0.98 | 3.25 ± 0.03 |
| Enrichment over random | 1.00 | 6.68× | 4.36× | 4.58× | 7.35× |
| range across topologies | - | 4.20-8.35× | 1.35-6.15× | 2.21-6.54× | 4.65-9.92× |
| Final pool positive rate | 4.23% | 12.88% | 9.35% | 9.69% | 13.90% |
| Interpolation ROC-AUC | 0.932 ± 0.002 | 0.946 ± 0.011 | 0.924 ± 0.012 | 0.923 ± 0.012 | 0.942 ± 0.002 |
| Extrapolation ROC-AUC | 0.911 ± 0.006 | 0.934 ± 0.006 | 0.909 ± 0.014 | 0.897 ± 0.010 | 0.904 ± 0.014 |

## 5 Conclusions

We have presented a guided-search framework for discovering nanoscale electronic devices that absorb thermal energy from their surroundings. Systems that support positive bosonic energy flux are physically plausible but combinatorically rare. By learning a latent landscape that separates cooling from dissipative regimes and targeting the decision boundary with uncertainty-driven active learning, the pipeline discovers positive-flux configurations at rates far exceeding random exploration while generalizing to unseen topologies. Acquisition uses MC-dropout variance at the classifier head, so it is uncertainty near the decision boundary that drives the enrichment, as in the discriminative baselines of Appendix I; the latent space instead organizes the search space and provides physical interpretability, and we do not claim it causes the enrichment. Using the decoder generatively is beyond the scope of the present work, and so is the experimental realizability. Although quantum absorption refrigeration has been demonstrated experimentally for a three mode trapped-ion system [8], the complexity of a many-body transport problem with competing quantum resonances, electronic correlations, vibronic coupling and thermalization does not allow quantitative predictions, and motivates surrogate-guided search with more realistic models. A most promising result of our study is the semantic latent space, which hints at the existence of "cooling coordinates" - low-dimensional, physically interpretable quantities separating cooling from non-cooling regimes. Extracting the physical information underlying these coordinates from the latent vectors would provide both a closed-form design criterion and deeper physical understanding, which is beyond the scope of this work.

**Code availability:** The code for the oracle, the GVAE, the active-learning loop and the baselines, together with the scripts that generate all datasets used here, is publicly available at [https://github.com/sblyufer/cool-graphs](https://github.com/sblyufer/cool-graphs) and archived on Zenodo [41].

## Acknowledgments and Disclosure of Funding

This research was supported by the Technion Nevet Quantum grant, the Israel Science Foundation (Grant No. 2256/22) and the United States-Israel Binational Science Foundation (Grant No. 2020327). The authors declare no competing interests.

## References

[1] Eric Pop. Energy dissipation and transport in nanoscale devices. Nano Research, 3(3):147–169, 2010.

[2] David G Cahill, Wayne K Ford, Kenneth E Goodson, Gerald D Mahan, Arun Majumdar, Humphrey J Maris, Roberto Merlin, and Simon R Phillpot. Nanoscale thermal transport. Journal of applied physics, 93(2):793–818, 2003.

[3] James Myers. Future chips will be hotter than ever. IEEE Spectrum, 2025.

[4] Yonatan Dubi and Massimiliano Di Ventra. Colloquium: Heat flow and thermoelectricity in atomic and molecular junctions. Reviews of Modern Physics, 83(1):131–155, 2011.

[5] Michael Thoss and Ferdinand Evers. Perspective: Theory of quantum transport in molecular junctions. The Journal of chemical physics, 148(3), 2018.

[6] Bart Cleuren, Bob Rutten, and Christian Van den Broeck. Cooling by heating: Refrigeration powered by photons. Physical review letters, 108(12):120603, 2012.

[7] Amikam Levy and Ronnie Kosloff. Quantum absorption refrigerator. Physical review letters, 108(7):070604, 2012.

[8] Gleb Maslennikov, Shiqian Ding, Roland Hablützel, Jaren Gan, Alexandre Roulet, Stefan Nimmrichter, Jibo Dai, Valerio Scarani, and Dzmitry Matsukevich. Quantum absorption refrigerator with trapped ions. Nature communications, 10(1):202, 2019.

[9] Michael Iv, Saar Rahav, and Uri Peskin. Emergence of boltzmann subspaces in open quantum systems far from equilibrium. Physical Review Letters, 132(11):110401, 2024.

[10] Burr Settles. Active learning literature survey. Technical report, University of Wisconsin-Madison Department of Computer Sciences, 2009.

[11] Turab Lookman, Prasanna V Balachandran, Dezhen Xue, and Ruihao Yuan. Active learning in materials science with emphasis on adaptive sampling using uncertainties for targeted design. npj Computational Materials, 5(1):21, 2019.

[12] A Gilad Kusne, Heshan Yu, Changming Wu, Huairuo Zhang, Jason Hattrick-Simpers, Brian DeCost, Suchismita Sarker, Corey Oses, Cormac Toher, Stefano Curtarolo, et al. On-the-fly closed-loop materials discovery via bayesian active learning. Nature communications, 11(1): 5966, 2020.

[13] Justin Gilmer, Samuel S Schoenholz, Patrick F Riley, Oriol Vinyals, and George E Dahl. Neural message passing for quantum chemistry. In International Conference on Machine Learning (ICML), 2017.

[14] Michael M Bronstein, Joan Bruna, Taco Cohen, and Petar Velickovi ˇ c. Geometric deep learning: ´ Grids, groups, graphs, geodesics, and gauges. arXiv preprint arXiv:2104.13478, 2021.

[15] Thomas N Kipf and Max Welling. Variational graph auto-encoders. arXiv preprint arXiv:1611.07308, 2016.

[16] Martin Simonovsky and Nikos Komodakis. Graphvae: Towards generation of small graphs using variational autoencoders. In International Conference on Artificial Neural Networks, 2018.

[17] Kristof Schütt, Pieter-Jan Kindermans, Huziel E. Sauceda, Stefan Chmiela, Alexandre Tkatchenko, and Klaus-Robert Müller. SchNet: A continuous-filter convolutional neural network for modeling quantum interactions. In Advances in Neural Information Processing Systems (NeurIPS), 2017.

[18] Johannes Gasteiger, Janek Groß, and Stephan Günnemann. Directional message passing for molecular graphs. In International Conference on Learning Representations (ICLR), 2020.

[19] Kristof T. Schütt, Oliver T. Unke, and Michael Gastegger. Equivariant message passing for the prediction of tensorial properties and molecular spectra. In International Conference on Machine Learning (ICML), 2021.

[20] Simon Batzner, Albert Musaelian, Lixin Sun, Mario Geiger, Jonathan P. Mailoa, Mordechai Kornbluth, Nicola Molinari, Tess E. Smidt, and Boris Kozinsky. E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials. Nature Communications, 13(1): 2453, 2022.

[21] Rafael Gómez-Bombarelli, Jennifer N Wei, David Duvenaud, José Miguel Hernández-Lobato, Benjamín Sánchez-Lengeling, Dennis Sheberla, Jorge Aguilera-Iparraguirre, Timothy D Hirzel, Ryan P Adams, and Alán Aspuru-Guzik. Automatic chemical design using a data-driven continuous representation of molecules. ACS Central Science, 4(2):268–276, 2018.

[22] Amil Merchant, Simon Batzner, Samuel S Schoenholz, Muratahan Aykol, Gowoon Cheon, and Ekin Dogus Cubuk. Scaling deep learning for materials discovery. Nature, 624:80–85, 2023.

[23] Paolo A. Erdman and Frank Noé. Model-free optimization of power/efficiency tradeoffs in quantum thermal machines using reinforcement learning. PNAS Nexus, 2(8):pgad248, 2023.

[24] Emmanuel Bengio, Moksh Jain, Maksym Korablyov, Doina Precup, and Yoshua Bengio. Flow network based generative models for non-iterative diverse candidate generation. In Advances in Neural Information Processing Systems (NeurIPS), 2021.

[25] Moksh Jain, Tristan Deleu, Jason Hartford, Cheng-Hao Liu, Alex Hernandez-Garcia, and Yoshua Bengio. GFlowNets for AI-driven scientific discovery. Digital Discovery, 2(3):557–577, 2023.

[26] Heinz-Peter Breuer and Francesco Petruccione. The theory of open quantum systems. OUP Oxford, 2002.

[27] Uri Peskin. Quantum Mechanics in Nanoscience and Engineering. Cambridge University Press, 2023.

[28] Peter W Battaglia, Jessica B Hamrick, Victor Bapst, Alvaro Sanchez-Gonzalez, Vinicius Zambaldi, Mateusz Malinowski, Andrea Tacchetti, David Raposo, Adam Santoro, Ryan Faulkner, et al. Relational inductive biases, deep learning, and graph networks. In arXiv preprint arXiv:1806.01261, 2018.

[29] Qi Liu, Miltiadis Allamanis, Marc Brockschmidt, and Alexander Gaunt. Constrained graph variational autoencoders for molecule design. In Advances in Neural Information Processing Systems (NeurIPS), 2018.

[30] Benjamín Sánchez-Lengeling and Alán Aspuru-Guzik. Inverse molecular design using machine learning: Generative models for matter engineering. Science, 361(6400):360–365, 2018.

[31] Petar Velickovi ˇ c, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Lio, and Yoshua ´ Bengio. Graph attention networks. In International Conference on Learning Representations (ICLR), 2018.

[32] Yujia Li, Daniel Tarlow, Marc Brockschmidt, and Richard Zemel. Gated graph sequence neural networks. In International Conference on Learning Representations (ICLR), 2016.

[33] Juho Lee, Yoonho Lee, Jungtaek Kim, Adam Kosiorek, Seungjin Choi, and Yee Whye Teh. Set transformer: A framework for attention-based permutation-invariant neural networks. In International Conference on Machine Learning (ICML), 2019.

[34] Diederik P Kingma and Max Welling. An introduction to variational autoencoders. Foundations and Trends in Machine Learning, 12(4):307–392, 2019.

[35] Irina Higgins, Loic Matthey, Arka Pal, Christopher Burgess, Xavier Glorot, Matthew Botvinick, Shakir Mohamed, and Alexander Lerchner. beta-vae: Learning basic visual concepts with a constrained variational framework. In ICLR, 2017.

[36] Takuya Akiba, Shotaro Sano, Toshihiko Yanase, Takeru Ohta, and Masanori Koyama. Optuna: A next-generation hyperparameter optimization framework. In KDD, pages 2623–2631, 2019.

[37] Yarin Gal and Zoubin Ghahramani. Dropout as a bayesian approximation: Representing model uncertainty in deep learning. In International Conference on Machine Learning (ICML), 2016.

[38] Aslak Djupskås, Signe Riemer-Sørensen, and Alexander Johannes Stasik. Unreliable Monte Carlo dropout uncertainty estimation. In Proceedings of the 7th Northern Lights Deep Learning Conference (NLDL), volume 307 of Proceedings of Machine Learning Research, 2026.

[39] Balaji Lakshminarayanan, Alexander Pritzel, and Charles Blundell. Simple and scalable predictive uncertainty estimation using deep ensembles. In Advances in Neural Information Processing Systems (NeurIPS), 2017.

[40] Jake L. Amey, Jake Keeley, Tajwar Choudhury, and Ilya Kuprov. Neural network interpretation using descrambler groups. Proceedings of the National Academy of Sciences, 118(5): e2016917118, 2021. doi: 10.1073/pnas.2016917118.

[41] Sofia Blyufer, Amir Kleiner, and Uri Peskin. Cool graphs: Active property search towards quantum nano-refrigerators (code), 2026. URL [https://doi.org/10.5281/zenodo.23892491](https://doi.org/10.5281/zenodo.23892491).

[42] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In International Conference on Learning Representations (ICLR), 2019.

## Appendix A The Model System

The 2D system modeled as a junction consists of $n = n _ { \mathrm { r o w } } \cdot n _ { \mathrm { c o l } }$ electronic sites arranged in a grid-like structure. Each site is coupled to n bosonic baths via a connectivity matrix $\hat { W }$ (where a naive coupling of each site to a single local bath corresponds, e.g., to coupling to local phonon modes) and to two fermionic electrodes.

The open system of two electrodes, n sites, and n baths is described by the total Hamiltonian:

$$
\hat { H } _ { \mathrm { t o t a l } } = \hat { H } _ { \mathrm { S } } + \hat { H } _ { \mathrm { R } } + \hat { H } _ { \mathrm { R S } } ,\tag{1}
$$

where $\hat { H } _ { \mathrm { S } }$ is the system Hamiltonian, $\hat { H } _ { \mathrm { R } }$ is the Hamiltonian of the bosonic and fermionic reservoirs, and $\hat { H } _ { \mathrm { R S } }$ is the interaction Hamiltonian. The system is weakly coupled to the environment, such that each reservoir is in its own quasi-equilibrium and characterized by one or more of the following parameters: $\mu _ { L / R } ,$ , the chemical potential of the left/right electrode; $T .$ , the temperature of all reservoirs (taken to be the same for simplicity); $W _ { i j }$ , the coupling of the ith site to the jth bath (normalized so that $\textstyle \sum _ { i , j } W _ { i j }   =   1$ to ensure the overall coupling does not increase with system size); and $\eta _ { 0 } ^ { L / R }$ , the coupling strength to the left/right electrode, with effective coupling $\eta ^ { i , J } =$ $\eta _ { 0 } ^ { J } e ^ { - 2 \lambda _ { E } ( \vec { r _ { i , J } } - 1 ) }$ , where $\lambda _ { E }$ is a decay constant and $r _ { i , J }$ is the minimal distance between the ith site and electrode $J .$

The single-particle orbital energies $\{ \varepsilon _ { n } \} _ { n = 0 } ^ { N - 1 }$ and orbitals $\{ v _ { n } \} _ { n = 0 } ^ { N - 1 }$ are obtained by diagonalizing the single-particle Hamiltonian $\hat { h } _ { \mathrm { s y s } } ;$

$$
[ \hat { h } _ { \operatorname { s y s } } ] _ { i j } =  \begin{cases} { \alpha _ { i } } & { \operatorname { i f } \: i = j , } \\ { \beta _ { 0 } \: e ^ { - \lambda _ { M } ( r _ { i j } - 1 ) } } & { \operatorname { i f } \: i \neq j , } \\ \end{cases}\tag{2}
$$

where $\alpha _ { i }$ is the on-site energy, $\beta _ { 0 }$ is the inter-site coupling parameter, $\lambda _ { M }$ is the material decay parameter, and $r _ { i j }$ is the Euclidean distance between sites. In this formulation, $v _ { n } ^ { i }$ is the projection of the nth orbital on the ith local site.

To transition from the single-particle to the many-body description, we employ the formalism of second quantization. The fermionic annihilation and creation operators for local sites are $d _ { i }$ and $d _ { i } ^ { \dagger }$ and for single-particle orbitals are $a _ { n }$ and $a _ { n } ^ { \dagger }$ . The local annihilation operator can be expanded as:

$$
d _ { i } = \sum _ { n = 0 } ^ { N - 1 } v _ { n } ^ { i }   a _ { n } .\tag{3}
$$

The many-body system Hamiltonian is:

$$
\hat { H } _ { \mathtt { S } } = \sum _ { n = 0 } ^ { N - 1 } \varepsilon _ { n }   a _ { n } ^ { \dagger } a _ { n } ,\tag{4}
$$

where electron–electron interactions are excluded for simplicity. For $N$ orbitals, the many-body Fock space has dimension $M = 2 ^ { N }$ , and each state $| m \rangle$ specifies the occupation of every orbital. For example, $| m \rangle = | 1 1 0 0 \rangle$ indicates that orbitals $\varepsilon _ { 0 }$ and $\varepsilon _ { 1 }$ are occupied while $\varepsilon _ { 2 }$ and $\varepsilon _ { 3 }$ are empty.

The action of the creation operator $a _ { n } ^ { \dagger }$ on a many-body state $| m \rangle = | o _ { 1 } , o _ { 2 } , \ldots , o _ { N } \rangle$ is:

$$
a _ { n } ^ { \dagger } | o _ { 1 } , \ldots , o _ { n } , \ldots , o _ { N } \rangle =  \begin{cases} { ( - 1 ) ^ { \sum _ { i = 1 } ^ { n - 1 } o _ { i } } \left| o _ { 1 } , \ldots , 1 _ { n } , \ldots , o _ { N } \right\rangle } & { \mathbf { i f } \; o _ { n } = 0 , } \\ { 0 } & { \mathbf { i f } \; o _ { n } = 1 , } \\ \end{cases}\tag{5}
$$

where the phase factor accounts for the antisymmetry required by the Pauli exclusion principle [27].

## Appendix B Transport

The master equation for the eigenstate populations reads [27]:

$$
\frac { \partial } { \partial t } P _ { m } ( t ) = \sum _ { m ^ { \prime } } \left( \sum _ { J \in \{ L , R \} } \left[ k _ { J } ^ { \mathsf { ( f e r ) } } \right] _ { m , m ^ { \prime } } + \sum _ { n _ { b } = 1 } ^ { N } \left[ k _ { n _ { b } } ^ { \mathsf { ( b o s ) } } \right] _ { m , m ^ { \prime } } \right) P _ { m ^ { \prime } } ( t ) ,\tag{6}
$$

where $P _ { m } ( t )$ is the population of the mth many-body state, N is the number of baths, and $J \in \{ L , R \}$ is the electrode index.

The rate constants correspond to absorption or emission of a single electron or phonon:

$$
\left[ k _ { J } ^ { ( \mathsf { f e r } ) } \right] _ { m , m ^ { \prime } } = ( 1 - \delta _ { m , m ^ { \prime } } ) ( \Gamma _ { m , m ^ { \prime } } ^ { J ; e } + \Gamma _ { m , m ^ { \prime } } ^ { J ; h } ) - \delta _ { m , m ^ { \prime } } \sum _ { m ^ { \prime \prime } \neq m } ( \Gamma _ { m ^ { \prime \prime } , m } ^ { J ; e } + \Gamma _ { m ^ { \prime \prime } , m } ^ { J ; h } ) ,\tag{7}
$$

$$
\left[ k _ { n _ { b } } ^ { \mathsf { ( b o s ) } } \right] _ { m , m ^ { \prime } } = ( 1 - \delta _ { m , m ^ { \prime } } ) ( \Gamma _ { m , m ^ { \prime } } ^ { n _ { b } ; \mathsf { m } } + \Gamma _ { m , m ^ { \prime } } ^ { n _ { b } ; \mathsf { a b } } ) - \delta _ { m , m ^ { \prime } } \sum _ { m ^ { \prime \prime } \neq m } ( \Gamma _ { m ^ { \prime \prime } , m } ^ { n _ { b } ; \mathsf { c m } } + \Gamma _ { m ^ { \prime \prime } , m } ^ { n _ { b } ; \mathsf { a b } } ) .\tag{8}
$$

## B.1 Fermionic Transition Rates

The fermionic transition rate for electrode J is:

$$
\Gamma _ { m , m ^ { \prime } } ^ { J ; h / e } = \frac { 1 } { \hbar } \left| \sum _ { i = 0 } ^ { N - 1 } \eta ^ { i , J } \langle m | d _ { i } | m ^ { \prime } \rangle \right| ^ { 2 } f _ { J } ^ { ( h / e ) } ( E _ { m ^ { \prime } } - E _ { m } ) ,\tag{9}
$$

where $\textstyle E _ { m } = \sum _ { n } \varepsilon _ { n } \mathop { o _ { n } ^ { ( m ) } }$ is the many-body state energy. Using the expansion from Equation (3), this becomes $\begin{array} { r } { \left| \sum _ { i = 0 } ^ { N - 1 } \sum _ { n = 0 } ^ { N - 1 } \eta ^ { i , J } v _ { n } ^ { i } \langle m | a _ { n } | m ^ { \prime } \rangle \right| ^ { 2 } } \end{array}$ . This expression is non-zero only when $| m \rangle$ and $| m ^ { \prime } \rangle$ differ in exactly one orbital: for holes, $\rho _ { n } ^ { ( m ) } = 0$ and $\rho _ { n } ^ { ( m ^ { \prime } ) } = 1$ ; for electrons, $\rho _ { n } ^ { ( m ) } = 1$ and $\rho _ { n } ^ { ( m ^ { \prime } ) } = 0$ . For example, in a two-orbital system, the non-zero electron transitions are:

$$
( | m \rangle , | m ^ { \prime } \rangle ) \in \{ ( | 0 0 \rangle , | 0 1 \rangle ) , \; ( | 0 0 \rangle , | 1 0 \rangle ) , \; ( | 0 1 \rangle , | 1 1 \rangle ) , \; ( | 1 0 \rangle , | 1 1 \rangle ) \} .\tag{10}
$$

The electrode spectral density $J _ { J } ( \varepsilon )$ is treated within the wide-band approximation and absorbed as a constant scaling factor into the coupling parameters $\eta ^ { i , J }$ . The Fermi–Dirac distributions are:

$$
f _ { J } ^ { e } ( \varepsilon ) = \frac { 1 } { \operatorname { e x p } \Bigl ( \frac { \varepsilon - \mu _ { J } } { k _ { B } T } \Bigr ) + 1 } , \qquad f _ { J } ^ { h } ( \varepsilon ) = 1 - f _ { J } ^ { e } ( \varepsilon ) ,\tag{11}
$$

where $\mu _ { J }$ is the chemical potential of electrode $J .$

## B.2 Bosonic Transition Rates

The bosonic transition rate for bath $n _ { b }$ is:

$$
\Gamma _ { m , m ^ { \prime } } ^ { n _ { b } ; \mathsf { e m } / \mathsf { a b } } = \frac { 1 } { \hbar } \left| \langle m | \sum _ { i = 0 } ^ { N - 1 } W _ { i , n _ { b } } \: d _ { i } ^ { \dagger } d _ { i } | m ^ { \prime } \rangle \right| ^ { 2 } g _ { n _ { b } } ^ { ( \mathsf { e m } / \mathsf { a b } ) } ( E _ { m ^ { \prime } } - E _ { m } ) ,\tag{12}
$$

where the spectral density of the bosonic baths is assumed constant and absorbed into W. Using the orbital expansion (Equation (3)), $\begin{array} { l } { \langle m | \sum _ { i } W _ { i , n _ { b } } d _ { i } ^ { \dagger } d _ { i } | m ^ { \prime } \rangle = \langle m | \sum _ { i } W _ { i , n _ { b } } \sum _ { n , n ^ { \prime } } v _ { n } ^ { i } v _ { n ^ { \prime } } ^ { i } \: a _ { n } ^ { \dagger } a _ { n ^ { \prime } } | m ^ { \prime } \rangle } \\ \end{array}$ This is non-zero only when $| m \rangle$ and $| m ^ { \prime } \rangle$ differ in exactly two orbitals—one switching from occupied to empty and the other from empty to occupied. For emission, $n > n ^ { \prime }$ ; for absorption, $n ^ { \prime } > n$ . For a two-orbital system, the only non-zero bosonic transition is $( | m \rangle , | m ^ { \prime } \rangle ) = ( | 0 1 \rangle , \hat { | } 1 0 \rangle )$ .

The Bose–Einstein distributions are:

$$
g _ { n _ { b } } ^ { \mathsf { a b } } ( \varepsilon ) = \frac { 1 } { \operatorname { e x p } \Bigl ( \frac { \varepsilon } { k _ { B } T } \Bigr ) - 1 } , \qquad g _ { n _ { b } } ^ { \mathsf { e m } } ( \varepsilon ) = 1 + g _ { n _ { b } } ^ { \mathsf { a b } } ( \varepsilon ) .\tag{13}
$$

## Appendix C Observables

The total rate matrix is:

$$
K _ { \mathsf { t o t } } = K _ { L } ^ { \mathrm { f e r } } + K _ { R } ^ { \mathrm { f e r } } + K ^ { \mathsf { b o s } } ,\tag{14}
$$

where $\begin{array} { r } { K ^ { \mathrm { b o s } } = \sum _ { n _ { b } } k _ { n _ { b } } ^ { ( \mathrm { b o s } ) } } \end{array}$

The steady-state population vector $P ^ { s s }$ satisfies $K _ { \mathrm { t o t } }   P ^ { s s } = 0$ with $\textstyle \sum _ { m } P _ { m } ^ { s s } = 1$ , where $P _ { m } ^ { s s }$ is the steady-state population of many-body state $| m \rangle$ . In practice, $P ^ { s s }$ is obtained by computing the null space of $K _ { \mathrm { t o t } }$ via singular value decomposition and normalizing.

The energy density matrix is defined as $[ \rho _ { S } ] _ { m , m ^ { \prime } } = \delta _ { m , m ^ { \prime } } P _ { m }$ , and the energy flux from the environment into the system is:

$$
\frac { \partial } { \partial t } \mathop { \tt t r } ( \rho _ { S } \hat { H } _ { S } ) = \mathop { \tt t r } \biggl [ \left( \frac { \partial } { \partial t } \rho _ { S } \right) \hat { H } _ { S } \biggr ] \: .\tag{15}
$$

Since the contributions from all reservoirs are additive in the weak-coupling limit $\begin{array} { r } { ( \frac { \partial } { \partial t } \rho _ { S } = K _ { \mathrm { t o t } } \rho _ { S } ) } \end{array}$ the energy flux from the bosonic reservoirs alone is:

$$
F _ { E } = \operatorname { \mathsf { t r } } \Bigl [ K ^ { \operatorname { \mathsf { b o s } } } \rho _ { S } \: \hat { H } _ { S } \Bigr ] = \mathbf { E } ^ { \top } K ^ { \operatorname { \mathsf { b o s } } } P ^ { { s s } } ,\tag{16}
$$

where E is the vector of many-body state energies. The units of $F _ { E }$ are $\mathrm { e V / s , }$ determined by E in $\mathrm { e V } ,$ $K$ in $\mathrm { s } ^ { - 1 }$ (with ℏ in $\mathbf { e V } { \cdot } \mathbf { s } )$ , and $P$ being dimensionless. A positive $F _ { E }$ indicates net energy absorption from the bosonic environment.

## Appendix D Positive Energy Flux in a Two-Level Model System

In a two-site system $( N = 2 )$ , the single-particle Hamiltonian is:

$$
\hat { h } _ { \mathrm { s y s } } = \left( \begin{matrix} { \alpha _ { 0 } } & { \beta _ { 0 } } \\ { \beta _ { 0 } } & { \alpha _ { 1 } } \\ \end{matrix} \right) ,\tag{17}
$$

yielding orbitals $v_{0} = \binom{v_{0}^{0}}{v_{0}^{1}}, v_{1} = \binom{v_{1}^{0}}{v_{1}^{1}}$ and orbital energies $\varepsilon _ { 0 } , \varepsilon _ { 1 }$ . The many-body states are |00⟩, $| 0 1 \rangle ,   | 1 0 \rangle ,   | 1 1 \rangle$ , with state-energies in ascending order. For simplicity, $\lambda _ { E } = 1 0 0 0$ so that the left and right electrodes are only connected to the left and right sites respectively. Each bath is connected solely to a single site, giving $W = { \mathrm { s c a l e } } \cdot { \tilde { I } }$ , where Ĩ is the normalized identity matrix.

The fermionic rate matrix for the right electrode is:

$$
K _ { R } ^ { \sf f e r } = \left( \begin{matrix} { - ( \Gamma _ { 0 1 } ^ { R , e } + \Gamma _ { 1 0 } ^ { R , e } ) } & { \Gamma _ { 0 0 } ^ { R , h } } & { \Gamma _ { 0 0 } ^ { R , h } } & { 0 } \\ { \Gamma _ { 0 1 } ^ { R , e } } & { - ( \Gamma _ { 0 0 } ^ { R , h } + \Gamma _ { 1 1 } ^ { R , e } ) } & { 0 } & { \Gamma _ { 0 1 } ^ { R , h } } \\ { \Gamma _ { 1 0 } ^ { R , e } } & { 0 } & { - ( \Gamma _ { 0 0 } ^ { R , h } + \Gamma _ { 1 1 } ^ { R , e } ) } & { \Gamma _ { 1 0 } ^ { R , h } } \\ { 0 } & { \Gamma _ { 1 1 } ^ { R , e } } & { \Gamma _ { 1 1 } ^ { R , e } } & { - ( \Gamma _ { 0 1 } ^ { R , h } + \Gamma _ { 1 0 } ^ { R , h } ) } \\ \end{matrix} \right)\tag{18}
$$

where, for example, $\begin{array} { r } { \Gamma _ { | 1 0 \rangle \rightarrow | 1 1 \rangle } ^ { R , e } = \frac { 1 } { \hbar } | \eta ^ { 1 , R } v _ { 1 } ^ { 1 } | ^ { 2 } f _ { R } ^ { e } ( \varepsilon _ { 1 } ) } \end{array}$

The bosonic rate matrix is:

$$
K ^ { \mathsf { b o s } } = \left( \begin{matrix} { 0 } & { 0 } & { 0 } & { 0 } \\ { 0 } & { - ( \Gamma _ { 0 1 \to 1 0 } ^ { \mathsf { a b } , 0 } + \Gamma _ { 0 1 \to 1 0 } ^ { \mathsf { a b } , 1 } ) } & { \Gamma _ { 1 0 \to 0 1 } ^ { \mathsf { e m } , 0 } + \Gamma _ { 1 0 \to 0 1 } ^ { \mathsf { e m } , 1 } } & { 0 } \\ { 0 } & { \Gamma _ { 0 1 \to 1 0 } ^ { \mathsf { a b } , 0 } + \Gamma _ { 0 1 \to 1 0 } ^ { \mathsf { a b } , 1 } } & { - ( \Gamma _ { 1 0 \to 0 1 } ^ { \mathsf { e m } , 0 } + \Gamma _ { 1 0 \to 0 1 } ^ { \mathsf { e m } , 1 } ) } & { 0 } \\ { 0 } & { 0 } & { 0 } & { 0 } \\ \end{matrix} \right)\tag{19}
$$

where, for example, $\begin{array} { r } { \Gamma _ { | 1 0 \rangle \rightarrow | 0 1 \rangle } ^ { 0 , \mathsf { e m } } = \frac { 1 } { \hbar } | W _ { i , 0 } v _ { 0 } ^ { 0 } v _ { 1 } ^ { 0 } | ^ { 2 } g _ { 0 } ^ { \mathsf { e m } } ( \varepsilon _ { 1 } - \varepsilon _ { 0 } ) } \end{array}$

Finding $P ^ { s s } = ( P _ { 0 0 } ,   P _ { 0 1 } ,   P _ { 1 0 } ,   P _ { 1 1 } ) ^ { \top }$ from $K _ { \mathrm { t o t } } P ^ { s s } = 0$ yields the energy flux $F _ { E } = \mathbf { E } ^ { \top } K ^ { \mathsf { b o s } } P ^ { s s }$

Figure 4 shows $F _ { E }$ computed for varying site energy differences $( \alpha _ { 1 } - \alpha _ { 0 } )$ at different $\beta _ { 0 }$ values. When $\left\| \beta _ { 0 } \right\|$ is small relative to the energy offset, the orbitals are highly localized at the contact sites. In this regime, the orbital coupled to the electrode with higher chemical potential is preferentially occupied, while the other is mainly empty. When the occupied orbital has the lower energy, the steady-state population ratio between the high- and low-energy orbitals is kept below the Boltzmann level, resulting in net energy absorption from the bosonic reservoirs $( F _ { E } > 0 )$ the nano-refrigerator regime. Conversely, when the occupied orbital has higher energy, energy is dissipated $( F _ { E } < 0 )$ . If $| \beta _ { 0 } |$ is too large, the orbitals delocalize, the occupation differences vanish, and the system becomes purely dissipative.

![](images/page_14_chart_0.jpg)

Figure 4: Energy flux $F _ { E }$ for a two-level system at varying $\beta _ { 0 }$ . Parameters: $\alpha _ { 0 } = 0 . 4 \mathrm { e V } , \alpha _ { 1 } \in$ $[ - 0 . 4 , 1 . 2 ] \; \mathrm { e V } ,   W   =   0 . 0 1 5   \cdot   \tilde { I } ,   T   =   2 9 8   \mathrm { K } ,   \lambda _ { M }   =   \lambda _ { E }   =   1 0 0 0 ,   \eta _ { 0 } ^ { L / R }   =   0 . 0 1 5   \mathrm { e V } ,   \mu _ { L }   =   4   \mathrm { e V } ,$ $\mu _ { R } = 0$ . Top: $\beta _ { 0 } = - 0 . 0 1 \: \mathrm { e V } ;$ middle: $\beta _ { 0 } = - 0 . 0 0 1$ eV; bottom: $\vec { \beta _ { 0 } } = - 0 . 1 \: \mathrm { e V } .$

## Appendix E Bath Connectivity

The formalism of Appendix A admits an arbitrary site–bath coupling matrix; the patterns described here are a sampling choice, not a restriction of the model. The coupling is drawn as $W = W _ { \mathrm { s c a l e } }   \tilde { W }$ where $W _ { \mathrm { s c a l e } }$ sets the overall strength and the pattern $\tilde { W }$ is drawn per configuration from ten options. Each is normalized to $\begin{array} { r } { \sum _ { i j } \tilde { W } _ { i j } = 1 } \end{array}$ , so the total coupling is fixed at $W _ { \mathrm { s c a l e } }$ independently of system size and the patterns differ only in how it is distributed: those confined to fewer sites couple those sites more strongly. Three are diagonal, coupling each site to its own bath—e.g. local phonon modes—with equal, linearly decreasing or random strengths (0.35 in total); six couple baths only to the leftmost or rightmost column, in some variants extending into the adjacent column or sharing a bath between neighbours, leaving the remaining sites uncoupled from the bosonic environment (0.60); and one couples every site to every bath equally, which suppresses the bosonic rates almost entirely and is therefore sampled least (0.05).

## Appendix F Flux Distribution and Threshold Justification

Figure 5 shows the distribution of energy flux $F _ { E }$ across the dataset, plotted on a symmetric logarithmic scale (values with $| F _ { E } | < 1 0 \: \mathrm { e V / s }$ are binned to zero). The distribution is strongly asymmetric: the vast majority of configurations are dissipative $( F _ { E } < 0 )$ , with magnitudes concentrated around $1 0 ^ { 6 } \mathrm { - } 1 0 ^ { 1 0 }   \mathrm { e } \mathring { \mathrm { V } } / \mathrm { s }$ , while positive-flux configurations are comparatively rare. Figure 6 provides a close-up of the positive-flux region, showing that the bulk of energy-absorbing configurations produce fluxes in the range $1 0 ^ { 3 } \mathrm { { - } 1 0 ^ { 1 0 }   \mathrm { { \tilde { e } V / s } } }$

The threshold $F _ { E } > 1 0 ^ { 5 }$ eV/s was chosen as a conservative lower bound for physically meaningful energy absorption rates. Systems exhibiting positive bosonic flux of practical interest typically produce values in the range $\left[ 1 0 ^ { 7 } \text {-} 1 0 ^ { 1 0 } \text { eV/s} \right.$ , several orders of magnitude above the threshold. Nearzero fluxes $( | F _ { E } | \ll 1 0 ^ { 5 }   \mathrm { \tilde { e V } / s } )$ are ambiguous: they may arise from experimental noise in steady-state measurements. By placing the threshold well below the regime of interest, we ensure that the positive fluxes are distinctively defined.

![](images/page_15_chart_0.jpg)

Figure 5: Distribution of energy flux $F _ { E }$ across the dataset on a symmetric log scale. Values with $| \widetilde { F _ { E } } | < 1 0 \; \mathrm { e V / s }$ are binned to zero. The vertical dashed line marks the classification threshold at $1 0 ^ { 5 } \; \mathrm { e V / s }$

![](images/page_15_chart_2.jpg)

Figure 6: Close-up of the positive-flux region. The threshold at $1 0 ^ { 5 }$ eV/s separates weak positives from configurations with substantial energy absorption.

## Appendix G Hyperparameter Optimization

Hyperparameters were optimized using the Optuna framework [36], which employs a Tree-structured Parzen Estimator (TPE) to efficiently navigate the search space. The objective was PR-AUC on the validation set, with models trained on the 28,000-graph training pool. Table 4 gives the search ranges, the selected values, and the settings held fixed.

Training used the AdamW optimizer [42] with a ReduceLROnPlateau scheduler on the training loss (patience 10 epochs, factor 0.5). Final models are trained with five random seeds, each with early stopping on validation PR-AUC (patience 40, maximum 400 epochs); across those seeds the selected configuration converged after 263 epochs on average (range 133 - 341). Search trials were capped at 300 epochs and two hours; 24 completed and 105 were pruned, for 38.8 GPU-hours. The two-hour cap was binding for batch-size-32 trials, which stopped at ∼128 epochs against 273 for batch-128. The search was run on the GVAE and the resulting configuration transferred to the baselines, which were not separately tuned; for the two discriminative baselines the three loss weights are inert and the stage-0 autoencoder pre-train is skipped.

A second search over the positive-class weight, with the architecture frozen at the selection above, found no configuration that improved validation PR-AUC over the unweighted objective, which is reported throughout.

Table 4: Search space of the primary hyperparameter search, its selected values, and the settings held fixed. All continuous parameters were drawn on a log scale.

| Hyperparameter | Search Range | Selected |
| --- | --- | --- |
| Latent dimension (z) | {32,64,128} | 32 |
| Hidden dimension (H) | {64,128,256} | 128 |
| Learning rate | [10<sup>-4</sup>, 5 × 10<sup>-3</sup>] | 9.48 × 10<sup>-4</sup> |
| Training batch size | {32,64,128} | 128 |
| β<sub>recon</sub> | [1.0, 200.0] | 2.674 |
| β<sub>KL</sub> | [10<sup>-4</sup>, 10<sup>-1</sup>] | 5.90 × 10<sup>-3</sup> |
| β<sub>pred</sub> | [1.0, 300.0] | 65.84 |
| Fixed, not searched |  |  |
| MC-dropout rate | - | 0.2 |
| GAT message-passing layers | - | 2 |
| Attention heads (layer 1 / output) | - | 2 / 1 |
| Graph pooling | - | attention |
| Stage-0 pre-train epochs | - | 30 |

## Appendix H Ablations

Each cell changes one factor of the selected configuration and retrains five seeds. Differences are paired on seed – same initialization, same training rows, one hyperparameter changed – which removes the between-seed variance that dominates a five-run comparison and reduces the standard error of a difference from roughly 0.03 to 0.01–0.03. Table 5 reports differences against the baseline on the interpolation test set; an asterisk marks a difference exceeding two standard errors.

Table 5: Paired ablation differences on the interpolation test set, five seeds per cell. Parenthesised values are paired standard errors over those five seeds; the baseline figures carry sample standard deviations (PR-AUC 0.4089 ± 0.0399, ROC-AUC 0.9204 ± 0.0036). Cells are GVAE unless stated.

| Change | ∆ PR-AUC | ∆ ROC-AUC |
| --- | --- | --- |
| β<sub>KL</sub> = 0 | -0.017 (0.010) | +0.000 (0.003) |
| βKL × 10 | -0.108 (0.037)<sup>∗</sup> | -0.023 (0.010)<sup>∗</sup> |
| β<sub>recon</sub>/10 | -0.083 (0.017)<sup>∗</sup> | -0.022 (0.011)<sup>∗</sup> |
| Latent dimension 64 | -0.046 (0.023) | -0.004 (0.007) |
| Latent dimension 128 | -0.138 (0.028)<sup>∗</sup> | -0.027 (0.007)<sup>∗</sup> |
| Latent dimension 64, GAT | +0.038 (0.058) | +0.028 (0.025) |

The reconstruction term is load-bearing: weakening it tenfold costs 0.083 PR-AUC. The variational term is not, at least for prediction: removing it entirely is within noise on the interpolation and extrapolation test sets - the only difference clearing two standard errors is −0.003 (0.001) ROC-AUC on extrapolation, detectable but negligible - while raising it tenfold is severely damaging, so the selected value sits on a plateau on one side and a cliff on the other.

The KL term does, however, organize the latent space, which is the architecture’s stated purpose. Comparing $\beta _ { \mathrm { K L } } = 0$ against the baseline over five seeds, what the latent encodes is unchanged - temperature is linearly decodable at $R ^ { 2 }   =   0 . 9 9 3 \pm 0 . 0 0 4$ against $0 . 9 9 5 \pm 0 . 0 0 2$ - but how it is arranged degrades: the variance captured by the first principal component falls from $0 . 4 8 2 \pm 0 . 0 8 2$ to $0 . 3 7 2 \pm 0 . 0 5 6$ , and temperature’s rank correlation with a leading principal component falls from $0 . 9 8 4   \pm   0 . 0 1 \AA$ 4 to 0.928 ± 0.039 (3.8 standard errors). The arrangement also becomes seed-dependent: $\beta _ { 0 } { } ^ { \flat } \mathbf { s }$ correlation with a leading component spans 0.08 - 0.54 across the five unregularized seeds against 0.40 - 0.73 with regularization, so whether a projection displays a $\beta _ { 0 }$ gradient would depend on the seed chosen.

Latent dimension 32, selected by the search in all fifteen top trials, is confirmed for the GVAE: 128 is worse on every split and 64 is directionally worse within noise. For the discriminative GAT the latent dimension does not matter, with 64 marginally positive and all cells within noise, so this is a property of the generative model rather than of the task.

Finally, periodically replacing an acquisition with random selection - every eleventh cycle - leaves the uncertainty acquisitions unaffected: restricted to those cycles the per-cycle positive rate is $0 . 2 8 0 \pm 0 . 0 0 5 ^ { \overline { { } } }$ without injection against 0.281 ± 0.008 with it, a difference of 0.2 standard errors, and pairing on cycle index agrees (injection higher in 17 of 30 indices, sign test $p = 0 . 5 9 )$ . The design detects relative differences above 4.7%. Its only effect on a trajectory is the direct cost of the cycles spent at the base rate, two of 32 returning 3.4 - 4.2% positives against 25 - 36% for uncertainty cycles.

## Appendix I Baseline Comparison

Table 6 compares the GVAE against three alternatives on the natural dataset: a plain graph autoencoder (AE) with the same encoder and decoders but no variational term, and two purely discriminative models (GAT and GCN classifiers) with no decoders at all. All four use the configuration selected for the GVAE (Appendix G) and are scored on the same held-out sets.

Table 6: Predictive performance on the natural dataset, five seeds per model. ± is the sample standard deviation over seeds.

<table><tr><td rowspan="2">Model</td><td colspan="2">Interpolation</td><td colspan="2">Extrapolation</td></tr><tr><td>ROC-AUC</td><td>PR-AUC</td><td>ROC-AUC</td><td>PR-AUC</td></tr><tr><td>GVAE</td><td> $0 . 9 2 0 \pm 0 . 0 0 4$ </td><td> $0 . 4 0 9 \pm 0 . 0 4 0$ </td><td> $0 . 8 9 5 \pm 0 . 0 1 0$ </td><td> $0 . 3 3 9 \pm 0 . 0 3 1$ </td></tr><tr><td>AE</td><td> $0 . 9 1 5 \pm 0 . 0 0 6$ </td><td> $0 . 3 5 4 \pm 0 . 0 1 4$ </td><td> $0 . 8 9 0 \pm 0 . 0 1 0$ </td><td> $0 . 3 1 2 \pm 0 . 0 1 5$ </td></tr><tr><td>GAT classifier</td><td> $0 . 8 7 6 \pm 0 . 0 6 5$ </td><td> $0 . 2 8 7 \pm 0 . 1 0 4$ </td><td> $0 . 8 6 2 \pm 0 . 0 4 1$ </td><td> $0 . 2 5 5 \pm 0 . 0 6 5$ </td></tr><tr><td>GCN classifier</td><td> $0 . 8 9 6 \pm 0 . 0 0 4$ </td><td> $0 . 2 8 6 \pm 0 . 0 0 9$ </td><td> $0 . 8 7 9 \pm 0 . 0 0 4$ </td><td> $0 . 2 5 7 \pm 0 . 0 0 7$ </td></tr></table>

Two patterns separate the models, and both appear only in PR-AUC. The two architectures carrying auxiliary decoders outperform the two purely discriminative ones by 0.07-0.12 PR-AUC on the interpolation test set, consistent with Appendix H, where weakening the reconstruction term tenfold costs 0.083. Among the two generative models the variational term adds a further 0.055 (s.e. 0.019), though on extrapolation that narrows to 0.027 (s.e. 0.015) and is no longer resolvable. ROC-AUC barely separates the GVAE and the AE (0.920 against 0.915), which is expected at a 4.2% base rate: PR-AUC is the metric sensitive to performance on the rare class. The GAT classifier is also by far the least stable model, with a seed spread of ±0.104 test PR-AUC against ±0.040 for the GVAE and ±0.009 for the GCN, so its point estimate should be read with that in mind.

The baselines were not separately tuned: the configuration of Appendix G was selected on GVAE validation PR-AUC and transferred, and for the two discriminative models the three loss weights are inert and the stage-0 pre-train is skipped. The ablation bounds the size of that handicap – giving the GAT classifier its preferred latent dimension of 64 recovers +0.038 (s.e. 0.058) PR-AUC, which does not close a 0.12 gap. The GVAE is therefore not merely competitive on prediction; it is also the only model here that yields the structured latent space of Fig. 3 and the MC-dropout uncertainty the acquisition loop runs on.

## Appendix J Enrichment by Topology

The aggregate enrichment reported in Section 4 averages over eight device geometries whose positive base rates differ by nearly a factor of four. Table 7 separates them.

Every method enriches over its random control in every topology. For the active-learning strategy the factor ranges from $4.20 ×  \text{ too }8.35 × ;$ the GAT-classifier strategy behaves the same way qualitatively, with its lowest enrichment on 1×4 and its highest on a sparse grid (3×2, at 11.11×).

Two features of the table are worth stating. First, the base rate is set by the number of rows rather than by system size: single-row systems carry 0.044–0.078 positives per call, two-row systems 0.033–0.038, and three-row systems 0.020–0.022, with 1×4 and 2×2 differing by a factor of two at equal N. Second, enrichment is smallest where the base rate is already highest - 4.20× at 1×4 against 8.35× at 3×3 - so the method contributes most in the geometries where positives are rarest.

Table 7: Hit rate within each topology, pooled over three trajectories per method and over all cycles; rates are computed over each strategy’s own acquisitions. The random column is the random strategy’s hit rate on its own acquisitions, which differs slightly from the independent sample of Table 2. Budget share is the fraction of all acquisitions the active-learning loop placed in that topology; the normalized Shannon entropy of those shares is 0.948 against 1.000 for the uniform control, and GP-BO places 12.5% in each topology by construction. Bold marks the highest hit rate among the three search methods in each row. No per-cell uncertainty is quoted because the rates are pooled rather than averaged over trajectories.

<table><tr><td rowspan="2">Topology</td><td colspan="4">Hit rate</td><td colspan="3">Enrichment</td><td rowspan="2">AL budget</td></tr><tr><td>Random</td><td>EI</td><td>UCB</td><td>AL</td><td>EI</td><td>UCB</td><td>AL</td></tr><tr><td>1×2</td><td>0.044</td><td>0.060</td><td>0.097</td><td>0.309</td><td>1.35×</td><td>2.21×</td><td>6.99×</td><td>17.3%</td></tr><tr><td>1×3</td><td>0.064</td><td>0.294</td><td>0.414</td><td>0.335</td><td>4.63×</td><td>6.50×</td><td>5.26×</td><td>18.0%</td></tr><tr><td>1×4</td><td>0.078</td><td>0.434</td><td>0.397</td><td>0.327</td><td>5.57×</td><td>5.09×</td><td>4.20×</td><td>23.9%</td></tr><tr><td>2×2</td><td>0.038</td><td>0.133</td><td>0.097</td><td>0.273</td><td>3.51×</td><td>2.55×</td><td>7.19×</td><td>9.0%</td></tr><tr><td>2×3</td><td>0.033</td><td>0.203</td><td>0.216</td><td>0.256</td><td>6.15×</td><td>6.54×</td><td>7.75×</td><td>7.8%</td></tr><tr><td>3×2</td><td>0.022</td><td>0.110</td><td>0.068</td><td>0.175</td><td>4.94×</td><td>3.04×</td><td>7.89×</td><td>7.3%</td></tr><tr><td>2×4</td><td>0.037</td><td>0.168</td><td>0.161</td><td>0.192</td><td>4.56×</td><td>4.38×</td><td>5.22×</td><td>10.5%</td></tr><tr><td>3×3</td><td>0.020</td><td>0.059</td><td>0.086</td><td>0.171</td><td>2.91×</td><td>4.23×</td><td>8.35×</td><td>6.3%</td></tr></table>

The comparison with GP-BO is sharper per topology than in aggregate. The uncertainty-driven strategy has the higher hit rate in seven of the eight topologies against EI and six of eight against UCB; the exceptions are the longest chains, 1×4 for both acquisitions and 1×3 for UCB, which are also the two richest topologies. In the five geometries with more than one row the active-learning rate exceeds the Gaussian-process rate by factors of 1.1 to 2.9, and it does so while placing a smaller share of its budget there, 6.3-10.5% against the baseline’s uniform 12.5%. The Gaussian-process profile is also far less even, from 1.35× on 1×2 to 6.54× on 2×3, where the active-learning strategy stays between 4.20× and 8.35× throughout.

The budget shares show the loop reallocating rather than sampling uniformly: it places 23.9% of its acquisitions in 1×4 and 6.3% in 3×3. That freedom is unavailable to a Gaussian process, which must divide its budget evenly because the input dimension changes with N. It does not, however, account for the aggregate gap: the loop spends more of its budget on 1×4 and still loses there, and less on the 2D grids and still wins by up to 2.9×.

## Appendix K Computational Resources

All experiments were conducted on a high-performance computing cluster. The hardware and software environment included:

• **Hardware:** A single node equipped with two **NVIDIA A100-SXM4 GPUs** with 40 GB VRAM each.

• **Software Stack:** The models were implemented in **Python 3.12** using **PyTorch** and **PyTorch Geometric**.

• **Model Complexity:** The GraphVAE architecture consists of **120,488 trainable parameters**, with an estimated model size of **0.48 MB**. Each AL cycle, which included the training of the model, took a median of 57 minutes.

• **Data Handling:** The pipeline processed a dataset of **40,000 graphs**, partitioned into a training set of **28,000 samples**, a validation set of **6,000 samples**, and an interpolation test set of **6,000 samples**.

• **Execution Environment:** Computational jobs were managed via the **SLURM** workload manager with auto-requeueing enabled to ensure job persistence across iterative Active Learning cycles.

## K.1 Oracle Cost and Scaling

To quantify the cost of the physics oracle, we measured the wall-clock time of a single master-equation evaluation as a function of system size (Table 8). Each value is a median over repeated serial calls on CPU, with 8 cores allocated via SLURM. The 3×4 entry is the median of eleven independent single-topology generation runs totalling 4,850 oracle calls (per-call range 70.2-81.3 s).

Table 8: Per-call wall-clock time of the master-equation oracle on CPU. N is the number of orbitals and $2 ^ { N }$ the dimension of the many-body Fock space; see the text for how each entry was measured.

| System | N | Fock dimension 2<sup>N</sup> | Median time per call |
| --- | --- | --- | --- |
| 1 × 2 | 2 | 4 | 0.77ms |
| 1 × 3 | 3 | 8 | 1.5ms |
| 2 × 2 | 4 | 16 | 3.5ms |
| 2 × 3 | 6 | 64 | 32ms |
| 3 × 3 | 9 | 512 | 0.65s |
| 3 × 4 | 12 | 4096 | 76s |

The per-call cost grows by a factor of roughly $1 \times 1 0 ^ { 5 }$ between $N = 2$ and $N = 1 2$ , and the growth steepens with system size. The steady state, i.e. the null space of the $2 ^ { N } \times 2 ^ { N }$ rate matrix, is obtained by a dense singular value decomposition whose cost scales as $( 2 ^ { N } ) ^ { 3 }$ ; this step dominates the cost of a call for the largest systems, while for smaller systems the remaining steps of the calculation take most of the time. This exponential growth is consistent with the scaling reported for related many-body transport calculations [9].

Extrapolating the asymptotic cubic scaling from the measured $N = 1 2$ value, a single evaluation would take approximately 10 minutes at $\tilde { N } = 1 3 ,$ 1.4 hours at $N = 1 4$ , and 3.6 days at $N = 1 6$ These are estimates rather than measurements, but they show that exhaustive or random screening of larger devices quickly becomes intractable. This is the regime that motivates a surrogate-guided search, in which the expensive oracle is queried only for the candidates selected by the active-learning loop.