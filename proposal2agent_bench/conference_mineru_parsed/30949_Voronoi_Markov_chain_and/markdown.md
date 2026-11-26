# Voronoi-Markov chain and spatial entropy for point pattern analysis

**James C. Mathews Jr.** Department of Medical Physics Memorial Sloan Kettering Cancer Center New York NY USA mathewj2@mskcc.org

**Aleksandr Petrov** DigITs AI/ML Solutions Memorial Sloan Kettering Cancer Center New York, NY, USA

**Francisco Couzo** DigITs AI/ML Solutions Memorial Sloan Kettering Cancer Center New York, NY, USA

**Avijit Chatterjee** DigITs AI/ML Solutions Memorial Sloan Kettering Cancer Center New York, NY, USA

**Saad Nadeem** Department of Medical Physics Memorial Sloan Kettering Cancer Center New York, NY USA nadeems@mskcc.org

## Abstract

In this paper, we revisit the concept of entropy in the spatial context with the aim of deriving computable and interpretable metrics for point pattern analysis in domains such as histopathology. We discuss stochastic point process assumptions like Poisson homogeneity and Simple Sequential Inhibition (SSI) and review established results for Voronoi and Delaunay tilings of point sets for their potential to provide null distributions for rigorous empirical hypothesis testing. We present (1) a novel “dense basin entropy” defined in terms of the Ord distribution supported on Voronoi basins, which is shown to be sensitive to clustering, and (2) a related Markov chain designed as a simplification or approximation of Brownian motion in the underlying planar domain. We investigate bounds on the dense basin entropy in the SSI regime and in empirical data, and show that the entropy rate and spectral gap of the Markov chain lead to sharp discrimination metrics. Finally, we demonstrate a generalization to multiple-set analysis via aggregation of one set over the Markov invariant measure for another. Simulations and experiments in histopathology show that our proposed metrics offer insights complementary to other instantiations of entropy in spatial analysis. The code can be found on our SMProfiler GitHub: [https://github.com/nadeemlab/SMProfiler](https://github.com/nadeemlab/SMProfiler).

## 1 Introduction

Quantifying and stratifying patterns in spatial point sets is a key component of data analysis in the empirical sciences, for example ecological field studies, geography, epidemiology, and a domain of particular interest in computer vision, histopathology (with segmented cells represented as point sets). Discriminating random from non-random patterns is especially important for discovery, but also difficult due to the open-ended nature of the problem.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">40th Conference on Neural Information Processing Systems (NeurIPS 2026).</span></small>

We aim to apply the concept of entropy, from the theory of codes and information transmission, to such point sets. It is reasonable to expect a form of entropy to help discriminate between random point sets and those exhibiting systematic patterns. This approach has the advantage that it does not require much prior knowledge of the kind of pattern, making it suitable for exploratory data analysis in data modalities thought to carry a lot of information that is not yet well-structured. To this end, reviewing previous work on spatial generalizations of entropy, we find that it calls for principled/adapted discretizations and that the Voronoi/Thiesson tiling of a given point set, and its dual, Delaunay triangulation, can be used to frame this construction.

In cell microscopy, there are several established metrics used for point pattern analysis, including spatial autocorrelation (Moran’s I and Geary’s C [24]), the Ripley statistics [1], and neighborhood enrichment scores [23]. Often an appropriate null or reference assumption is not explicit, or the distribution of the computed metrics under the null assumption is not established, and for this reason such metrics are usually limited to use within a supervised learning paradigm. In traditional statistics much effort is expended in the determination of rigorous null distributions, in order to make unsupervised learning successful.

We found that the literature on the Delaunay triangulation attributes under the Poisson point process assumption (homogeneity), going back to the 1970s, is quite comprehensive and offers a model example of a completely described null reference for empirical hypothesis testing. This enables unsupervised analysis for point patterns while making the case that the Poisson-Delaunay statistics should be used more widely for this reason.

As the spatial entropy and Delaunay statistics are defined in terms of aggregation of isolated local geometric structures, they do not assess interaction between elements or influence across multiple scales. To rectify this, we introduce the Voronoi-Markov chain as a generalization of our spatial entropy. We evaluate the various metrics in simulations intended to highlight the sensitivity to variations in point set density.

## 2 Related Work

The concept of entropy was applied extensively to spatial data analysis following the formalization and justification of entropy in coding theory [29]. The applications to settlement pattern analysis [17, 18] are early examples from 1967. Initial applications were focused on regular grids, a limitation highlighted by several follow up works [3]. Problems with entropy formulations based on space discretizations were frequently noted (e.g. [13, 4]), and differential entropy defined for continuous distributions in space has not enjoyed widespread acceptance and use, despite reasonable justification in [29] and the eventual availability of a rigorous estimator of differential entropy from samples [14].

In seeking to generalize ordinary discrete entropy to the spatial context, one approach is to retain the discrete categorical variable and augment samples with a spatial point set component, for the context of categorized point sets. This avoids the issue of defining differential entropy and leads to modifications of the normal formula in which terms or factors are added to account for intercategorical influence evinced by spatial arrangement. A recent review article [15] shows that the variety of such entropies is rich with untapped potential for applications, although a theory that clearly organizes them mathematically is not yet available. The main limitation of this approach is that it becomes trivial when the number of categories is small, so it is not informative for ordinary point pattern analysis (for one set) or multiple-set analysis with 2 or 3 sets.

By contrast, the original approach in the earlier applications was to replace the categorical variable with a location variable. The issue of differential entropy was again circumvented, by working directly with a discretized location. The first use of the Voronoi/Thiessen tilings for precisely this purpose was reported in 1970 by Chapman in an application to geography [6] (see also [32, p99]), using what we call the “uniform basin entropy”.

The Voronoi polygons of a point set $\{ v _ { i } \}$ are the regions consisting of points closest to one of the $v _ { i }$ rather than to any other. Due to its naturalness and non-triviality, this construction has a rich history of rediscovery, and the reader is referred to [21] for details regarding efficient algorithms, generalizations, and analytical results, with comprehensive references. The dual, Delaunay tiling, being a triangulation, is more amenable to precise analysis. The independent findings of Collins [7] and Miles [19] initiated a tradition of establishing rigorous analytical properties of random Delaunay triangles and eventually also Voronoi polygons (see [21] and [20]). These properties include precise formulas for the distribution of the angles of the Delaunay triangles, and several authors make the case for the use of these and other distributions for empirical hypothesis testing of specific point sets.

Following the works [34, 5], few studies have carried out this prescription in specific spatial data analysis applications, partly because the related body of literature narrowly predates the onset of the era of cheap computing in the 1990s and 2000s. By the time computational resources for analysis became readily available in parallel with large-scale data collections e.g. in the form of high-resolution rasterized imaging (histopathology/satellite imagery), the field had already started transitioning towards more brute-force data mining techniques and the antecedents of machine learning.

Against this backdrop, there is now renewed interest in theoretically justified techniques in the form of metrics that can be practically computed and meaningfully interpreted, e.g. the Squidpy Python library for computing spatial statistics in spatial -omics [23]. The Delaunay statistics seem to have been overlooked in recent research for this purpose, despite being well suited to it. A notable exception to the trend is the 2024 theoretical study of Edelsbrunner et al. [10] which generalizes the classical Delaunay statistics to Brillouin tessellations of order higher than 1.

In another direction, the idea to view a Voronoi tiling as a frame for a Markov process to simplify a continuous model also appears in [33, 12] in the context of molecular dynamics and rigorous estimation of chemical kinetics rates. These models are sophisticated and they make use of a Voronoi tiling not for an observed point set as in pattern analysis, but for a subset tuned in order to achieve optimal characteristics for stochastic modeling.

## 3 Methods

## 3.1 Entropy Formalism

**Entropy of a Discrete Distribution.** Ordinary entropy is defined for a finite set of probabilities $p _ { i } , \: i \: = \: 1 , . . . , N$ , with $\textstyle \sum p _ { i } \; = \; 1$ , as $H \; : = \; \widetilde { \sum p _ { i } } ( \widetilde { - \operatorname { l o g } p _ { i } } )$ . We default to the use of base e logarithms throughout, without much loss of generality, but base 2 is also commonly used. Setting $\bar { F ( x ) } : = x ( - \log x )$ , we find that $\begin{array} { r } { H = \sum F \widetilde { ( p _ { i } ) } } \end{array}$ is a sum of terms belonging to $[ 0 , \dot { e ^ { - 1 } } ]$ , as F is a concave positive function on [0, 1], differentiable to all orders on (0, 1], vanishing at 0 and 1, and with maximum value at $( e ^ { - 1 } , \dot { e ^ { - 1 } } )$ . For concreteness, some basic properties are listed below.

**Proposition 1.** Fix the positive integer N and consider H as a function on the simplex $\Delta ^ { N - 1 } =$ $\{ \bar { ( p _ { i } ) | } \textstyle \sum p _ { i } = 1 ,   0 \leq \bar { p _ { i } } \leq 1 \}$

1. $H \in [ 0 , \log N ] .$

2. H attains the maximum value, log N, for the uniform distribution $p _ { i } = 1 / N .$

3. The uniform distribution is the only stationary point for H on the interior of $\Delta ^ { N - 1 }$

4. H takes the value log(d + 1) at the midpoint/centroid of each d-dimensional facet $\Delta ^ { d }$ of $\Delta ^ { N - 1 }$

Proof. (1), (2): See [26, Theorem 1.4 p11], [9, p3], [29, p11]. (3): The method of Lagrange multipliers for constraint $1 - \textstyle \sum p _ { i } = 0$ shows that at a stationary point for H, all $F ^ { \prime } ( p _ { i } )$ are equal. $\bar{F^{\prime}(x)} = -(1 + \log x)$ is monotonic bijective on (0, 1), so all $p _ { i }$ must be equal. (4): This follows from the consistency of the expression of H for given N with the expression for smaller N values as some $p _ { i }$ decrease to zero.

**Justification of Discrete Entropy.** The significance of H is due in large part to its interpretation, in the context of long sequences of characters drawn from a set of N symbols occurring with frequencies consistent with $p _ { i }$ , as the average number of information units (i.e. bits in the base 2 case) needed per character to represent the sequences with a variable length code ([9, Theorem 1.1 p3], [29, Theorem 3 p13]). Thus a message stream exhibiting the distribution $p _ { i }$ may be said to produce information at the rate H bits per character.

Ellerman recently introduced a formulation of information theory emphasizing the distinctions made by a partition rather than the probability of membership in a set [11]. One of this theory’s contributions is the logical entropy, which is defined similarly to the formula for H above but with the function $F$ replaced by $F _ { l } ( x ) = x ( 1 - x )$ Ellerman shows that the logical entropy has a number of favorable properties and in what follows we will attempt to consider both Shannon and logical entropy whenever entropy is invoked.

**The Issue of Continuous/Differential Entropy and Discretization.** For any application to a spatial context, it is natural to attempt to promote the discrete domain to a location parameter, which therefore has a continuous character, whether in its full three-dimensionality or in simplifications to one or two dimensions. We focus on two dimensions, for intended applications to histopathology.

For a continuous probability distribution given by a density $p ( x , y ) d x   d y$ on a domain $D \subset \mathbb { R } ^ { 2 }$ , the differential entropy can be defined with respect to a reference density $q ( x , y ) d x   d y { : }$

$$
H _ { D E } : = \int _ { D } p ( x , y ) \left( - \operatorname { l o g } ( p ( x , y ) / q ( x , y ) ) \right) d x \mathop { d y }\tag{1}
$$

In the literature there are claims that differential entropy, as traditionally defined in [29] with $q ( x , y )$ constant, is an inadequate generalization of ordinary discrete entropy. For example Jaynes $[ 1 3 , \widehat { \mathrm { p } 2 0 1 } ]$ claims that Shannon’s differential entropy was defined “without calculating”. But from [29, p37] it seems that Shannon was well aware of the effect of coordinate transformation and the implicit dependence on a reference volume form. Although it is not as rigorous as [29, Theorem 3]), in [29, $\mathrm { p } ^ { 3 8 } ]$ we find a statement analogous to Theorem 3 which if true substantially justifies this concept of differential entropy. Jaynes’ proposed variant is essentially the same except for the explicit attention on the reference measure. The real criticism seems directed at the failure of $H _ { D E }$ to be expressible in a natural way as a limit of ordinary discrete entropies (for one example of such criticism, see [4, p4]).

We suggest that this is simply a fact about H and $H _ { D E }$ and not a defect. In fact, we can use this “defect” to our advantage by considering finite expressions of H which are putative “approximations" of $H _ { D E }$ as recording non-trivial features of the approximation scheme or triangular mesh rather than merely approaching $H _ { D E }$ in some limit. That is, $\tilde { H } = H ( m , p )$ is a function of the mesh m, which can be used to study m itself.

To clarify this situation, contrast it with integration. There are a wide variety of discretization schemes $R = R ( m _ { \varepsilon } )$ for Riemann sum approximations of integrals that all result in the same value as the mesh size parameter ε limits to $0 ,$ the integral. Consequently Riemann sums are not used to distinguish or study partitions of the interval [0, 1], for example. But the various partitions of the uniform interval [0, 1] into N parts results in every possible finite distribution $( p _ { 1 } , . . . , p _ { N } )$ , and hence results in every possible entropy value, and so we do not expect “independence of mesh” for entropy, and differential entropy should be conceptually differentiated from finite entropy expressions.

In section 3.2, we argue that a continuous distribution assumption is often incorrect for point pattern analysis, thus we will not need recourse to continuous distributions.

**Basins, Voronoi/Thiessen Polygons, Delaunay Triangles.** In the direction of attending to the mesh itself, we consider the Voronoi polygon division associated to a given point set $\{ v _ { i } \in \mathbb { R } ^ { 2 } \}$ in the plane. Invoking a dynamical interpretation, we call these basins, as in basins of attraction to a central point. For the computation of the Voronoi tiling and Delaunay triangulation we use the scipy Python library [35] as an interface to QHull [2].

**Uniform Basin and Dense Basin Distributions and Their Entropy.** In our initial investigation, we sought to use the basin tiling as a density estimator for a hypothetical continuous distribution from which sample sets are drawn in applications like digital histopathology of biological cell sets. The goal was to compute the differential entropy from samples in a manner distinct from Kozachenko and Leonenko’s graph-based approach [14] by relying more on local geometry. This would be in line with the Voronoi density estimators presented in [25] and [16].

Our previous remark about entropy of partitions of the uniform interval [0, 1] suggests that a simpler construction may be worthwhile: a Voronoi-cell-based discrete approximation of the uniform area distribution in the plane. This discrete distribution we call the uniform basin distribution: $p _ { i } ^ { \mathrm { u \bar { b } } } = A _ { i } / A$ where $A _ { i }$ is the area of basin i and $\begin{array} { r } { A   =   \sum _ { i } A _ { i } } \end{array}$ (all inifinite regions omitted). This distribution approximates the symbol distribution of the discrete process which is induced by uniform Brownian motion (also known as the Wiener stochastic process) in the relevant planar domain by recording basin membership transitions in trajectories or realizations of the process. Despite the phenomenon we observed above in the the analogous 1-dimensional case, we found in preliminary simulations that $H _ { \mathrm { u b } }$ (the entropy of $p ^ { \mathrm { u b } } )$ is not a strong discriminator of non-randomness in planar point patterns. After all, the uniform distribution itself is not carrying any information about the point set, so the fact that $H _ { \mathrm { u b } }$ is not an effective discriminator is in a sense the expected result.

We found the dense basin entropy $H _ { \mathrm { d b } }$ to be more informative. It is defined as the entropy of the dense basin distribution: $p _ { i } ^ { \mathsf { d b } } = \widehat { ( 1 / A _ { i } ) / Z } ,$ , where $\textstyle Z = \sum _ { i } 1 / A _ { i }$ . This distribution, consisting of “dense basins”, with 1 point per basin but spread out over its area, can be regarded as a discretization of a hypothetical continuous density of which the given point set is a sample. This is the same as the distribution used by Ord [22] to estimate the Poisson process density λ.

## 3.2 Random Point Processes and Testing for Patterns

**Poisson Process and Alternative Null References.** The Poisson point process is the formal model in stochastic process theory which describes point sets in which each point is drawn independently of the others with respect to the standard uniform measure, idealized over the whole infinite plane. The Poisson process and finite area variants are often the implicit default hypothetical reference model for point pattern analysis.

However, there are a number of problems with applying this concept to real empirical data. One issue is “the validity and meaning of treating an observed population as though it is a sample from a hypothetical population”, as mentioned in prior work [31]. This is indeed problematic for cell microscopy and numerous other application domains, where there is often no concept of drawing ever more samples in a given study area because the population is finite and the study is already exhaustive; to this end, Upton and Fingleton aptly remark that “Great imagination has gone into turning what appears to be a population into a sample” [32, p325]. Indeed the reason for finiteness in such cases is often because the points are simplified, extent-free idealizations of the location of objects which in reality possess a definite extent. This causes the point sets to exhibit systematic location-based exclusion or repulsion that is inconsistent with the Poisson process model. Several prior studies have made similar observations (e.g. “minimum interpoint distance” constraint in [21, p405], the “hard discs model” of [34, p182]). The model known as Simple Sequential Inhibition (SSI) assumes a minimum interpoint distance and fixed number of points.

Intuitively, when point set sizes and expected object diameters are small enough relative to study area, alternative null reference models with either finiteness constraints or exhibiting local-exclusion dependence may be expected to approximate closely to the Poisson regime, and this is confirmed in simulations by Vincent and Haworth [34, p. 184]. Nevertheless investigators should take steps to mitigate problems of interpretation in cases (not at all rare) where the Poisson regime is not in effect. The classical results for Delaunay triangle statistics under the Poisson assumption are reviewed in Appendix A.

**Lower bounds on** $H _ { \mathbf { d b } }$ . A clear lower bound for the dense basin entropy was observed in experiments evaluating this entropy on cell sets from histopathology datasets. Knowing that such point sets exhibit local exclusion as in the SSI assumption, with minimum interpoint distance owing to known sizes for biological cells, we hypothesized that this entropy is bounded below in terms of the minimum distance and the number of points. We proved a lower bound which appears to be relatively weak. We also found that an alternative heuristic largely exhibits the behavior observed in empirical experiments.

Let $r > 0$ and set $a : = \pi r ^ { 2 }$ , the area of a disc with radius r. Let $V _ { a }$ be the set of configurations $\{ v _ { i } \}$ in the plane with N finite Voronoi cells such that $| v _ { i } - v _ { j } | > 2 i$ r for all $i , j . ~ A _ { i }$ is the area of Voronoi cell containing $v _ { i } ,$ so we have $A _ { i } > a$ . Consider $\begin{array} { r } { \dot { A } : = \sum _ { i = 1 } ^ { i = N } A _ { i } } \end{array}$ as a function on $V _ { a }$ . Let $p _ { i } : = ( 1 / A _ { i } ) / Z$ be the Ord distribution. Recall that $F ( x ) : = x \cdot { \overline { { ( - \log x ) } } }$

**Proposition 2.** Assume $N > 2 .$ . Let $\begin{array} { r } { c : = \left( \frac { a } { A } \right) ^ { N } ( N - 1 ) ! } \end{array}$

1. $p _ { i } > c$ for all i.

2. On $V _ { a }$ the dense basin entropy satisfies $H _ { \operatorname { d b } } \geq N \cdot F _ { \operatorname* { m i n } } ,$ where

$$
F _ { \operatorname* { m i n } } : = \operatorname* { m i n } \left\{ F ( c ) , F ( 1 - ( N - 1 ) c ) \right\}
$$

Proof. (1)

$$
\frac { 1 } { Z } = \frac { 1 } { \sum 1 / A _ { i } } = \frac { \prod _ { i } A _ { i } } { \sum _ { i } \prod _ { j \neq i } A _ { j } } = : \frac { P } { Q }
$$

$P > a ^ { N }$ because $A _ { i } > a . \; Q$ is a sum of terms in the expansion of $A ^ { N - 1 } = ( A _ { 1 } + \cdots + A _ { N } ) ^ { N - 1 }$ Each contributing term occurs $( N - 1 )$ ! times due to reordering, so $Q   <   ( 1 / ( N - 1 ) ! ) \acute { A } ^ { N - 1 }$ Together with $1 / \bar { A } _ { i } > 1 / A$ , we have

$$
p _ { i } = ( 1 / A _ { i } ) / Z = ( 1 / A _ { i } ) \cdot P \cdot Q ^ { - 1 } > \frac { 1 } { A } \cdot a ^ { N } \cdot ( N - 1 ) ! \frac { 1 } { A ^ { N - 1 } } = c .
$$

(2) Now since $p _ { i } > c$ for all $i ,$ we also have $\textstyle p _ { i } = 1 - \sum _ { j \neq i } p _ { j } < 1 - ( N - 1 ) c . ~ F ( x )$ is a concave function and when restricted to $[ c , 1 - ( N - 1 ) c ]$ its minimum is $F _ { \mathrm { m i n } }$ as defined above. Thus $H _ { \mathsf { d b } } = \textstyle \sum _ { i = 1 } ^ { i = N } F ( p _ { i } ) > N \cdot F _ { \mathsf { m i n } } . \; \Box$

The bound obtained by the simpler argument below is a close match to the empirical observation, although it is only a heuristic local bound, holding for the idealized dense basin distribution of greatest concentration at one point.

**Proposition 3.** Let $A _ { i } > 0 \mathit { f o r } \: i = 1 , . . . , N$ satisfy $A _ { i } \geq a > 0 .$ Let $\begin{array} { r } { A = \sum _ { i } A _ { i } } \end{array}$ . Let $p _ { i } = ( 1 / A _ { i } ) / Z _ { \star }$ where $\textstyle Z = \sum _ { i } 1 / A _ { i }$ . Under these conditions the value p¯ of p for which $p _ { 1 }$ is as large as possible and $p _ { i \neq 1 }$ are all equal is:

$$
\begin{array} { c c c } { \bar { p } _ { 1 } = ( 1 / a ) / Z } & { } & { \bar { p } _ { i \neq 1 } = \frac { N - 1 } { A - a } \cdot \frac { 1 } { Z } \qquad Z = \frac { 1 } { a } + \left( \frac { N - 1 } { A - a } \right) ( N - 1 ) } \\ \end{array}
$$

For this $\bar{p};$

$$
H ( \bar { p } ) = F ( \bar { p } _ { 1 } ) + ( N - 1 ) F ( \bar { p } _ { i \neq 1 } )
$$

Proof. The formula for $\bar { p } _ { 1 }$ is directly due to $A _ { 1 } \geq a$ . Then $\textstyle \sum _ { i } { \bar { p } } _ { i } = 1$ implies the formula for $\bar { p } _ { i \neq 1 }$ □

Note that Proposition 3 does not claim that p¯ is achievable as a dense basin distribution for an actual Voronoi tiling, and it also does not claim that realized values of $H _ { \mathrm { d b } }$ must satisfy $H _ { \mathrm { d b } } > H ( \bar { p } )$ , even though this was often observed.

## 3.3 Voronoi-Markov Process

**Transition Probabilities, Entropy Rate, and Spectral Gap.** The dense basin entropy as well as the Delaunay statistics have the deficiency that they only capture spatial information by means of the attribute distribution for the individual basin polygons. In principle the same distribution could be possible for very different arrangements. In particular, neighbor connectivity of basins is not used.

We therefore propose a finite Markov chain adapted to the basin structure making direct use of neighbor connectivity. By modeling this chain loosely on a Brownian motion-like stochastic process on the underlying plane, it also has the advantage that a successful analysis with this model may be interpretable in the mechanistic/dynamical terms of the given application domain, e.g. objects traversing the domain visiting the basins.

For the set of states we use the given planar point set, $\{ v _ { i } \}$ . For fixed i, the transition probabilities $p _ { i j }$ to the various j are chosen to be proportional to the area “near i but between i and $\overline { { j } } ^ { \flat \flat }$ when the basins of i and $j$ share an edge (known as a ridge in scipy) of length r. We take this area to be the triangle spanned by $v _ { i }$ and the segment of length r. If u is the distance $| v _ { i } - v _ { j } |$ , then this triangle has area $r u / 4 ,$ , because the ridge is perpendicular to the segment joining $v _ { i }$ and $v _ { j }$ (see Figure 2a). Finally, as an optional regularization, we choose a constant reference area a, considered perhaps as a disc surrounding $v _ { i }$ , and allow transition probability from i to i proportional to a. In our simulations we suppress hyperparameters by setting $a \approx 0$

By proportional we just mean that the rows $p _ { i j }$ are normalized to have sum 1, making it a rightstochastic matrix. That is, more explicitly we define the Voronoi-Markov chain by:

$$
p _ { i j } ^ { V M } =  \begin{cases} { \frac { 1 } { 4 } r u / z _ { i } } & { v _ { i } , v _ { j } \; \mathsf { a r e } \; \mathsf { n e i g h b o r s } , \: | v _ { i } - v _ { j } | = u , \: \mathsf { b o u n d a r y } \: \mathsf { s e g m e n t } \: r } \\ { a / z _ { i } } & { i = j } \\ \end{cases}\tag{2}
$$

where $\begin{array} { r } { z _ { i } = a + \sum _ { \mathrm { n e i g h b o r s } \; j } \frac { r u } { 4 } } \end{array}$ . For a typical basin i, not adjacent to infinite cells, all of the area $A _ { i }$ within the basin will appear in the sum, which is $z _ { i } = A _ { i } + a$ in this case. Thus along the diagonal, $p _ { i i } = a / ( A _ { i } + a )$ is not constant (as it might appear from our pre-normalized definition invoking a) but instead is very similar to the dense basin distribution.

This choice of Markov process can be understood as a finite-support process approximately induced by planar Brownian motion, or the Wiener process. Brownian motion is associated with the uniform distribution (the result of diffusion), and the idea is that the frequency of boundary-crossing events should be proportional to the mass of particles which may reach the given boundary segment.

In simulations we found that the invariant measure $\mu$ of $p ^ { V M }$ tends to behave as the opposite of the point set density (see Figure $2 ) ,$ so $1 / \mu _ { i }$ plays the role of the point density. We also considered a more complicated variant of $p ^ { \hat { V } M }$ in which transition probability is increased up-gradient for the point density, in order to achieve consistency between the invariant measure and the desired density. But the simpler model defined above seems adequate, provided that it is suitably interpreted.

Note that the passage from the Wiener process to a discrete process by associating trajectories to their nearest neighbor basin centers would not result in a process with the Markov property, i.e. memorylessness, as trajectories meeting a given polygonal edge are nearer to some edges than to others in the new basin. That is, the probability of transit to another basin does not depend only on being located within a given basin, but also on where it entered. Therefore the Voronoi-Markov chain can only be an approximation of such an induced process.

There is associated to any finite Markov chain its entropy rate (see [8, p77]), as well as its spectral gap. The spectral gap is the difference between the first two eigenvalues, ordered by modulus. Since 1 is always an eigenvalue (for the invariant measure), and indeed 1 is the largest-modulus eigenvalue, the spectral gap is (the absolute value of one minus) the next-largest eigenvalue $\lambda _ { 2 }$ . $\lambda _ { 2 }$ is an important characteristic that can be shown to control the rate of convergence of trajectories’ distribution to the invariant measure. The spectral gap is important in a number of mathematical and physical fields.

**Invariant Measure For Two-Set Comparison.** The Voronoi-Markov construction provides a mechanism for comparison of two point sets $\{ v _ { i } ^ { 1 } \}$ and $\{ v _ { j } ^ { 2 } \}$ , which is useful for point set pair pattern analysis. The Voronoi-Markov construction is made for the $v _ { i } ^ { 1 }$ , and the points $v _ { j } ^ { 2 }$ are assigned to the $v ^ { 1 }$ basins in which they are contained, resulting in a frequency distribution $\nu _ { i } .$ If $\mu _ { i }$ denotes the Markov chain invariant measure for points i of the first set, define the VM concordance: $1 / \textstyle \sum _ { i } \mu _ { i } \nu _ { i }$ . This measures the degree to which the points of the second set are present along the highest-probability areas for trajectories of the Markov chain, and so it may be regarded as an assessment of whether or not the points of the second set might be a snapshot of dynamics that are a match for the predictions of the Markov chain. Following our remark about the $\dot { p } ^ { V M }$ invariant measure, we also assess the inverted VM concordance: $\textstyle \sum _ { i } { \bar { \nu _ { i } } } / \mu _ { i }$

**3-point model.** The simplest non-trivial case of the Voronoi-Markov chain has 3 states and 3 basin generating points, provided we make a minor modification to the construction. This case will never be directly useful for applications, but it may provide hints about the mathematical character of the general case, and it has the virtue of tractability (see Appendix B).

## 4 Results

**Concentrated Disc Model Simulation.** To demonstrate the ability of the dense basin entropy, Voronoi-Markov quantities, and the Delaunay shape statistics to discern patterns in random point sets, we use a concentrated disc model. In this model the standard uniform distribution on the unit disc in the plane is altered by the radial transformation $r \mapsto r \cdot r ^ { q }$ , where r is the distance from the origin and $q > 0$ is a concentration parameter. When $q = 0$ no alteration is made, and larger q increases the density in the vicinity of the origin. A number of random samples of $N$ points are drawn for various $N$ . Examples of the point sets used are shown in Figure 1a. The average value of each metric over 100 repetitions of each case is plotted in Figure 1b.

The normalized dense basin entropy $H _ { \mathrm { d b } } / \log _ { 2 }$ N detects concentration well, roughly halving between $q = 0$ and $q = 2$ , with greater efficacy for larger $N .$ . The (scaled) Voronoi-Markov spectral gap exhibits a sharp sigmoid-like cutoff at a non-trivial concentration around $q = 1$ , especially for larger N. Its entropy rate shows a more stable, linear response to $q .$ The Delaunay (general) angles and the Delaunay minimum angles tested in distribution against the null distribution shows a clear trend towards significant $p -$ values with increasing $q ,$ albeit with apparent noise.

**Concentrated Disc Model, Two-Set Comparison.** The Voronoi-Markov invariant measure is used for pattern alignment detection in a two-set model. Both point sets are drawn from the concentrated disc but with the second set offset to the right by an amount d. Figure 2b shows heatmaps of the VM concordance and inverted VM concordance metrics for various concentrations and offsets. For a given concentration, one hopes to detect small offsets as a signal of concordance between the point sets, with finer detection needed for higher concentrations.

Surprisingly both metrics are effective detectors, though in qualitatively different ways. They exhibit respectively high sensitivity versus high specificity. Without concentration, i.e. for $q = 0 ,$ , the point sets are uniform and there is a priori no basis for detection of the offset displacement between them, so these two metrics represent the two extremes for assignment in the ambiguous cases.

The VM concordance is broadly effective when $q > 2$ , predicting concordance with perhaps some false positives for relatively larger offsets. For $q < 2$ the metric is uniformly high, so it is uninformative for low concentration scenarios. The inverted concordance metric has much sharper response, detecting concordance only for very small offsets when q is high enough (also around $q = 2 )$ , with a very low chance of false positives.

**Evaluating spatial entropies and other metrics on lung cancer and bone marrow cell set patterns.** The proposed spatial entropies, the Voronoi-Markov-chain-derived quantities, and the Delaunay angle statistics were computed on cell subsets in the 536 lung cancer samples of Sorin et al. [30], and the 30 bone marrow samples of Sarachakov et al. [28]. The empirical investigation of these non-trivial point patterns shows that each of the metrics offers independent information. Their distribution is plotted in Figure 2c.

Across 20 cases, in the 5 cases achieving t-test $p \cdot$ value less than 0.10 the metrics appearing were the VM spectral gap σ, Delaunay $\alpha _ { m i n }$ test $p ,$ and $H _ { \mathrm { d b } }$ . The same metrics appear with respect to achievement of AUC values greater than $0 . 6 5$ . Top performers in the best cases were the spectral gap $( \mathrm { A U C { = } 0 . 9 6 , \it p = 9 \cdot 1 0 ^ { - 4 } } )$ , dense basin entropy $( \mathrm { A U C { = } 0 . 9 5 , } ~ p = 0 . 0 5 )$ , and Delaunay $\alpha _ { m i n }$ $( \mathrm { A U C { = } 0 . 9 3 } , p = 3 \cdot 1 0 ^ { - 3 } )$ . The uniform basin entropy never achieved AUC more than 0.64 or $p$ less than 0.29.

## 5 Limitations and Future Work

Entropy can be formulated in the spatial context and effectively applied to spatial point pattern detection and stratification by relying on the Voronoi discretization of the spatial domain that is adapted to observed point sets. A promotion of the construction to a Markov chain accounting for additional local geometry, in the basin adjacency structure, also yields effective discrimination metrics, especially the spectral gap. These measures compare favorably with classical Poisson-Delaunay statistics based on analytical null distributions.

However, we have argued in favor of null references, and the new metrics promoted here (the dense basin entropy, Voronoi-Markov entropy rate and spectral gap) would be much more useful in practical applications if their distribution were established precisely under the conditions of realistic null point process models. Further empirical studies are also needed to evaluate the real utility of the proposed metrics in detecting signal and stratifying patterns in a variety of datasets. There may also be viable alternative definitions of the Voronoi-Markov chain, especially if closer alignment with Brownian motion is desired. The computation of the VM spectral gap requires eigenanalysis for a square $N \times N$ matrix for N points, but since this matrix is sparse, practical computational efficiency beyond N ≈ 1000 will be possible using an implementation that is effective in the sparse regime.

Preliminary investigation (see Appendix C) of the second and third eigenfunctions for the Voronoi-Markov chain suggest that they are analogous to the principal components in Principal Component Analysis (PCA), or to the low-frequency modes in harmonic analysis. Indeed, this Markov chain is closely related to an edge-weighted Delaunay graph, and a possible relation with the graph Laplacian should be explored, especially if a construction can be found which shows that making use of the 2-dimensional cells may provide a strictly richer structure than the 1-dimensional graph.

![](images/page_8_image_0.jpg)

(a) Voronoi cell structures for $N$ points drawn from the concentrated disc, the unit disc with the uniform distribution transformed by $( x , y ) \mapsto ( x , y )   \cdot   r ^ { q }$ , where $r   =   | ( x , y )$ . Since $r ^ { q } \leq 1$ for $q \; > \; 0 ,$ density is concentrated near the origin as q increases. The dense basin entropy $H _ { d b }$ is shown for each case.

(b) The dense basin entropy, Voronoi-Markov entropy rate and its spectral gap, with normalized variants, and Delaunay angle and minimum angle distribution goodness-of-fit test p-values, for points sets drawn from the concentrated disc. 100 point sets of size $N$ were drawn for each value of the concentration parameter $q ,$ and the plots show the average value of each metric.

Figure 1: The concentrated disc model for various degrees of concentration $q ,$ evaluated with the dense basin entropy, metrics derived from the Voronoi-Markov chain, and Delaunay triangulation angle statistics.

![](images/page_9_image_0.jpg)

(a) Illustration of the definition of the transition probabilities for the Voronoi-Markov chain. Transit frequency from i to j is proportional to the triangular area bounded by transition segment r and the central vertex vi. δ is a reference length related to reference area a by $a = \pi \delta ^ { 2 }$

![](images/page_9_image_2.jpg)

(b) Two concentrated-disc point sets, offset by an amount d, are evaluated with the VM concordance and <sup>inverted</sup> concordance metrics (represented in orange) derived from the invariant measure $\mu$ of the Voronoi-Markov chain of the first set, and the nearest-neighbor assignment binned distribution ν for the second set. $\mu$ (above) and $1 / \mu$ (below) are shown in green, and the points of the set forming ν are marked red.

![](images/page_9_chart_4.jpg)

(c) The proposed spatial entropies and other metrics were evaluated on certain cell phenotype subsets in the lung cancer samples of Sorin et al. [30] and the bone marrows of Sarachakov et al. [28]. Lung cancer cohorts were downsampled to 50 samples for legibility. Shown are the KDE plots on the diagonal, and the joint distribution of each pair of metrics. The number $\dot { N }$ of cells is also included, for comparison as a potential confounder. Only normalized variants of the metrics are used (and the logarithm applied to the Delaunay test $p$ values). Most metrics are generally independent of $N ,$ except for the dense basin entropy, which exhibits a lower bound. The heuristic lower bound of Proposition 3 is shown in dashed red with parameter $A / a = 5 0 0 0 0$ The Markov entropy rate and spectral gap show clear correlation. Several of the joint distribution plots indicate strong independence, meaning that they measure different aspects, which is somewhat surprising given that each of the included metrics was a reasonable predictor of concentration in the concentrated disc model. The spectral gap appears to be effective at discriminating proerythroblast cell sets between young and old bone marrows.

Figure 2: The Voronoi-Markov chain definition, two-set joint analysis, and metrics evaluated and compared for lung cancer and bone marrow histopathology cell sets.

## Acknowledgements and disclosures

This project was supported by NIH R37CA295658, MSK Technology Development Fund, and MSK Cancer Center Support Grant/Core Grant (P30 CA008748). The authors have no competing or financial interests to disclose.

## References

[1] Adrian Baddeley, Ege Rubak, Rolf Turner, et al. Spatial point patterns: methodology and applications with R. Vol. 1. CRC press Boca Raton, 2016.

[2] C Bradford Barber, David P Dobkin, and Hannu Huhdanpaa. “The quickhull algorithm for convex hulls”. In: ACM Transactions on Mathematical Software (TOMS) 22.4 (1996), pp. 469–483.

[3] Michael Batty. “Entropy and spatial geometry”. In: Area (1972), pp. 230–236.

[4] Michael Batty. “Spatial entropy”. In: Geographical analysis 6.1 (1974), pp. 1–31.

[5] BN Boots. “Using angular properties of Delaunay triangles to evaluate point patterns”. In: Geographical Analysis 18.3 (1986), pp. 252–259.

[6] GP Chapman. “The application of information theory to the analysis of population distributions in space”. In: Economic Geography 46.sup1 (1970), pp. 317–331.

[7] R Collins. “A geometrical sum rule for two-dimensional fluid correlation functions”. In: Journal of Physics C: Solid State Physics 1.6 (1968), pp. 1461–1471.

[8] Thomas M Cover. Elements of information theory, 2nd edition. John Wiley & Sons, 2012.

[9] Imre Csiszár and János Körner. Information theory: coding theorems for discrete memoryless systems. Cambridge University Press, 2011.

[10] Herbert Edelsbrunner et al. “On angles in higher order brillouin tessellations and related tilings in the plane”. In: Discrete & Computational Geometry 72.1 (2024), pp. 29–48.

[11] David Ellerman. New foundations for information theory: logical entropy and Shannon entropy. Springer Nature, 2021.

[12] Benjamin R Jagger, Anupam A Ojha, and Rommie E Amaro. “Predicting ligand binding kinetics using a Markovian milestoning with Voronoi tessellations multiscale approach”. In: Journal of Chemical Theory and Computation 16.8 (2020), pp. 5348–5357.

[13] Edwin T Jaynes. “Information theory and statistical mechanics”. In: Physical review 106.4 (1957), p. 620.

[14] LF Kozachenko and NN Leonenko. “Sample Estimate of the Entropy of a Random Vector”. In: Probl. Peredachi Inf 23.2 (1987), pp. 9–16.

[15] Xiao Li, Xuehan Ren, and Raghavan Venugopal. “Entropy measures for quantifying complexity in digital pathology and spatial omics”. In: Iscience 28.6 (2025).

[16] Giovanni Luca Marchetti et al. “An efficient and continuous Voronoi density estimator”. In: International Conference on Artificial Intelligence and Statistics. PMLR. 2023, pp. 4732–4744.

[17] Yu V Medvedkov. “The concept of entropy in settlement pattern analysis”. In: Papers of the Regional Science Association. Vol. 18. 1. Springer. 1967, pp. 165–168.

[18] Yuriy V Medvedkov. “The regular component in settlement patterns as shown on a map”. In: Soviet Geography 8.3 (1967), pp. 150–168.

[19] Roger E Miles. “On the homogeneous planar Poisson point process”. In: Mathematical Biosciences 6 (1970), pp. 85–127.

[20] Jesper Møller. “A review on probabilistic models and results for Voronoi tesselations”. In: Voronoi’s impact on modern science, Book 1 (1998).

[21] A Okabe et al. “Spatial Tessellations: Concepts and Applications of Voronoi Diagrams”. In: (1999).

[22] K Ord. “How many trees in a forest?[estimation of number per unit area].” In: Mathematical Scientist 3 (1978).

[23] Giovanni Palla et al. “Squidpy: a scalable framework for spatial omics analysis”. In: Nature methods 19.2 (2022), pp. 171–178.

[24] Edzer Pebesma and Roger Bivand. Spatial data science: with applications in R. Chapman and Hall/CRC, 2023.

[25] Vladislav Polianskii et al. “Voronoi density estimator for high-dimensional data: Computation, compactification and convergence”. In: Uncertainty in Artificial Intelligence. PMLR. 2022, pp. 1644–1653.

[26] Yury Polyanskiy and Yihong Wu. Information theory: From coding to learning. Cambridge university press, 2025.

[27] Madan L Puri, KV Mardia, and R Edwards. Analysis of Central Place Theory. Tech. rep. 1978.

[28] Aleksandr Sarachakov et al. “Spatial mapping of human hematopoiesis at single-cell resolution reveals aging-associated topographic remodeling”. In: Blood 142.26 (2023), pp. 2282–2295.

[29] Claude E Shannon. “A mathematical theory of communication”. In: The Bell system technical journal 27.3 (1948), pp. 379–423.

[30] Mark Sorin et al. “Single-cell spatial landscapes of the lung tumour immune microenvironment”. In: Nature 614.7948 (2023), pp. 548–554.

[31] MA Summerfield. “Populations, samples and statistical inference in geography”. In: The Professional Geographer 35.2 (1983), pp. 143–149.

[32] Graham Upton and Bernard Fingleton. Spatial data analysis by example. Volume 1: Point pattern and quantitative data. 1985.

[33] Eric Vanden-Eijnden and Maddalena Venturoli. “Markovian milestoning with Voronoi tessellations”. In: The Journal of chemical physics 130.19 (2009).

[34] Peter J Vincent and Jean Haworth. “A theoretical note on spatial pattern of discs and properties of simplicial graph”. In: Forest Science 28.1 (1982), pp. 181–186.

[35] Pauli Virtanen et al. “SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python”. In: Nature Methods 17 (2020), pp. 261–272. DOI: [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).

## NeurIPS Paper Checklist

## 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The main claims concern a formalization of spatial entropy, a use for a specific Markov chain for point pattern analysis, and their basic properties in theory and in practice, as described in the abstract.

Guidelines:

• The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.

• The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.

• The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

• It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: See Section 5 “Limitations and Future Work”.

Guidelines:

• The answer [N/A] means that the paper has no limitation while the answer [No] means that the paper has limitations, but those are not discussed in the paper.

• The authors are encouraged to create a separate “Limitations” section in their paper.

• The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.

• The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.

• The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.

• The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.

• If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.

• While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

## 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [Yes]

Justification: We have included several precise Propositions and their proofs. To our knowledge the proofs are correct.

Guidelines:

• The answer [N/A] means that the paper does not include theoretical results.

• All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

• All assumptions should be clearly stated or referenced in the statement of any theorems.

• The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

• Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

• Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes]

Justification: Due to the nature of the computational experiments, the formulas presented in the article and the references to publicly-available datasets provide sufficient information for reproduction of the experiments. To improve reproducibility further, we have included a Python implementation of the new proposed metrics as well as the reference metrics.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• If the paper includes experiments, a [No] answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.

• If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.

Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.

• While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

(a) If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

(b) If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

(c) If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

(d) We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

## 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

Answer: [Yes]

Justification: We have included the main code and references to the publicly-available datasets.

Guidelines:

• The answer [N/A] means that paper does not include experiments requiring code.

• Please see the NeurIPS code and data submission guidelines ([https://neurips.cc/public/guides/CodeSubmissionPolicy](https://neurips.cc/public/guides/CodeSubmissionPolicy)) for more details.

• While we encourage the release of code and data, we understand that this might not be possible, so [No] is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark).

• The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines ([https://neurips.cc/public/guides/CodeSubmissionPolicy](https://neurips.cc/public/guides/CodeSubmissionPolicy)) for more details.

• The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc.

• The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why.

• At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable).

• Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted.

## 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results?

Answer: [Yes]

Justification: As this is a non-machine-learning study, the computational experiments did not involve data splits, hyperparameters, model selection, etc. The experimental setting is described in Section 4.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

• The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [N/A]

Justification: Statistical significance testing was not performed, as the main claims are theoretical/foundational.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The authors should answer [Yes] if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper.

• The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions).

• The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.)

• The assumptions made should be given (e.g., Normally distributed errors).

• It should be clear whether the error bar is the standard deviation or the standard error of the mean.

• It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a 96% CI, if the hypothesis of Normality of errors is not verified.

• For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g., negative error rates).

• If error bars are reported in tables or plots, the authors should explain in the text how they were calculated and reference the corresponding figures or tables in the text.

## 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

Answer: [Yes]

Justification: The computations were performed on ordinary retail-grade personal-computing resources, with runtime on the order of tens of minutes.

Guidelines:

• The answer [N/A] means that the paper does not include experiments.

• The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

• The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

• The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics [https://neurips.cc/public/EthicsGuidelines](https://neurips.cc/public/EthicsGuidelines)?

Answer: [Yes]

Justification:

Guidelines:

• The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.

• If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.

• The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [N/A]

Justification: The work is theoretical/foundational.

Guidelines:

• The answer [N/A] means that there is no societal impact of the work performed.

• If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.

• Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

• The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

• The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

• If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

Justification:

Guidelines:

• The answer [N/A] means that the paper poses no such risks.

• Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

• Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

• We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: There are no proprietary or ethical limitations as far as we are aware.

Guidelines:

• The answer [N/A] means that the paper does not use existing assets.

• The authors should cite the original paper that produced the code package or dataset.

• The authors should state which version of the asset is used and, if possible, include a URL.

• The name of the license (e.g., CC-BY 4.0) should be included for each asset.

• For scraped data from a particular source (e.g., website), the copyright and terms of service of that source should be provided.

• If assets are released, the license, copyright information, and terms of use in the package should be provided. For popular datasets, paperswithcode.com/datasets has curated licenses for some datasets. Their licensing guide can help determine the license of a dataset.

• For existing datasets that are re-packaged, both the original license and the license of the derived asset (if it has changed) should be provided.

• If this information is not available online, the authors are encouraged to reach out to the asset’s creators.

## 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

Answer: [N/A]

Justification:

Guidelines:

• The answer [N/A] means that the paper does not release new assets.

• Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

• The paper should discuss whether and how consent was obtained from people whose asset is used.

• At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification:

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

• According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

## 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification:

Guidelines:

• The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.

• Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

• We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

• For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification:

Guidelines:

• The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

• Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.

## A Reference Null Distributions of Delaunay Triangle Attributes

Boots et al. [5] carried out empirical studies comparing the effectiveness of goodness-of-fit tests of the Delaunay angle-based statistics for discriminating point patterns, and found that the Cramer-von Mises and Anderson-Darling tests were the most effective (the Kolmogorov-Smirnov test, popular perhaps for its theoretical importance, was the least effective). They also compared the specific angle used. Distributional formulas are available for the average $\alpha ,$ the minimum $\alpha _ { 1 }$ , intermediate $\alpha _ { 2 } ,$ , and maximum angle $\alpha _ { 3 }$ . Boots et al. considered $\alpha , \alpha _ { 1 }$ , and $\alpha _ { 3 } ,$ , and their findings suggest that they all represent significant metrics with complementary (rather than overlapping) information.

**Proposition 4.** Consider as random variables the quantitative attributes of the Delaunay triangulation on Poisson process point sets in the plane. The angle α of a triangle and the smallest angle α<sub>1</sub> are distributed as $f ( \alpha ) d \alpha$ and $f _ { 1 } ( \alpha )$ dα respectively with density functions:

$$
f ( \alpha ) = \frac { 4 } { 3 \pi } \left[ ( \pi - \alpha ) \operatorname { c o s } \alpha + \operatorname { s i n } \alpha \right] ( \operatorname { s i n } \alpha )
$$

$$
\alpha \in ( 0 , \pi )\tag{3}
$$

$$
f _ { 1 } ( \alpha ) = \frac { 2 } { \pi } \left[ ( \pi - 3 \alpha ) \operatorname { s i n } 2 \alpha + \operatorname { c o s } 2 \alpha - \operatorname { c o s } 4 \alpha \right]
$$

$$
\alpha \in ( 0 , \pi / 3 )\tag{4}
$$

$f ( \alpha )$ is the original Collins-Miles formula [7, 19]. $f _ { 1 } ( \alpha )$ is reported in [5], citing [27]. There are also formulas for $f _ { 2 } ( \alpha )$ and $f _ { 3 } ( \alpha )$ (slightly more complicated), and the joint distribution of two angles $( \alpha , \beta )$ of such triangles. Many other properties are also well understood like the circumradius and side length distribution. Since $( \alpha , \beta )$ forms a complete set of shape parameters for a triangle up to scale, an effective test devised against the known distribution of $\bar { ( \alpha , \beta ) }$ would be particularly useful for point pattern analysis, as it would comprise an assessment of the full shape content in the Delaunay triangles of empirical point sets.

Integration of $f ( \alpha )$ and $f _ { 1 } ( \alpha )$ provides the cumulative distribution function for α as required by goodness-of-fit tests:

$$
\begin{array} { l } { \displaystyle { C D F } ( \alpha ) = \int _ { 0 } ^ { \alpha } f ( x ) d x = \frac { 1 } { 6 \pi } \left[ 4 \alpha + 2 \pi - 3 \operatorname { s i n } 2 \alpha - 2 ( \pi - \alpha ) \operatorname { c o s } 2 \alpha \right] } \\ \end{array}\tag{5}
$$

$$
\begin{aligned} { { C D F } ( \alpha _ { 1 } ) } & { { } = \int _ { 0 } ^ { \alpha _ { 1 } } f _ { 1 } ( x ) d x } \\ { } & { { } = \frac { _ 1 } { \pi } \left[ 3 \alpha _ { 1 } \operatorname { c o s } 2 \alpha _ { 1 } - \operatorname { s i n } \alpha _ { 1 } ( 2 \operatorname { c o s } \alpha _ { 1 } + \operatorname { c o s } 3 \alpha _ { 1 } - 2 \pi \operatorname { s i n } \alpha _ { 1 } ) \right] } \\ \end{aligned}\tag{6}
$$

The Cramer-von Mises and Kolmogorov-Smirnov tests for custom CDFs are implemented in scipy, making the “Delaunay shape statistics” tests for α and $\alpha _ { 1 }$ based on these CDFs readily computable.

Although the derivation is not difficult, we were not able to find formulas for these CDFs in the literature.

## B 3-point model

The simplest non-trivial case of the Voronoi-Markov chain has 3 states and 3 basin generating points, provided we make a minor modification to the construction. This case will never be directly useful for applications, but it may provide hints about the mathematical character of the general case, and it has the virtue of tractability.

The basins for a 3 point set are all infinite, so we restrict the areas considered in the construction to the portions lying within the single Delaunay triangle. Practically this means that the area expression ru/4 for neighbors at a distance u will be replaced by $h u / 4$ , where h is the portion of the perpendicular bisector of segment u which lies in the triangle. A generic depiction of one Delaunay triangle in a Voronoi cell structure is shown in Figure 3, to illustrate these areas.

Let $u _ { 1 } , u _ { 2 } , u _ { 3 }$ be the interpoint distances (Delaunay triangle side lengths), and $a _ { i } = h _ { i } u _ { i } / 4$ . We first compute the dense basin distribution, providing a direct formula for the dense basin entropy in this special case.

**Proposition 5.** For the 3-point model:

1. The uniform basin distribution is $\textstyle \frac { 1 } { A } \cdot ( a _ { 2 } + a _ { 3 } , a _ { 1 } + a _ { 3 } , a _ { 1 } + a _ { 2 } )$ , where $a _ { i } \: = \: h _ { i } u _ { i } / 4 ,$ $h _ { i } = \sqrt { R ^ { 2 } - u _ { i } ^ { 2 } }$ for the Delaunay triangle circumradius $R _ { \bullet }$ and $A = 2(a_{1} + a_{2} + a_{3})$ is the triangle area.

2. The dense basin distribution is

$$
\frac { 1 } { p _ { 2 } + 3 h _ { 2 } } \cdot ( ( a _ { 1 } + a _ { 2 } ) ( a _ { 1 } + a _ { 3 } ) , ( a _ { 2 } + a _ { 1 } ) ( a _ { 2 } + a _ { 3 } ) , ( a _ { 3 } + a _ { 1 } ) ( a _ { 3 } + a _ { 2 } ) )\tag{7}
$$

where $p _ { 2 } = a _ { 1 } ^ { 2 } + a _ { 2 } ^ { 2 } + a _ { 3 } ^ { 2 }$ denotes the power sum and $h _ { 2 } = a _ { 1 } a _ { 2 } + a _ { 1 } a _ { 3 } + a _ { 2 } a _ { 3 }$ denotes the homogeneous symmetric polynomial.

The Voronoi-Markov chain $( p _ { i j } )$ has the form of the right-stochastic matrix

$$
\left[ \begin{matrix} { a / s _ { 1 } } & { a _ { 3 } / s _ { 1 } } & { a _ { 2 } / s _ { 1 } } \\ { a _ { 3 } / s _ { 2 } } & { a / s _ { 2 } } & { a _ { 1 } / s _ { 2 } } \\ { a _ { 2 } / s _ { 3 } } & { a _ { 1 } / s _ { 3 } } & { a / s _ { 3 } } \\ \end{matrix} \right]\tag{8}
$$

where $s _ { 1 } = ( a _ { 2 } + a _ { 3 } + a ) , s _ { 2 } = ( a _ { 1 } + a _ { 3 } + a ) , s _ { 3 } = ( a _ { 1 } + a _ { 2 } + a )$ . Recall that a is a fixed constant area.

The invariant measure and the spectral gap under some conditions can be determined by direct methods.

**Proposition 6.** For the 3-point Voronoi-Markov chain, assume all $a _ { i }$ are distinct.

1. The invariant measure of p is proportional to $( s _ { 1 } , s _ { 2 } , s _ { 3 } )$

2. The eigenvalue spectrum of p equals $\{ 1 , \lambda _ { 2 } , \lambda _ { 3 } \}$ with either $\lambda _ { 3 } = \lambda _ { 2 }$ or both $\lambda _ { 2 } , \lambda _ { 3 } \in \mathbb { R } .$ $\lambda _ { 2 }$ and $\lambda _ { 3 }$ are the solutions of

$$
0 = x ^ { 2 } + \left( 1 - a \left( \frac { 1 } { s _ { 1 } } + \frac { 1 } { s _ { 2 } } + \frac { 1 } { s _ { 3 } } \right) \right) x + \frac { 2 a _ { 1 } a _ { 2 } a _ { 3 } - ( a _ { 1 } ^ { 2 } + a _ { 2 } ^ { 2 } + a _ { 3 } ^ { 2 } ) a + a ^ { 3 } } { s _ { 1 } s _ { 2 } s _ { 3 } }\tag{9}
$$

3. In the case $( \lambda _ { 2 } , \lambda _ { 3 } ) = ( \lambda _ { 2 } , \overline { { \lambda _ { 2 } } } )$ , the (absolute) spectral gap of M is

$$
g = 1 - \frac { \sqrt { 2 a _ { 1 } a _ { 2 } a _ { 3 } - ( a _ { 1 } ^ { 2 } + a _ { 2 } ^ { 2 } + a _ { 3 } ^ { 2 } ) a + a ^ { 3 } } } { \sqrt { s _ { 1 } s _ { 2 } s _ { 3 } } } .\tag{10}
$$

Proof. (1) This can be verified by direct computation, for example

$$
s _ { 1 } ( a / s _ { 1 } ) + s _ { 2 } ( a _ { 3 } / s _ { 2 } ) + s _ { 3 } ( a _ { 2 } / s _ { 3 } ) = a + a _ { 3 } + a _ { 2 } = s _ { 1 }\tag{11}
$$

(2) This formula can be derived without computing the full characteristic polynomial, by observing that since 1 is an eigenvalue of $\left[ \begin{array} { l } { p , } \end{array} \right.$ the trace and determinant of $p$ are 1 plus the sum of the remaining eigenvalues and the product of these values, respectively. The two cases are of course distinguished by the sign of the discriminant of the quadratic equation.

(3) In this case, the constant term of the quadratic polynomial in (2) is the product $\lambda _ { 2 } \overline { { \lambda _ { 2 } } } = | \lambda _ { 2 } | ^ { 2 }$ Then $g = 1 - | \lambda _ { 2 } | . \; \square$

## C Preliminary investigation of higher-order eigenfunctions of $p ^ { V M }$

Plots of the first few eigenfunctions of the Voronoi-Markov chain for the concentrated disc are shown in Figure 4.

![](images/page_21_image_0.jpg)

Figure 3: Illustration of the 3-point model.

![](images/page_21_image_2.jpg)

Figure 4: For the concentrated disc model at 3 values of the concentration $q ,$ the absolute values of the first 6 eigenfunctions of the Voronoi-Markov chain are plotted, with larger values in darker green. Behavior resembling the harmonics of the Laplacian is apparent in case $q = 0$ , with the resonances decreasing in variation as $q$ increases (and as the spectral gap decreases). Already at $q   =   1$ the concentration at the origin is beginning to “interfere”, most visibly in the case $\lambda _ { 6 } ,$ and it appears that the $\lambda _ { 2 }$ and $\lambda _ { 3 }$ modes from $q = 0$ are shifted to $\lambda _ { 4 }$ and $\lambda _ { 5 } . \mathrm { ~ A ~ }$ sigmoid function has been applied to the eigenfunction values in order to make the differences apparent.