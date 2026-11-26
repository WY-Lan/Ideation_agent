## Patterns

# Sample size calculation for training ensemble machine learning models on health data

## Highlights

• A conceptual model for thinking about power in prediction models has been developed

• A sample size estimator for ensemble tree-based ML models has been fitted

• The estimator is significantly more accurate than previously proposed methods

• The estimator can be used for sample size calculations for clinical prediction models

## Authors

Nicholas Mitsakakis, Dan Liu, Thomas Walters, Khaled El Emam

## Correspondence

[kelemam@ehealthinformation.ca](mailto:kelemam@ehealthinformation.ca)

## In brief

Most clinical prediction modeling studies using machine learning models do not estimate sample size. A conceptual model for thinking about power for machine learning models is presented in this study, and an estimator has been fitted for sample size calculations during study design.

**Article**

# Sample size calculation for training ensemble machine learning models on health data

Nicholas Mitsakakis,<sup>1</sup> Dan Liu,<sup>1,2</sup> Thomas Walters,<sup>3</sup> and Khaled El Emam<sup>1,2,4</sup>,\*

<sup>1</sup>CHEO Research Institute, Ottawa, ON, Canada

<sup>2</sup>School of Epidemiology and Public Health, Faculty of Medicine, University of Ottawa, Ottawa, ON, Canada

<sup>3</sup>Division of Gastroenterology, Hospital for Sick Children, Toronto, ON, Canada

<sup>4</sup>Lead contact

\*Correspondence: [kelemam@ehealthinformation.ca](mailto:kelemam@ehealthinformation.ca)

[https://doi.org/10.1016/j.patter.2026.101498](https://doi.org/10.1016/j.patter.2026.101498)

**THE BIGGER PICTURE** Machine learning (ML) is transforming healthcare by enabling predictive models that can guide clinical decisions, improve patient outcomes, and optimize resource allocation. Most clinical ML predictive studies, however, overlook a critical design element: determining the quantity of data needed to train a reliable model. Without adequate sample size planning, studies risk producing unstable models that fail to generalize, wasting resources and potentially leading to erroneous conclusions. This gap is especially concerning as ML becomes integral to regulatory submissions and clinical practice.

Our work introduces an empirically derived sample size calculator for ensemble ML models—random forests and gradient-boosted trees—trained on tabular health data. By modeling the relationship between sample size and predictive performance across diverse real-world datasets, we provide a practical tool that moves beyond outdated heuristics and inappropriately used statistical formulas, offering a method suitable for M model complexity. This framework can improve study design, enhance transparency and reproducibility, and inform policy and reporting standards. Looking ahead, the methodology can be adapted to other domains where ML is applied to structured data, such as finance, education, and public policy. Ultimately, better sample size planning will lead to more trustworthy AI systems, fostering innovation while safeguarding patient and societal interests.

## SUMMARY

Health research studies often suffer from small sample sizes, and training machine learning (ML) models requires large datasets. There is a dearth of literature on determining the adequate sample size for using ML models. We developed an empirically derived sample size calculator for ensemble ML models: random forests and two gradient-boosted decision trees (light gradient boosting machine [LGBM] and extreme gradient boosting [XGBoost]). This predicts the sample size required to achieve a pre-defined level of prognostic performance with a certain probability. Prognostic performance is defined as the sample area under the ROC curve (ROC-AUC) relative to the optimal model trained on the full (population) dataset. Our calculator’s accuracy was compared to three common heuristics and a statistical approach to sample size calculation. For example, the median relative error sample size prediction was 25% to achieve 85% of the optimal performance with 90% certainty for LGBM. Our model has significantly better accuracy than other methods for tree-based ensemble ML models.

## INTRODUCTION

Clinical research studies often have small dataset sizes.<sup>1</sup> Conducting a study with a sample size that is deemed to be too small can lead to model instability<sup>2</sup> especially of predictor effects,<sup>3</sup> as well as overfitting and an inability to generalize pre-dictions to unseen data<sup>4,5</sup> even under ideal conditions (e.g., no data shift or drift). This can mean that the study is unable to meet its goals and objectives, and the resources and patient burden expended in collecting the data may not produce meaningful results, which is wasteful. In addition, the ethics of enrolling patients in studies that will not answer the research question(s) are tenuous.<sup>6</sup> Sample size determination during study design is therefore essential to ensure that studies have sufficient observations to adequately answer the research question.

When the study employs traditional statistical methodologies, sample size calculation can be done using well-established methods.<sup>7</sup> However, sample size calculation methods have not been established for machine learning (ML) models, which are increasingly applied in clinical research studies.<sup>8,9</sup> While it is acknowledged that ML methods require large datasets to achieve optimal predictive performance,<sup>4,10</sup> it is unclear what the exact sample size should be to give such optimal and stable model performance and whether the sample size requirements vary by ML method. This poses a significant problem for researchers.

Previous studies that examined ML sample size used existing collected data to fit a power curve and then used that to estimate performance improvements if additional data are collected or additional samples are annotated.<sup>11,12</sup> However, this would not be applicable before data collection has started (i.e., during study design). Others make strong assumptions about the data, for example, normality of the predictor variables,<sup>13–16</sup> which would not likely be met in many health datasets. While sample size estimation studies have been performed for image data<sup>17,18</sup> and spectroscopy data,<sup>19</sup> these data modalities are not applicable to our context, which is tabular health data. One study examined the impact of sample size and feature selection on random forests; however, in that case, the concept of power was not defined in terms of prognostic performance.<sup>20</sup> Another study on sample size reported optimism, which is how well the model performed in the training data in comparison to the test data.<sup>4</sup> In addition, many of these studies (1) did not tune the ML models, and therefore, it is not clear to what extent their results can be applied to the more practical scenario where model tuning is applied, and (2) examined a small range of sample sizes. More details on these studies are included in the supplemental information.

The vast majority of prognostic clinical research studies utilizing ML methods do not report a sample size calculation<sup>3,9,21,22</sup> and very often rely on convenience sample sizes of available data, avoiding any discussion about the sufficiency of the data for developing an accurate and stable model. Some ML studies rely on precedents for sample size determination, which by themselves oftentimes cannot be justified. Alternatively, oversimplified ‘‘rule of thumb’’ practices borrowed from the statistical literature are often used, such as the ‘‘10 events per predictor,’’<sup>23,24</sup> ‘‘15 events per variable’’ (often used in prediction models<sup>25</sup>), and ‘‘300 events per variable.’’<sup>4</sup> The former two are consistent with the median number of 12.5 events per predictor found in the literature.<sup>9</sup>

Approaches found in the statistical literature may be used. For example, one strategy<sup>26</sup> for calculating the required sample size relies on mathematical formulas and empirical approximations<sup>23</sup> that are applicable to statistical models, such as linear, logistic, or Cox regression. These formulas and calculations are not necessarily relevant for general ML models because they have significant differences from traditional statistical regression methods in the way they work and the complexity of the relationships that they can capture. However, these methods are still used to estimate the sample size for ML models, despite having potentially nontrivial errors.27,28

Finally, there are methodologies for the estimation of the required sample size for studies aiming to clinically validate pre-viously trained and developed ML models.<sup>29</sup> These approaches assume the existence of already trained ML models, and they focus on the effect of the sample size of new data needed for precisely estimating measures of the model’s performance as part of the validation objective. As such, their goal is distinct from estimating sample size for developing and training a new ML model, and therefore, they cannot be applied to our objectives.

In this study, we develop a sample size calculator with the following characteristics: sample size calculations that would be performed a priori, before data collection, (1) for training an ML model and (2) for ensemble binary classification ML modeling methods that will be trained on a structured tabular dataset for prognostic purposes and (3) that would perform better than the available heuristic and statistical methods.

The specific ensemble ML methods that we consider are random forests and gradient-boosted decision trees.

## METHODS

Our methodology consists of performing a retrospective simulation to model the relationship between sample size and ML model performance.

## Simulation design

We used large real datasets as ‘‘population’’ datasets. Then, we trained, tuned, and assessed three tree-based ensemble ML models, obtaining the ‘‘optimal’’ performance for these classifiers on the population datasets. Subsequently, we sampled data with varying sizes from the population datasets and used them for training, tuning, and testing the ML models. The performance of these sample-trained models was then compared with the ‘‘optimal’’ performance, indicating the impact of a smaller sample size relative to the optimal performance. An overview of the overall process is shown in Figure 1.

## Datasets

We used 13 large real-world health datasets<sup>30–38</sup> to represent different populations. These datasets covered multiple domains and settings, including public health, health surveys, hospital discharge, intensive care unit (ICU) visits, adverse events, and specific population registries. The heterogeneity of complexity in these datasets was deliberate to enable generalization to a broader set of predictive clinical research scenarios. Being real datasets, they embodied a realistic mix of continuous and categorical variables, non-linearities, correlational structure, measurement error, possible noise variables, potential labeling errors for the outcome, and various levels of outcome imbalance. These are all factors that are known to have an impact on ML model performance and influence the relationship between sample size and performance.<sup>39–41</sup>

A summary of these datasets is provided in Table 1, with more details about each dataset provided in Tables S2–S14. For each dataset, a binary classification model was defined, and these are described in the supplemental information. The number of variables used in each classification model is shown in the last column of Table 1. In addition, the table shows the original number of observations and the number of observations after removing those with any missing values on the outcome variable.

![](images/page_3_image_2.jpg)

## Evaluation approach

Every population dataset was randomly split into 70% training and 30% test datasets. For each population dataset, the same testing partition was used to evaluate all models trained using that dataset. This ensured that the results from all models, irrespective of the sample size that was used to train them and irrespective of the type of ML algorithm, would be evaluated on the same test set, which allows consistent comparability across all models.

The area under the ROC curve (ROC-AUC) was used to assess the performance of the binary classification models. ROC-AUC is a measure of discrimination, which is an important aspect of the performance of an ML model, and it is widely used in similar studies because it can be used to compare performance across different studies and datasets. Other measures, such as the Brier score (measuring both discrimination and calibration), do not share similar properties, as they depend on the particular dataset, and they can mainly be used for comparing the performance of models trained on the same dataset. For instance, the Brier score depends inherently on the prevalence of the outcome, posing interpretation challenges when used across different datasets.<sup>42,43</sup>

## Sampling from population data

Samples were drawn from each of the training partitions, using different sample sizes. The sizes of the samples were based on a geometric series. Define $b \sim N(\mu = 1.5, \sigma^2 = 0.005^2)$ , and the series would be $n_{i} = [b^{i+9}], i = 1, \ldots, 23$ , where [x] denotes rounding to the closest integer to x. The series would be stopped if a value exceeded the training partition size for a particular dataset.

The justification behind the choice of geometric series is based on the assumption and expectation that changes in a model’s performance (on ROC-AUC) diminish as the sample size increases (i.e., the performance will plateau). 100 series were generated for each dataset, and for each value in a series, a random sample of that size was drawn from each training dataset. Therefore, for each dataset, there were 2,300 models trained with varying sample sizes. Each series is randomized so that we can have sample sizes across the range rather Figure 1. Diagram illustrating the process of our computational experiments

than at fixed points, ensuring smoothness in the modeling described below.

## ML methods

Our investigation focuses on tree-based ensemble ML methods: random forests and gradient boosting decision trees (LightGBM and XGBoost). Tree-based models are the most common type of ML prognostic methods used in clinical research<sup>9</sup>; they perform better than linear models, such as logistic regression,<sup>44–48</sup> and have also been found to perform better than deep learning models on tabular datasets.<sup>49,50</sup>

Model tuning used 5-fold cross-validation. All models were tuned using

Bayesian optimization.<sup>51</sup> The range for the tuning parameters, specific for each model, was previously suggested<sup>52–54</sup> and is detailed in Table S1. High-cardinality variables were converted to embeddings<sup>55</sup> using a scheme similar to target encoding. The sdgm R package that implements this functionality is available online.<sup>56</sup>

## Model specification for observed sample size Concept of certainty curves

Previous studies assessed the pseudo-power of an ML model by examining the relationships between predictors and the outcome<sup>20</sup> or used the power of the ROC-AUC calculation itself.<sup>39</sup> We sought to develop a direct approach that is more easily interpretable by analysts when designing their studies.

Here, we describe a new approach that can be used for measuring and assessing the adequacy of the size of a dataset to be used for training ML models. The adequacy is characterized based on the estimated performance of the model(s) training on the particular dataset, as it compares with the hypothetical maximum (or optimal) performance of the model(s) when applied to the population from which the dataset is sampled. We are making the assumption that the performance of the model is monotonically improving on average as the sample size increases, and it reaches its maximum under the population from which the dataset is sampled.

Since the estimated performance on the dataset is stochastic, we adopt a probabilistic framework. We describe certainty curves whereby the analyst already knows which ML modeling technique will be used and wishes to determine the sample size to use for training that ML model.

While the description below is for ROC-AUC, similar reasoning applies to other model performance measures that can be used across different datasets and studies. Under this setting, certainty curve C(n) is a mathematical function from N\* to (0,1), given by

$$
C(n) = Pr_{|S|=n, \mathrm{SCP}} \left(AUC(S) \geq t_s | AUC(P) \geq t_p\right)
$$

Table 1. A description of the complete datasets used in the analyses

|  |  | No. observations | No. | Variables used |
| --- | --- | --- | --- | --- |
| Dataset (dataset label) | Description of dataset | (original) | observations<sup>a</sup> | in analysis |
| COVID<sup>30</sup> (COVID) | COVID-19 health records of Canadians collected by Esri Canada | 1,384,881 | 745,623 | 7 |
| Canadian Community Health | a pooled version of survey data across | 904,813 | 752,472 | 8 |
| Survey<sup>31</sup> (CCHS) | multiple years that gathers health information for Canadian population |  |  |  |
| COVID Survival<sup>32</sup> (Nexoid) | a secondary web-based survey dataset concerning COVID-19 survival prediction collected by the Nexoid company in London, UK | 968,408 | 968,394 | 19 |
| FDA Adverse Event Reporting | adverse event and medication error reports | 881,204 | 251,409 | 7 |
| System<sup>33</sup> (FAERS) | submitted to FDA |  |  |  |
| Texas Inpatient Data<sup>34</sup> (TEXAS) | discharges from Texas hospitals | 745,999 | 745,997 | 11 |
| Washington State Hospital Discharge<sup>35</sup> | hospital discharge information from the | 644,902 | 644,901 | 8 |
| (WASHINGTON2007) | HCUP state inpatient database for 2007 |  |  |  |
| Basic Stand Alone (BSA) Inpatient Claims<sup>36</sup> | claim-level information from 2008 Medicare inpatient claims | 588,415 | 588,415 | 6 |
| Washington State Hospital Discharge<sup>35</sup> | hospital discharge information from the | 652,340 | 652,340 | 18 |
| (WASHINGTON2008) | HCUP state inpatient database for 2008 |  |  |  |
| California Hospital Discharge<sup>35</sup> | hospital discharge information from the | 4,016,573 | 4,016,573 | 16 |
| (CALIFORNIA2007) | HCUP state inpatient database for 2007 |  |  |  |
| Florida Hospital Discharge<sup>35</sup> | hospital discharge information from the | 2,327,563 | 2,327,563 | 12 |
| (FLORIDA2007) | HCUP state inpatient database for 2007 |  |  |  |
| New York Hospital Discharge<sup>35</sup> | hospital discharge information from the | 4,666,541 | 4,666,541 | 14 |
| (NEWYORK2007) | HCUP state inpatient database for 2007 |  |  |  |
| Better Outcomes Registry &amp; | a registry that contains comprehensive | 963,083 | 963,083 | 18 |
| Network<sup>37</sup> (BORN) | perinatal, newborn, and child information in Ontario |  |  |  |
| Medical Information Mart for Intensive Care | health-related information for patients who | 540,482 | 540,482 | 10 |
| III<sup>38</sup> (MIMIC-III) | stayed in critical care units of the Beth Israel Deaconess Medical Center between 2001 and 2012 |  |  |  |

<sup>a</sup>After data transformation/removing missing values on the outcome variable only.

where S denotes a random sample from a population dataset, |S| is the size of S, ROC-AUC(X) denotes the value of the ROC-AUC for the model trained on dataset X, $t _ { s }$ and $t _ { p }$ are threshold parameters for ROC-AUC values for models trained on a sample and on the population, respectively, and P is the population.

C(n) is giving the probability for the specific ML model to have ROC-AUC performance of at least equal to $t _ { s }$ when trained on a dataset S, which has sample size n from a population P, given that the model gives a ROC-AUC at least equal to $t _ { p }$ when trained on this population P. In practice, $t _ { s } \leq t _ { p } .$ For example, for values $t _ { s }   = 0 . 7 5$ and $t _ { p } = 0 . 8$ and assuming that the modeling method is random forest, C(n) gives the probability that a random forest model trained on a sample S with size n, from a specific population P, will have performance with a $\mathsf { R O C - A U C } \geq 0 . 7 5 ,$ assuming that the model’s performance based on the population is given by a $\mathsf { R O C } \mathsf { - A U C } \geq 0 . 8$

The performance of a trained ML model generally improves with the increasing size of the training data. Therefore, here we assume that the certainty curve function C(n) is an increasing function (however, not necessarily strictly increasing).

Once C(n) is available for different values of $n ,$ or as a curve, one can use this to ‘‘solve’’ for the value of n, given a specific value of C(n). For instance, based on analogy with statistical power, we can obtain the sample size that gives 80% certainty by empirically solving $\pmb { n } ^ { \star } = \pmb { C } ^ { - 1 } ( 0 . 8 )$ . Since the certainty curve may not have a unique mapping between an input and an output value, we define the pseudo-inverse of C(n) to be $C ^ { - 1 } ( c ) { : } =$ min{n: C(n) = c}, i.e., for a certainty value $c ( \mathsf { e . g . ,   0 . 8 } ) ,   C ^ { - 1 } ( c )$ is equal to the smallest n that gives $C ( n ) = c .$

The concept of certainty curves is inspired by the traditional statistical concept of power, used in hypothesis testing. Power is defined as the probability of ‘‘detecting a signal’’ (often expressed by the rejection of the null hypothesis using a statistical test), given that the signal exists, and it has a specific magnitude (expressed by the assumption that an alternative hypothesis is true). The analogy of our method with the definition of statistical power is as follows: the assumption $\text{" }ROC - AUC(P) \geq t_p  \text{" }$ plays the role of the alternative hypothesis being true, while the event $POC-AUC(S) \geq t$ plays the role of the detection of the ‘‘signal’’ of interest in a sample, in our case a model trained on a dataset of size n with sufficient performance (ROC-AUC(S) ≥ t<sub>s</sub>).

While our framework is described under the general case of independent values for $t _ { p }$ and $t _ { s }$ thresholds, in our evaluation, we adopt the approach where $t _ { s }$ is given as a fraction of $t _ { p } ,$ i.e., $t _ { s } = \lambda { \cdot } t _ { p } .$ Under that setting, the required sample size refers to the capacity of a specific modeling method to be used for training a model that achieves satisfactory performance relevant to the maximum performance (based on the population data). For example, using $\lambda = 0 . 8 5$ , assuming that at a population level, the performance of $\mathsf { R O C - A U C } \geq 0 . 8   ( \mathsf { i . e . ,   t _ { p } = 0 . 8 } )$ , the performance of a model developed using a sample of the data is deemed satisfactory i $\mathsf { H R O C - A U C } \geq t _ { s } ,$ where $t_{s}=\lambda \cdot t_{p}=0.85 \times 0.8=0.68$ **Calculating the ‘‘observed’’ sample size**

For each of the K datasets (K = 13) used for the simulation, we can obtain the observed sample size $n ^ { \star }$ at a given level of certainty by first using dataset-specific univariable logistic regression models for modeling the certainty given in Equation 1, the outcome being whether the ROC-AUC values exceed the $t _ { s }$ threshold or not. Let logi $t ( C _ { o b s } ( n ) ) = a + b l n ( n ) ;$ then, a fitted model can be used for determining the sample size $n ^ { \star }$ required for obtaining a sufficient level of certainty $C ^ { \star }$ , for a given dataset, i.e., $n ^ { \star } = \operatorname* { m i n } \{ n : C _ { o b s } ( n ) \geq C ^ { \star } \}$ . This is considered to be the true sample size required to achieve a certain certainty level. A logistic regression model is fitted on the 2,300 observations per dataset.

Using the logistic regression model allows us to smooth the relationship between the outcome and the sample size and ensure that it is monotonic. The a and b parameters are not expected to be the same across different datasets and are used to determine the $n ^ { \star }$ values used for performance evaluation.

## A calculator of sample size

The sample size calculator uses a prediction model for estimating the certainty curve as a function of various dataset characteristics. Based on the certainty curve, the required sample size is obtained.

In our experiments, we have $P_{k},k = 1,\ldots,K$ real datasets, $n _ { i }$ sample sizes, $\mathcal { S } _ { i j k } \subset P _ { k }$ sample sets from the population data, where i refers to the sequence in the geometric series. The value of j pertains to the series, with $j = 1 , \ldots , 1 0 0$ . Then, for each value $\mathsf { o f } \: i { , } j { , } k ,$ we obtain a binary variable indicating whether the condition $R O C - A U C ( S _ { i j k } ) \geq t _ { s }$ is met based on our experiments. More specifically, we set

$$
\begin{align*}y_{ijk^*} = I(AUC(S_{ijk^*}) \geq t_s), j = 1, \ldots, 100, k^* \\\in \{k : AUC(P_k) \geq t_p\}.\end{align*}\tag{Equation 2}
$$

Then, the tuple $\left\{ y _ { i j k ^ { * } } , \left| \mathcal { S } _ { i j k ^ { * } } \right| \right\}$ can be used for fitting a predictive calculator model.

Additional predictors in the calculator model relate to characteristics of the datasets that have previously been found to affect the sample size requirements. These are the amount of imbalance between the two classes of the binary outcome, the information provided by each predictor (measured by entropy), and the number of predictor parameters (or degrees of freedom [df]).<sup>23,25</sup> They are captured by the following variables used as predictors in the calculator.

The imbalance factor (IF) is given by $IF = \max\{p r e v / (1 -$ prev), (1 − prev)/prev}, where prev is the prevalence of the outcome of interest. For example, if the outcome is mortality and 4% of the individuals in the dataset have died, then prev = 0.04 and IF = 24.

Table 2. Characteristics of the population datasets

|  | Imbalance | Mean standardized | Degrees |
| --- | --- | --- | --- |
| Dataset | factor | entropy | of freedom |
| COVID | 66.59 | 0.79 | 47 |
| CCHS | 1.77 | 0.87 | 11 |
| Nexoid | 1.55 | 0.34 | 31 |
| FAERS | 9.06 | 0.62 | 14,834 |
| TEXAS | 1.47 | 0.67 | 345 |
| WASHINGTON2007 | 1.04 | 0.69 | 11,000 |
| BSA | 1.34 | 0.91 | 400 |
| WASHINGTON2008 | 2.93 | 0.65 | 11,127 |
| CALIFORNIA2007 | 1.18 | 0.68 | 9,330 |
| FLORIDA2007 | 1.53 | 0.69 | 45,145 |
| NEWYORK2007 | 1.62 | 0.75 | 19,669 |
| BORN | 13.27 | 0.32 | 27 |
| MIMIC-III | 3.76 | 0.28 | 46 |

• The mean standardized entropy (entr) is given by the average value of standardized entropy across all predictors in the model. For any individual variable that has been discretized, it is defined as

$$
- \frac { \sum \limits _ { i = 1 } ^ { z } p _ { i } \log _ { 2 } ( p _ { i } ) } { \log _ { 2 } ( z ) } ,\tag{Equation 3}
$$

where z is the total number of categories in that variable and $p _ { i }$ is the proportion of observations in category i. For continuous variables with fewer than 10 unique values, it is treated as categorical. If a continuous variable has more than 10 categories, then it is categorized using the Sturges method.

• df parameters are based on the number of predictors, where each predictor contributes a value of 1 if it is numerical or binary and a value of l if it is categorical with (l + 1) levels, and summed across all predictors. For example, if a dataset had two variables, a binary one and a categorical one indicating the highest degree obtained, and there were six categories, then the value would be $df = 1 + 5 = 6$

The values for the population datasets are summarized in Table 2. All the values across $i , j ,$ and k were used for fitting the calculator model as

$$
y \sim n + \log ( \mathcal { F } ) + \mathsf { e } n t r + \log ( \mathcal { H } ) .\tag{Equation 4}
$$

The model in Equation 4 can then be used for estimating the probability values that define the certainty curve function C(n) for any value of n. Each model had 29,900 observations for fitting.

These data are clustered, with the dataset constituting the clustering factor. While modeling methods for clustered data would be the natural choice, their benefits when prediction (and not explanation) is the modeling objective are questionable.<sup>57</sup> We therefore chose to use LGBM as the modeling method, given its often-found superior performance. Note that this is a second and different use of LGBM to fit the sample size calculator.

Using this estimation method and the results from our simulation, we can generate different certainty curves according to Equation 4 for each of the three ML modeling methods used in our simulation and each of the λ values. A researcher can choose the right certainty curve for estimating the required sample size, given that a specific modeling method and λ value have been chosen a priori.

Assuming a model fitted for a specific ML method m and using a specific value for λ, for a future study assuming data with known values for characteristics IF, entr, and df, the estimated certainty for a given sample size n is denoted by $C _ { \lambda , m } ( I F _ { \mathbf { \lambda } }$ entr, df, n). Given that, the required sample size for obtaining a certainty value of at least $C ^ { \star }$ is given by $\widehat { n } = \operatorname* { m i n } \{ n \colon C _ { \lambda , m } ( I F )$ , entr, $d f ,   n ) \geq C ^ { \star } \}$

The pseudocode for the sample size calculator is provided in the supplemental information.

## Performance measure for sample size estimation

## models

We assess the performance of the certainty curve method by comparing the observed and predicted values of the required sample size for the K datasets, where predicted values, denoted by n̂, were obtained using leave-one-dataset-out (i.e., the pre-dicted sample size for a particular sample dataset was obtained by using a model trained on the remaining K − 1 dataset samples).

For each of the K datasets (K = 13) used for the simulation, the observed sample size n\* was obtained by first constructing the observed certainty curve $C _ { o b s } ( n )$ and then selecting the sample size n\* that corresponds to the desired certainty value from the curve. This is considered to be the true sample size required to achieve the desired certainty level for a particular dataset.

Because we use leave-one-dataset-out, no observations used to fit the logistic regression model are used in training a sample size estimation model (see Equation 4) when that dataset is taken out. This ensures that no data leakage occurs.

The performance of a statistical estimation method,<sup>26</sup> as well as three other heuristic approaches, 10 events per variable,<sup>23,24</sup> 300 events per variable,<sup>4</sup> and 15 events per variable,<sup>25</sup> were also calculated as comparators. At the time of writing, these four methods are the only ones currently available for analysts to use for sample size estimation.

One metric that provides a measure of bias and the direction of bias is the median relative error (mRE), defined as

$$
\mathsf { m R E } \: = \: \mathsf { 1 0 0 } \times \mathsf { m e d i a n } \left( \frac { \widehat { n } _ { k ^ { * } } \: - \: \mathsf { n } _ { k ^ { * } } ^ { * } } { \mathsf { n } _ { k ^ { * } } ^ { * } } \right) .\tag{Equation 5}
$$

We also use the median of the absolute log quotient error (mALQE) between the observed and predicted required sample sizes. That is,

$$
\mathsf { m A L Q E } \: = \: \mathsf { 1 0 0 } \times \bigg ( \mathsf { e x p } \bigg ( \mathsf { m e d i a n } \bigg | \mathsf { l o g } \bigg ( \frac { \widehat { n } _ { k ^ { * } } } { \mathsf { n } _ { k ^ { * } } ^ { * } } \bigg ) \bigg | \bigg ) \: - \: \mathsf { 1 } \bigg ) .\tag{Equation 6}
$$

It can be interpreted as the median symmetric absolute percentage deviation between the observed and predicted values. Values close to 0 indicate a better fit. This measure is consistent with measures discussed previously,<sup>58–60</sup> and it is based on the ratio between the observed and predicted sample sizes. It returns the same error when predicted and observed values are swapped. It is therefore symmetrical, and this is important so that under- and overestimation do not cancel each other out when aggregating across the whole dataset (as with mRE). By exponentiating the mALQE, we obtained a value of >1, playing the role of the ratio. By subtracting 1, we obtain a measure where 0 indicates a perfect fit. However, it does not give direction of bias, which the mRE provides.

## RESULTS

The performance of the three ensemble models trained on the samples was plotted against the sample size for each dataset separately; large variability in the trend between sample size and ROC-AUC values across different datasets and different modeling methods was observed. For some datasets, a small sample size was sufficient for the model to achieve performance comparable to the population level, while in some other cases, the latter was achieved with only very large sample sizes. Samples from the COVID and Better Outcomes Registry & Network (BORN) datasets seem to approach population-level performance ‘‘the fastest’’ (i.e., requiring the smallest sample sizes), while samples from the WASHINGTON2007 dataset require very large sizes in order to approach population-level performance. Figures 2, 3, and 4 illustrate these results for the three types of ensemble models, where the red horizontal line indicates population-level ROC-AUC and the green line indicates the ‘‘target’’ ROC-AUC, equal to 0.85\*(population ROC-AUC).

The sample size calculator model was fitted to estimate certainty using different values for parameter λ (0.8, 0.85, and 0.9). The discrepancy between the predicted and observed required sample sizes at 80% and 90% certainty, measured by the mRE and mALQE, was compared between the proposed certainty curve method and the four other previously proposed methods. The results for the mRE are given in Tables 3 and 4 and for the mALQE in Tables 5 and 6 at 80% and 90% certainty, respectively. In addition to these summary error measures, the comparison of the predicted and observed required sample sizes for the 13 datasets is depicted in the scatterplots in Figures S1 and S2.

We can see that the certainty curve approach underestimates the sample size for low λ and overestimates for larger values of λ. The other methods consistently overestimate the sample size, often by a very wide margin. It can also be observed that the most accurate sample size estimation is obtained when the λ value is 0.85, and this is consistent across all settings.

## DISCUSSION

## Summary

Having a sample size calculator for training ML models allows an analyst to deliberately balance the level of prognostic accuracy against the required sample size. To achieve prognostic accuracy that is closer to the optimal value (obtained with a very large dataset), the larger the sample size needs to be. However, there are no validated sample size calculators that can be used by data analysts, in general and specifically for health datasets, when training ML models. In practice, most clinical predictive ML modeling studies do not provide an explanation for how the sample size was calculated.<sup>3</sup> This means that analysts need to rely on heuristics or sample size estimation methods that were not designed for ML applications. Oftentimes, researchers rely on sample sizes used in precedents, which tend to also be informed by the same heuristics, or use unsuitable calculators.<sup>27</sup>

![](images/page_7_image_2.jpg)

Figure 2. ROC-AUC values against sample size for LGBM models

The red (top horizontal) line indicates population ROC-AUC and the green (bottom horizontal) line indicates 0.85\*(population ROC-AUC).

In this study, we address this problem by developing an empirically based sample size calculator for tabular health data. The methodology we employ introduces the concept of a certainty curve that is parallel to traditional power analysis concepts. Three calculators were developed for ensemble methods, namely random forests and two boosted tree methods (LGBM and XGBoost). The R code for the calculators is available online.<sup>61</sup>

The analyst needs to determine the certainty level that they wish to have (analogous to the power level) to obtain a prognostic accuracy that is a λ proportion of the optimal value (analogous to the effect size). The analyst also needs to provide the various parameters that characterize the dataset, which capture the data complexity. These can be computed using domain knowledge, a small data sample, and/or data from previous studies with similar datasets.

For estimating the sample size, we trained an LGBM model using characteristics of the population level (entr, number of df, and class imbalance) as predictors. An alternative approach that seems attractive would be to instead use as predictors these characteristics but for the samples (which would be different from the parameter values at the population level). This approach would seemingly increase the accuracy of the calculator. However, such a model will not be of practical use for the estimation of the required sample size for achieving a specific performance target with the required certainty level. This is because in that case, the required sample size would be given by min{n: $C _ { \lambda , m } ( I F ( n ) , e n t r ( n ) , d f ( n ) , n ) \geq C ^ { \star } \}$ , and the user would need to provide as input to the sample size calculator the hypothetical values for IF, entr, and df parameters that correspond to a nominal range of possible samples sizes, i.e., as functions of n (IF(n), entr(n), df(n)). These functions are largely heterogeneous across different datasets and therefore difficult to determine a priori by the user. For all of these reasons, we refrained from using the sample-specific values of the parameters as predictors in the LGBM model for the prediction of the certainty curve, using instead the population-level values, which would be more stable.

![](images/page_8_image_2.jpg)

Figure 3. ROC-AUC values against sample size for RF models

The red (top horizontal) line indicates population ROC-AUC and the green (bottom horizontal) line indicates 0.85\*(population ROC-AUC). RF, random forest.

Other measures of dataset complexity have been proposed in the literature.<sup>62</sup> However, these would be difficult to compute without access to complete datasets, which is not going to be the case when estimating sample size during the study design phase of a project.

The results show that our calculator has an accuracy that is significantly better than existing heuristic methods or calculators designed for statistical methods. In fact, our results provide a compelling case against using the heuristics and the sample size calculators designed for regression models, as these tend to significantly overestimate the required sample size.

As shown in Figures S1 and S2, our sample size calculator has the largest error on the BORN and Medical Information Mart for Intensive Care (MIMIC) datasets. It is likely that there are other data characteristics that are not captured by our three model parameters and that this results in the full complexity of these datasets not being captured.

![](images/page_9_image_2.jpg)

Figure 4. ROC-AUC values against sample size for XGB models

The red (top horizontal) line indicates population ROC-AUC and the green (bottom horizontal) line indicates 0.85\*(population ROC-AUC). XGB, XGBoost.

The most accurate results using our sample size calculator are obtained at a λ of 0.85, which means that the model performance is at 85% of the optimal model performance with the full population. One explanation for that is that the slope of the relationship between the sample size and ROC-AUC is steepest at that λ value across all datasets, making it easier to get more precise sample size estimates. For the 0.8 and 0.9 λ values, one can adjust the estimated sample sizes by considering the mRE. For example, if at a λ of 0.9, the estimated sample size is 1,000 observations, then it can be adjusted down by 56%–641% for training an LGBM model.

The alternative and currently more often used approach to calculating the sample size for ML models is the Riley et al. method, originally developed for regression models. To illustrate the differences in error, we present some examples of sample size calculations using the certainty curve method, as well as the Riley et al. regression method. For our examples, we assume an LGBM model, $\lambda \; = \; 0.85,$ and 80% certainty. For the first example, we use the COVID dataset, which has 47 df but a large IF of 66.59. The true required sample size is 670, while the one calculated using the certainty curve method is 450. The Riley et al. method, which is highly influenced by the large IF, predicts $n = 1 9 , 1 6 8$ , which is an extreme overestimation.

In a different scenario, the WASHINGTON2007 dataset has almost perfect outcome balance $(IF = 1.04)$ but a very large number of df (11,000). The true sample size is 1,410, and our method predicts n = 444—an underestimation. The Riley et al. method predicts n = 662,957, which is again an extreme overestimation.

Finally, for the Canadian Community Health Survey (CCHS) dataset, with 11 df and $IF = 1.77$ , the true required sample size is n = 100, and our method predicts n = 855, while the Riley et al. method predicts n = 3,667.

| Table 3. certaint | Compar y curve a | ison of the percentage pproach and other me | median (IQR) relative e thods (Riley et al., 300 e | rror using leave-one-data vents per variable, 15 eve | set-out at 80% certai nts per variable, and 1 | nty between the 0 events per variable) |
| --- | --- | --- | --- | --- | --- | --- |
| Model | λ | Certainty curve (%) | Riley (%) | EPV300 (%) | EPV15 (%) | EPV10 (%) |
| LGBM | 0.80 | -66.8 (-88.7, 79.1) | 9,012(4,219, 95,297.5) | 142,094.5(29,570.5, 1,448,657.9) | 7,009.9(1,383.6, 72,338.1) | 4,639.9(889.2, 48,192.1) |
| LGBM | 0.85 | 16.5 (-62.9, 222.7) | 4,270.3(2,760.9, 57,274.4) | 142,094.5(29,570.5, 1,448,657.9) | 7,009.9(1,383.6, 72,338.1) | 4,639.9(889.2, 48,192.1) |
| LGBM | 0.90 | 56.2 (-41.2, 1,131) | 2,868.2(1,843.9, 45,661.1) | 142,094.5(29,570.5, 1,448,657.9) | 7,009.9(1,383.6, 72,338.1) | 4,639.9(889.2, 48,192.1) |
| RF | 0.80 | -37.4 (-62.5, 23.6) | 93,404(12,797.1, 503,340.6) | 732,748.5(231,330, 4,680,502.3) | 36,543.1(11,472, 233,930.8) | 24,328.5(7,616, 155,920.8) |
| RF | 0.85 | 8.8 (-25.3, 150.1) | 57,824(6,276, 345,942.8) | 732,748.5(231,330, 4,680,502.3) | 36,543.1(11,472, 233,930.8) | 24,328.5(7,616, 155,920.8) |
| RF | 0.90 | 130.8 (31.9, 392.5) | 38,930(4,334, 247,243.9) | 732,748.5(231,330, 4,680,502.3) | 36,543.1(11,472, 233,930.8) | 24,328.5(7,616, 155,920.8) |
| XGB | 0.80 | -33 (-88.9, 47.3) | 19,078.9(1,339.6, 195,964.9) | 134,669.5(8,221.8, 2,253,523.3) | 6,638.9(316.4, 112,581.5) | 4,392.6(178.2, 7,5021.1) |
| XGB | 0.85 | 56.7 (-80.7, 312.8) | 11,970.5(590.8, 121,139.6) | 134,669.5(8,221.8, 2,253,523.3) | 6,638.9(316.4, 112,581.5) | 4,392.6(178.2, 7,5021.1) |
| XGB | 0.90 | 395 (-44, 1070.2) | 8,108.9(368, 86,185.9) | 134,669.5(8,221.8, 2,253,523.3) | 6,638.9(316.4, 112,581.5) | 4,392.6(178.2, 7,5021.1) |

Therefore, in all examples with different dataset characteristics, the Riley et al. method overestimates the sample size required. In a recent study, this method was assumed to be a lower bound for estimating the sample sizes required for ML prognostic models,<sup>21</sup> concluding that most clinical prediction studies using ML have sample sizes that are too small. Our results suggest that this regression-based approach for determining sample size is actually overestimating sample size requirements and therefore should not be used to determine minimal sample size requirements.

A recent study examined the impact of sample size on the prognostic performance of multiple types of ML models for a single digital mental health dataset.<sup>5</sup> Based on that, they recommended a minimal sample size of 750 for simple models and 1,000–1,500 observations for more complex models. These results provide practical guidance within a single domain, and it is uncertain if they can be applied to datasets of varying complexity and in different domains.

Another study developed models to predict sample sizes for untuned ML models and was trained on a mixture of real and synthetic datasets under an assumption of $\lambda = 0.97,^{\circ3}$ with the sample size estimates shown in Table 7. These highlight an important point: setting a high λ can result in unrealistic sample sizes for contemporary clinical research. For example, if an estimator recommends 10 million observations for training an ML model with a very high λ, then that is not a useful result because it is unlikely that researchers can collect datasets of that size. Furthermore, some of these numbers are larger than the population size. Part of the high sample size estimate values may be attributed to ML models that are not tuned. It is also very likely that the high λ values in these estimation models result in a large overestimation of sample size. The λ values we used give more realistic sample size estimates and make explicit the performance expectations.

It is clear from our results that the certainty curve method is an improvement over existing heuristic and model-based methods, sometimes by multiple orders of magnitude. Nevertheless, the certainty curve method still exhibits wide variation in its accuracy even when the mRE is quite small, and it can benefit from further work to improve the sample size calculation model.

<table><tr><td colspan="6">Table 4. Comparison of the percentage median relative error using leave-one-dataset-out at 90% certainty between the certainty curve approach and other methods (Riley et al., 300 events per variable, 15 events per variable, and 10 events per variable)</td></tr><tr><td>Model λ</td><td>Certainty curve (%)</td><td>Riley (%)</td><td>EPV300 (%)</td><td>EPV15 (%)</td><td>EPV10 (%)</td></tr><tr><td></td><td>LGBM 0.80 -61.3 (–87.2, 149.2) 9,012 (4,219,94,946)</td><td></td><td>142,094 (28,828, 1,448,657)1</td><td>7,009 (1,346, 72,338)</td><td>4,639 (864, 48,192)</td></tr><tr><td></td><td>LGBM 0.85 25.3 (–60.6, 254.6)</td><td></td><td>4,270.3 (2,760.9, 57,063)142,094 (28,828, 1,448,657)</td><td>7,009 (1,346, 72,338)</td><td>4,639 (864, 48,192)</td></tr><tr><td></td><td>LGBM 0.90 64.8 (–38, 1,165.2)</td><td></td><td>2,868.2 (1,843.9,45,661) 142,094 (28,828, 1,448,657) 7,009 (1,346,72,338)</td><td></td><td>4,639 (864, 48,192)</td></tr><tr><td>RF</td><td>0.80 -28.1 (-59.7, 22.7)</td><td></td><td>91,072 (12,797,476,843) 680,402 (231,330, 4,346,173)33,925 (11,472,217,214)22,583 (7,616, 144,776)</td><td></td><td></td></tr><tr><td>RF</td><td>0.85 9.3 (–21.1, 166.8)</td><td>55,466 (6,276, 327,730)</td><td>680,402 (231,330, 4,346,173)33,925 (11,472, 217,214) 22,583 (7,616, 144,776)</td><td></td><td></td></tr><tr><td>RF</td><td>0.90 137.4 (62.2, 444)</td><td>36,958 (4,334, 234,225)</td><td>680,402(231,330, 4,346,173)33,925 (11,472, 217,214)22,583(7,616, 144,776)</td><td></td><td></td></tr><tr><td>XGB</td><td>0.80 -22.7 (–86.8, 72.3)</td><td></td><td>19,078.9 (1,311, 193,711) 134,669 (7,528, 2,253,523)</td><td>6,638 (281, 112,581)</td><td>4,392 (155, 75,021)</td></tr><tr><td>XGB</td><td>0.85 74.6 (–77.5, 368.6)</td><td>11,970.5 (577, 121,139)</td><td>134,669 (7,528, 2,253,523)</td><td>6,638 (281, 112,581)</td><td>4,392 (155, 75,021)</td></tr><tr><td>XGB</td><td>0.90471.2 (–34.8, 1136.1)8,108.9 (358, 86,185)</td><td></td><td>134,669 (7,528, 2,253,523)</td><td>6,638 (281, 112,581)</td><td>4,392 (155, 75,021)</td></tr></table>

Table 5. Comparison of the percentage median absolute quotient error using leave-one-dataset-out at 80% certainty between the certainty curve approach and other methods (Riley et al., 300 events per variable, 15 events per variable, and 10 events per variable)

|  |  | Certainty |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- |
| Model | λ | Curve | Riley | EPV300 | EPV15 | EPV10 |
| LGBM | 0.80 | 482 | 9,012 | 142,095 | 7,010 | 4,640 |
| LGBM | 0.85 | 222 | 4,270 | 142,095 | 7,010 | 4,640 |
| LGBM | 0.90 | 345 | 3,227 | 142,095 | 7,010 | 4,640 |
| RF | 0.80 | 121 | 93,404 | 732,749 | 36,543 | 24,328 |
| RF | 0.85 | 55 | 57,824 | 732,749 | 36,543 | 24,328 |
| RF | 0.90 | 202 | 38,930 | 732,749 | 36,543 | 24,328 |
| XGB | 0.80 | 681 | 1,9079 | 134,670 | 6,639 | 4,393 |
| XGB | 0.85 | 418 | 11,971 | 134,670 | 6,639 | 4,393 |
| XGB | 0.90 | 397 | 8,109 | 134,670 | 6,639 | 4,393 |

We have provided an R package that can be used to compute sample size requirements for future studies using these three ML models we investigated.<sup>63</sup> Future work can extend this study to other types of ML models.

These results and accompanying code can support organizations in their medical device submissions to health regulators that include ML models, whereby the regulators stipulate the need for the use of an adequate sample size.<sup>64</sup> Furthermore, recent reporting guidelines for ML research studies require the provision of sample size justifications.<sup>65–67</sup>

## Impact of additional data complexity characteristics

Plots of discrepancies between observed and predicted sample sizes for all 13 datasets, shown in Figures S1 and S2, reveal a systematic discrepancy for the MIMIC-III (underprediction) and BORN (overprediction) datasets. This discrepancy appears to be present in most combinations of ML methods and λ values used. One possible explanation for this discrepancy is that the data characteristic variables used as predictors for the model to estimate the certainty curve and predict the required sample size are missing important data characteristics that impact the sample size requirements.

While the data characteristics we considered in the sample size calculator reflect those that can be calculated with reasonable certainty before data collection (during study design) or at early stages of data collection, there may be data complexity characteristics that are influential that are not easily computed. We nevertheless explore such complexity metrics to understand why MIMIC-III and BORN behave differently.

We explored the relevance of additional data complexity metrics, namely L2 and mutual information (MI). The L2 metric has been used to represent data complexity,<sup>62,68</sup> and it indicates linear separability (returning the misclassification error of a linear support vector machine (SVM) model on the entire dataset), with high values indicating less linear separability. The MI metric is calculated as the average pairwise MI values across all pairs of predictors in the dataset. High MI indicates that the predictors are dependent on each other, and therefore, there is greater redundancy among them.

Table 6. Comparison of the percentage median absolute quotient error using leave-one-dataset-out at 90% certainty between the certainty curve approach and other methods (Riley et al., 300 events per variable, 15 events per variable, and 10 events per variable)

| Model λ Certainty c | urve Riley | EPV300 EPV15 | EPV10 |
| --- | --- | --- | --- |
| LGBM 0.80 465 | 9,012 | 142,095 7,010 | 4,640 |
| LGBM 0.85 239 | 4,270 | 142,095 7,010 | 4,640 |
| LGBM 0.90 390 | 3,239 | 142,095 7,010 | 4,640 |
| RF 0.80 109 | 91,072 | 680,402 33,926 | 22,584 |
| RF 0.85 45 | 55,466 | 680,402 33,926 | 22,584 |
| RF 0.90 203 | 36,958 | 680,402 33,926 | 22,584 |
| XGB 0.80 549 | 19,079 | 134,670 6,639 | 4,393 |
| XGB 0.85 369 | 11,971 | 134,670 6,639 | 4,393 |
| XGB 0.90 489 | 8,109 | 134,670 6,639 | 4,393 |

We calculated values for these complexity metrics for largesized subsets (n = 10,000, 20,000, 30,000, 40,000, and 50,000) from the original data. Given the computationally intensive nature of these metrics, we used linear regression models of the metric values against the sample size and projected the values for datasets of size n = 100,000. Patterns observed for this sample size would be relevant and present in the full datasets as well. The projected values are shown in Table 8.

For the BORN dataset, we see that it has the lowest value for L2, indicating a very high linear separability, suggesting that a simple prediction model can achieve high prediction accuracy. Such model simplicity would also explain why a smaller sample size would be sufficient for good performance. This is evident in the plots in Figures 2, 3, and 4. For this type of dataset, the sample size estimation model overestimated the sample size needed to reach high accuracy.

We can see in Figures 2, 3, and 4 that for the MIMIC-III dataset, the benefit of larger sample sizes only occurs at relatively large numbers, with a distinct ‘‘elbow’’ at around N = 10,000, which is quite different from the other datasets. Some of this behavior may be explained by the relatively low MI value, suggesting limited redundancy among the predictors, as well as middling L2 separability. Therefore, unlike the BORN dataset, the non-redundant predictors have lower predictive power, requiring a more complex prediction model, and thus more data, to improve performance. Because of the relatively favorable values of other variables (IF and df), the predicted sample size is not very high; however, the observed values are much higher.

Therefore, additional complexity metrics, which would be difficult to collect during the early stages of a study before data collection, can potentially improve the sample size prediction.

## Sensitivity analysis

There are two types of sensitivity analyses that are relevant to the sample size estimation model. The first pertains to sensitivity to a particular dataset that is used in its training. The second is sensitivity to the accuracy of the input values that characterize a dataset.

Table 7. Sample size estimates for our original 13 datasets using the estimation models in REF.<sup>63</sup> for random forest and XGBoost models

| Dataset | RF | XGB |
| --- | --- | --- |
| BORN | 89,961 | 202,410 |
| BSA | 6,004 | 59,595 |
| CALIFORNIA2007 | 4.8E+13 | 1,696,640,204 |
| CCHS | 6,714,146 | 1,409,297 |
| COVID | 186,712 | 281,171 |
| FAERS | 14,805,033,363 | 45,100,940 |
| FLORIDA2007 | 3E+15 | 10,920,225,797 |
| MIMIC-III | 1.59E+52 | 3.55E+26 |
| Nexoid | N/A<sup>a</sup> | N/A<sup>a</sup> |
| NEWYORK2007 | 5.96E+18 | 3.29E+11 |
| TEXAS | 209,326 | 294,405 |
| WASHINGTON2007 | 1.47E+25 | 2.47E+14 |
| WASHINGTON2008 | 1.50E+22 | 1.12E+13 |

The original paper did not have results for LGBM.

<sup>a</sup>One of the parameters required for using this estimator is the difference in performance between logistic regression and the ML model, and that is used as a measure of non-linearity. The estimator expects the ML model to always perform better. For the Nexoid dataset, logistic regression performed better than XGB, and therefore, this resulted in model misbehavior/failure.

With respect to sensitivity to the training dataset, Tables S15–S18 present the mALQE and mRE values after the removal of each training dataset. The mRE results show greater variability than the mALQE results, demonstrating higher sensitivity to individual datasets. For the mRE results, datasets such as COVID, FDA Adverse Event Reporting System (FAERS), WASHINGTON2007, and TEXAS had a sizable impact on the results when they were removed, indicating sensitivity to that performance metric. For example, the mRE for 80% certainty and 0.85 λ on the LGBM model changed from 16% to 77.56% for these datasets and from 56.2% to 83.42% for the 0.9 λ value. The mALQE results were less impacted by the datasets, demonstrating more robustness to the training data used for that metric. Notwithstanding the sensitivity to these specific training datasets, these results would not change the overall findings from our study.

The user of our sample size estimation model would need to provide three inputs: entr, number of df, and class imbalance. These values would be needed at an early stage of a study to determine how much data to collect.

The number of df (the number of categories for categorical variables) would be known a priori, as these would be defined as part of the study design (e.g., response categories in a questionnaire or diagnoses in a set of inclusion criteria). Plus, this information would be available from previous ML modeling work that used similar datasets in the domain, as it is almost always reported as part of descriptive statistics, and ML modeling reporting guidelines require that information to be reported (for example, see Klement and El Emam,<sup>65</sup> El Emam et al.,<sup>66</sup> and Collins et al.<sup>67</sup>).

Similarly, the class imbalance would be known from previous studies, and an analyst’s domain knowledge would indicate whether an outcome is rare or common. Such imbalance information is required as part of ML modeling reporting guidelines.<sup>65,67</sup>

Table 8. The projected values for complexity metrics for the 13 datasets

| Dataset | MI | L2 |
| --- | --- | --- |
| BORN | 0.002 | 0.054 |
| BSA | 0.241 | 0.273 |
| CALIFORNIA2007 | 0.191 | 0.189 |
| CCHS | 0.069 | 0.364 |
| COVID | 0.082 | 0.101 |
| FAERS | 0.708 | 0.070 |
| FLORIDA2007 | 0.129 | 0.182 |
| MIMIC-III | 0.028 | 0.115 |
| Nexoid | 0.002 | 0.196 |
| NEWYORK2007 | 0.299 | 0.172 |
| TEXAS | 0.05 | 0.259 |
| WASHINGTON2007 | 0.376 | 0.280 |
| WASHINGTON2008 | 0.182 | 0.213 |

However, the entr requires an approximate knowledge of the distribution of the variables. Instead, one needs to rely on previous studies to estimate it or data collected in a smaller feasibility study, which may lead to imprecision in its calculation. To examine this, we performed a post hoc sensitivity analysis to determine how much the predicted sample size using our calculator is affected by inaccuracies in the calculation of the entr.

We used 17 medium-sized datasets with binary outcomes<sup>69–85</sup> (a summary of these datasets is provided in Table S19) and calculated the estimates for entr, number of df, and IF based on the data. Using these values and our sample size calculator, we estimated the required sample size based on λ = 0.85 and a certainty of 0.8. Subsequently, we recalculated the predicted sample size but this time used values for standardized mean entropy that deviate from the original value by some amount. We measure the discrepancy in the sample size prediction as the percentage of relative error given by 100\*(nʹ − n)/n, where n and nʹ denote the calculated sample size when the current and deviated entropy value is used, respectively. Subsequently, we calculated an aggregate measure of discrepancy as the proportion of the datasets where the relative error does not exceed a prespecified value (10%, 25%, and 50%).

Table 9 presents the aggregate discrepancy for different values of standardized entropy deviation. For example, for a deviation of − 0.25 in the entr, 47% of the sample size estimates were within 10% of the value estimates with the correct entr. This means that approximately half the time, the sample size is within 10% of the actual estimated value if there was no error in calculating the entr value.

The table shows that medium-level deviation results in modest discrepancy for the sample size estimate. When the deviation of entr approaches ±0.5, the sample size estimates become less reliable. Therefore, the sample size estimator is robust to small to medium errors in the calculation of this parameter. However, analysts should still refer to prior studies to get the best approximation of the distribution of predictor variables in a dataset.

Table 9. Aggregate discrepancy (as the percentage of relative difference from the originally predicted value) for the calculated sample size, for different levels of deviation of the mean standardized entropy

<table><tr><td rowspan="2">Discrepancy</td><td colspan="6">Deviation in mean standardized entropy</td></tr><tr><td>-0.5</td><td>-0.25</td><td>-0.1</td><td>0.1</td><td>0.25</td><td>0.5</td></tr><tr><td>Median</td><td>48</td><td>2</td><td>0</td><td>-1</td><td>-1</td><td>-1</td></tr><tr><td>Within 10%</td><td>17.6</td><td>47</td><td>64.7</td><td>41.1</td><td>41.1</td><td>29.4</td></tr><tr><td>Within 25%</td><td>23.5</td><td>52.9</td><td>82.3</td><td>70.5</td><td>76.4</td><td>70.5</td></tr><tr><td>Within 50%</td><td>58.8</td><td>82.35</td><td>88.2</td><td>100</td><td>100</td><td>100</td></tr></table>

Detailed results of the discrepancy for each individual dataset are found in Table S20.

## Future work

The error we observe in our estimators may be a function of the heterogeneity of the datasets that we used in our study. This was a deliberate decision to ensure that the results would be applicable across a broad set of health domains. However, to the extent that heterogeneity affected model error, future work can follow the provided methodology to develop new sample size estimators that are suitable for more homogeneous datasets. This can be achieved by having more domain-specific datasets (e.g., many public health datasets) and, for each domain, developing a different sample size estimator that is specific. The development of a catalog of such specific sample size estimators would work best if there were sharp definitions of the domains so that an analyst can easily determine which estimator is most applicable.

Analysis of additional data complexity metrics that cannot be computed at the start of a study, before data collection, indicates that they may capture important data characteristics that impact sample size computation. These were not included in our model because they are not useful in a practical setting where decisions need to be made during study design. However, they do suggest further data complexity metrics that future work should attempt to estimate.

The concepts and methods presented in this study can be extended in future work to genetic data and imaging data to enable sample size calculations for these data modalities.

## Limitations

Our sample size calculator was developed using 13 large datasets. These datasets covered different situations, including public health, hospital discharge, ICUs, registry, adverse events, and health surveys. This heterogeneity arguably improves the generalizability of the results. However, this heterogeneity also likely caused the sensitivity of our results to the training datasets used, as assessed using the mRE. A more homogeneous set of data would provide sample size calculators that are tailored to specific domains and that would more completely capture potential non-linearities that appear in practice between the features and outcomes.

The sample characteristics, such as the entr, may need to be estimated from similar datasets. However, our sensitivity analysis indicates that the sample size calculator is tolerant of medium levels of imprecision in the calculation of entr.

## Ethics

This study was approved by the CHEO Research Institute Research Ethics Board protocol number 24/36X.

## RESOURCE AVAILABILITY

## Lead contact

Requests for further information and resources should be directed to and will be fulfilled by the lead contact, Khaled El Emam ([kelemam@ ehealthinformation.ca](mailto:kelemam@ehealthinformation.ca)).

## Materials availability

This study did not generate new unique reagents.

## Data and code availability

The following provides information on the availability of each of the datasets.

• BORN<sup>37</sup>: BORN collects Ontario’s prescribed perinatal, newborn, and child registry with the role of facilitating quality care for families across the province. It can be accessed through a data request at [https://bornontario.ca/en/data/data.aspx](https://bornontario.ca/en/data/data.aspx).

• Basic Stand Alone (BSA)<sup>36</sup>: the BSA inpatient claims dataset is about claim-level information, where each record is an inpatient claim incurred by a 5% sample of Medicare beneficiaries. The dataset is publicly available at [https://www.cms.gov/data-research/statistics-trends-and-reports/basic-stand-alone-medicare-claims-public-use-files/bsa-inpatient-claims-puf](https://www.cms.gov/data-research/statistics-trends-and-reports/basic-stand-alone-medicare-claims-public-use-files/bsa-inpatient-claims-puf).

• California, Florida, New York, and Washington State Inpatient Databases (SID)<sup>35</sup> Healthcare Cost and Utilization Project (HCUP) and Agency for Healthcare Research and Quality: these datasets contain the patient’s hospital discharge information for 2007 and 2008 and are available for purchase at [https://hcup-us.ahrq.gov/tech\_assist/centdist.jsp](https://hcup-us.ahrq.gov/tech_assist/centdist.jsp).

• CCHS<sup>31</sup>: CCHS data are Canadian population-level information concerning health status, health system utilization, and health determinants collected by Statistics Canada through a telephone survey. The availability of CCHS data is restricted and requires an access request at [https://www150.statcan.gc.ca/n1/pub/82-620-m/2005001/4144189-eng.htm](https://www150.statcan.gc.ca/n1/pub/82-620-m/2005001/4144189-eng.htm).

• COVID-19<sup>30</sup>: the COVID-19 dataset collects Canadian health records of COVID-19 gathered by the Public Health Agency of Canada and is available at Esri Canada ([https://resources-covid19canada.hub.arcgis.com/](https://resources-covid19canada.hub.arcgis.com/)).

• FAERS<sup>33</sup>: FAERS is a database comprising information on adverse event and medication error reports submitted to the FDA and can be downloaded at [https://open.fda.gov/data/faers/](https://open.fda.gov/data/faers/).

• MIMIC-III<sup>38</sup>: MIMIC-III is a large database that contains deidentified health-related data associated with over 40,000 patients who stayed in critical care units of the Beth Israel Deaconess Medical Center between 2001 and 2012. Access to the MIMIC database is granted upon signing a data use agreement with PhysioNet at [https://physionet.org/content/mimiciii/1.4/](https://physionet.org/content/mimiciii/1.4/).

• COVID-19 Survival (Nexoid)<sup>32</sup>: the COVID-19 survival dataset comprises web-based survey data collected by a company called Nexoid in the UK. It is publicly available at [https://www.covid19survivalcalculator.com/en/download](https://www.covid19survivalcalculator.com/en/download).

• Texas Hospital Discharge<sup>34</sup>: the TEXAS dataset contains the patient’s hospital discharge information from Texas and is available at (may require a fee) [https://www.dshs.texas.gov/center-health-statistics/chs-data-sets-reports/texas-health-care-information-collection/health-data-researcher-information/texas-inpatient-public-use](https://www.dshs.texas.gov/center-health-statistics/chs-data-sets-reports/texas-health-care-information-collection/health-data-researcher-information/texas-inpatient-public-use).

The code used in this analysis can be accessed as follows.

• The ML modeling was performed using the R sdgm package available from [https://osf.io/DCJM6](https://osf.io/DCJM6).<sup>56</sup>

• The R code for applying the sample size estimation models on a new dataset is available from [https://osf.io/7bs8q/](https://osf.io/7bs8q/).<sup>61</sup>

## ACKNOWLEDGMENTS

The authors thank Fida Dankar for reviewing an earlier version of this manuscript. This research is funded by the Canada Research Chairs Program through the Canadian Institutes of Health Research, Discovery Grant RGPIN-2022-04811 from the Natural Sciences and Engineering Research Council of Canada, and the Canadian Children Inflammatory Bowel Disease Network.

## AUTHOR CONTRIBUTIONS

Conceptualization and design, N.M., K.E.E., and D.L.; analysis, simulations, and drafting of the initial version of the article, N.M., K.E.E., and D.L.; reviewing and revising the article, N.M., K.E.E., and D.L.; drafting the manuscript, N.M., K.E.E., and D.L.; review and editing, N.M., K.E.E., D.L., and T.W.

## DECLARATION OF INTERESTS

At the time of writing, K.E.E. was the Scholar-in-Residence at the Office of the Information and Privacy Commissioner of Ontario.

## SUPPLEMENTAL INFORMATION

Supplemental information can be found online at [https://doi.org/10.1016/j.patter.2026.101498](https://doi.org/10.1016/j.patter.2026.101498).

Received: December 24, 2024 Revised: May 14, 2025 Accepted: February 3, 2026 Published: March 26, 2026

## REFERENCES

1. Szucs, D., and Ioannidis, J.P.A. (2017). Empirical assessment of published effect sizes and power in the recent cognitive neuroscience and psychology literature. PLoS Biol. 15, e2000797. [https://doi.org/10.1371/journal.pbio.2000797](https://doi.org/10.1371/journal.pbio.2000797).

2. Riley, R.D., and Collins, G.S. (2023). Stability of clinical prediction models developed using statistical or machine learning methods. Biom. J. 65, 2200302. [https://doi.org/10.1002/bimj.202200302](https://doi.org/10.1002/bimj.202200302).

3. Riley, R.D., Ensor, J., Snell, K.I.E., Archer, L., Whittle, R., Dhiman, P., Alderman, J., Liu, X., Kirton, L., Manson-Whitton, J., et al. (2025). Importance of sample size on the quality and utility of AI-based prediction models for healthcare. Lancet Digit. Health 7, 100857. [https://doi.org/10.1016/j.landig.2025.01.013](https://doi.org/10.1016/j.landig.2025.01.013).

4. van der Ploeg, T., Austin, P.C., and Steyerberg, E.W. (2014). Modern modelling techniques are data hungry: a simulation study for predicting dichotomous endpoints. BMC Med. Res. Methodol. 14, 137. [https://doi.org/10.1186/1471-2288-14-137](https://doi.org/10.1186/1471-2288-14-137).

5. Zantvoort, K., Nacke, B., Gö rlich, D., Hornstein, S., Jacobi, C., and Funk, B. (2024). Estimation of minimal data sets sizes for machine learning pre-dictions in digital mental health interventions. npj Digit. Med. 7, 1–10. [https://doi.org/10.1038/s41746-024-01360-w](https://doi.org/10.1038/s41746-024-01360-w).

6. Halpern, S.D., Karlawish, J.H.T., and Berlin, J.A. (2002). The Continuing Unethical Conduct of Underpowered Clinical Trials. JAMA 288, 358–362. [https://doi.org/10.1001/jama.288.3.358](https://doi.org/10.1001/jama.288.3.358).

7. [Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (L. Erlbaum Associates)](http://refhub.elsevier.com/S2666-3899%2826%2900007-3/sref7).

8. Koppe, G., Meyer-Lindenberg, A., and Durstewitz, D. (2021). Deep learning for small and big data in psychiatry. Neuropsychopharmacol 46, 176–190. [https://doi.org/10.1038/s41386-020-0767-z](https://doi.org/10.1038/s41386-020-0767-z).

9. Andaur Navarro, C.L., Damen, J.A.A., van Smeden, M., Takada, T., Nijman, S.W.J., Dhiman, P., Ma, J., Collins, G.S., Bajpai, R., Riley, R.D., et al. (2023). Systematic review identifies the design and methodological conduct of studies on machine learning-based prediction models.

J. Clin. Epidemiol. 154, 8–22. [https://doi.org/10.1016/j.jclinepi.2022.11.015](https://doi.org/10.1016/j.jclinepi.2022.11.015).

10. Luedtke, A., Sadikova, E., and Kessler, R.C. (2019). Sample Size Requirements for Multivariate Models to Predict Between-Patient Differences in Best Treatments of Major Depressive Disorder. Clin. Psychol. Sci. 7, 445–461. [https://doi.org/10.1177/2167702618815466](https://doi.org/10.1177/2167702618815466).

11. Figueroa, R.L., Zeng-Treitler, Q., Kandula, S., and Ngo, L.H. (2012). Predicting sample size required for classification performance. BMC Med. Inform. Decis. Mak. 12, 8. [https://doi.org/10.1186/1472-6947-12-8](https://doi.org/10.1186/1472-6947-12-8).

12. Mukherjee, S., Tamayo, P., Rogers, S., Rifkin, R., Engle, A., Campbell, C., Golub, T.R., and Mesirov, J.P. (2003). Estimating Dataset Size Requirements for Classifying DNA Microarray Data. J. Comput. Biol. 10, 119–142. [https://doi.org/10.1089/106652703321825928](https://doi.org/10.1089/106652703321825928).

13. Raudys, S.J., and Jain, A.K. (1990). Small sample size effects in statistical pattern recognition: recommendations for practitioners and open problems. In [1990] Proceedings. 10th International Conference on Pattern Recognition (IEEE Comput. Soc. Press), pp. 417–423. [https://doi.org/10.1109/ICPR.1990.118138](https://doi.org/10.1109/ICPR.1990.118138).

14. Larracy, R., Phinyomark, A., and Scheme, E. (2021). Machine Learning Model Validation for Early Stage Studies with Small Sample Sizes. In 2021 43rd Annual International Conference of the IEEE Engineering in Medicine & Biology Society (EMBC) (IEEE), pp. 2314–2319. [https://doi.org/10.1109/EMBC46164.2021.9629697](https://doi.org/10.1109/EMBC46164.2021.9629697).

15. Vabalas, A., Gowen, E., Poliakoff, E., and Casson, A.J. (2019). Machine learning algorithm validation with a limited sample size. PLoS One 14, e0224365. [https://doi.org/10.1371/journal.pone.0224365](https://doi.org/10.1371/journal.pone.0224365).

16. Fukunaga, K., and Hayes, R.R. (1989). Effects of sample size in classifier design. IEEE Trans. Pattern Anal. Machine Intell. 11, 873–885. [https://doi.org/10.1109/34.31448](https://doi.org/10.1109/34.31448).

17. D’souza, R.N., Huang, P.-Y., and Yeh, F.-C. (2020). Structural Analysis and Optimization of Convolutional Neural Networks with a Small Sample Size. Sci. Rep. 10, 834. [https://doi.org/10.1038/s41598-020-57866-2](https://doi.org/10.1038/s41598-020-57866-2).

18. Balki, I., Amirabadi, A., Levman, J., Martel, A.L., Emersic, Z., Meden, B., Garcia-Pedrero, A., Ramirez, S.C., Kong, D., Moody, A.R., and Tyrrell, P.N. (2019). Sample-Size Determination Methodologies for Machine Learning in Medical Imaging Research: A Systematic Review. Can. Assoc. Radiol. J. 70, 344–353. [https://doi.org/10.1016/j.carj.2019.06.002](https://doi.org/10.1016/j.carj.2019.06.002).

19. Beleites, C., Neugebauer, U., Bocklitz, T., Krafft, C., and Popp, J. (2013). Sample size planning for classification models. Anal. Chim. Acta 760, 25–33. [https://doi.org/10.1016/j.aca.2012.11.007](https://doi.org/10.1016/j.aca.2012.11.007).

20. Acharjee, A., Larkman, J., Xu, Y., Cardoso, V.R., and Gkoutos, G.V. (2020). A random forest based biomarker discovery and power analysis framework for diagnostics research. BMC Med. Genomics 13, 178. [https://doi.org/10.1186/s12920-020-00826-6](https://doi.org/10.1186/s12920-020-00826-6).

21. Tsegaye, B., Snell, K.I.E., Archer, L., Kirtley, S., Riley, R., Sperrin, M., van Calster, B., Collins, G., and Dhiman, P. (2024). Larger Sample Sizes are Needed When Developing a Clinical Prediction Model Using Machine Learning in Oncology: Methodological Systematic Review. Preprint at (Social Science Research Network). [https://doi.org/10.2139/ssrn.4816525](https://doi.org/10.2139/ssrn.4816525).

22. Dhiman, P., Ma, J., Andaur Navarro, C.L., Speich, B., Bullock, G., Damen, J.A.A., Hooft, L., Kirtley, S., Riley, R.D., Van Calster, B., et al. (2022). Methodological conduct of prognostic prediction models developed using machine learning in oncology: a systematic review. BMC Med. Res. Methodol. 22, 101–116. [https://doi.org/10.1186/s12874-022-01577-x](https://doi.org/10.1186/s12874-022-01577-x).

23. van Smeden, M., Moons, K.G., de Groot, J.A., Collins, G.S., Altman, D.G., Eijkemans, M.J., and Reitsma, J.B. (2019). Sample size for binary logistic prediction models: Beyond events per variable criteria. Stat. Methods Med. Res. 28, 2455–2474. [https://doi.org/10.1177/0962280218784726](https://doi.org/10.1177/0962280218784726).

24. Cai, Y.-Q., Gong, D.-X., Tang, L.-Y., Cai, Y., Li, H.-J., Jing, T.-C., Gong, M., Hu, W., Zhang, Z.-W., Zhang, X., and Zhang, G.W. (2024). Pitfalls in Developing Machine Learning Models for Predicting Cardiovascular Diseases: Challenge and Solutions. J. Med. Internet Res. 26, e47645. [https://doi.org/10.2196/47645](https://doi.org/10.2196/47645).

25. Harrell, F.E. (2015). Regression Modeling Strategies: With Applications to Linear Models, Logistic and Ordinal Regression, and Survival Analysis (Springer International Publishing). [https://doi.org/10.1007/978-3-319-19425-7](https://doi.org/10.1007/978-3-319-19425-7).

26. Riley, R.D., Ensor, J., Snell, K.I.E., Harrell, F.E., Martin, G.P., Reitsma, J.B., Moons, K.G.M., Collins, G., and van Smeden, M. (2020). Calculating the sample size required for developing a clinical prediction model. BMJ 368, m441. [https://doi.org/10.1136/bmj.m441](https://doi.org/10.1136/bmj.m441).

27. Infante, G., Miceli, R., and Ambrogi, F. (2023). Sample size and predictive performance of machine learning methods with survival data: A simulation study. Stat. Med. 42, 5657–5675. [https://doi.org/10.1002/sim.9931](https://doi.org/10.1002/sim.9931).

28. Carriero, A., Luijken, K., de Hond, A., Moons, K.G.M., van Calster, B., and van Smeden, M. (2025). The Harms of Class Imbalance Corrections for Machine Learning Based Prediction Models: A Simulation Study. Stat. Med. 44, e10320. [https://doi.org/10.1002/sim.10320](https://doi.org/10.1002/sim.10320).

29. Goldenholz, D.M., Sun, H., Ganglberger, W., and Westover, M.B. (2023). Sample Size Analysis for Machine Learning Clinical Validation Studies. Biomedicines 11, 685. [https://doi.org/10.3390/biomedicines11030685](https://doi.org/10.3390/biomedicines11030685).

30. Esri Canada (2023). Canadian health records of COVID-19 gathered by the Public Health Agency of Canada. [https://resources-covid19canada.hub.arcgis.com/](https://resources-covid19canada.hub.arcgis.com/).

31. Canadian Community Health Survey (2021). Statistics Canada. [https://www150.statcan.gc.ca/n1/pub/82-620-m/2005001/4144189-eng.htm](https://www150.statcan.gc.ca/n1/pub/82-620-m/2005001/4144189-eng.htm).

32. Nexoid (2021). COVID-19 survival dataset. [https://www.covid19survivalcalculator.com/en/download](https://www.covid19survivalcalculator.com/en/download).

33. FDA Adverse Event Reporting System (2018). Database comprising information on adverse event and medication error reports submitted to FDA. [https://open.fda.gov/data/faers/](https://open.fda.gov/data/faers/).

34. Texas Inpatient Public Use Data File (2025). Patient hospital discharge information from Texas hospitals. [https://www.dshs.texas.gov/center-health-statistics/chs-data-sets-reports/texas-health-care-information-collection/health-data-researcher-information/texas-inpatient-public-use](https://www.dshs.texas.gov/center-health-statistics/chs-data-sets-reports/texas-health-care-information-collection/health-data-researcher-information/texas-inpatient-public-use).

35. Healthcare Cost and Utilization Project (HCUP), Agency for Healthcare Research and Quality (2025). California, Florida, New York, and Washington State Inpatient Databases (SID). [https://hcup-us.ahrq.gov/tech\_assist/centdist.jsp](https://hcup-us.ahrq.gov/tech_assist/centdist.jsp).

36. Centers for Medicare & Medicaid Services (CMS) (2025). Basic Stand Alone (BSA) Inpatient Claims Public Use File (PUF). [https://www.cms.gov/data-research/statistics-trends-and-reports/basic-stand-alone-medicare-claims-public-use-files/bsa-inpatient-claims-puf](https://www.cms.gov/data-research/statistics-trends-and-reports/basic-stand-alone-medicare-claims-public-use-files/bsa-inpatient-claims-puf).

37. Better Outcomes Registry & Network (BORN) Ontario (2021). Data Resource Profile: Better Outcomes Registry & Network (BORN) Ontario. Int. J. Epidemiol. 50, 1416–1425. [https://doi.org/10.1093/ije/dyab033](https://doi.org/10.1093/ije/dyab033).

38. Johnson, A.E.W., Pollard, T.J., Shen, L., Lehman, L.W.H., Feng, M., Ghassemi, M., Moody, B., Szolovits, P., Celi, L.A., and Mark, R.G. (2016). MIMIC-III, a freely accessible critical care database. Sci. Data 3, 160035. [https://doi.org/10.1038/sdata.2016.35](https://doi.org/10.1038/sdata.2016.35).

39. McNamara, M.E., Zisser, M., Beevers, C.G., and Shumake, J. (2022). Not just ‘‘big’’ data: Importance of sample size, measurement error, and uninformative predictors for developing prognostic models for digital interventions. Behav. Res. Ther. 153, 104086. [https://doi.org/10.1016/j.brat.2022.104086](https://doi.org/10.1016/j.brat.2022.104086).

40. Guo, Y., Graber, A., McBurney, R.N., and Balasubramanian, R. (2010). Sample size and statistical power considerations in high-dimensionality data settings: a comparative study of classification algorithms. BMC Bioinf. 11, 447. [https://doi.org/10.1186/1471-2105-11-447](https://doi.org/10.1186/1471-2105-11-447).

41. Jacobucci, R., and Grimm, K.J. (2020). Machine Learning and Psychological Research: The Unexplored Effect of Measurement. Perspect. Psychol. Sci. 15, 809–816. [https://doi.org/10.1177/1745691620902467](https://doi.org/10.1177/1745691620902467).

42. Assel, M., Sjoberg, D.D., and Vickers, A.J. (2017). The Brier score does not evaluate the clinical utility of diagnostic tests or prediction models. Diagn. Progn. Res. 1, 19. [https://doi.org/10.1186/s41512-017-0020-3](https://doi.org/10.1186/s41512-017-0020-3).

43. Kattan, M.W., and Gerds, T.A. (2018). The index of prediction accuracy: an intuitive measure useful for evaluating risk prediction models. Diagn. Progn. Res. 2, 7. [https://doi.org/10.1186/s41512-018-0029-2](https://doi.org/10.1186/s41512-018-0029-2).

44. Rousset, A., Dellamonica, D., Menuet, R., Lira Pineda, A., Sabatine, M.S., Giugliano, R.P., Trichelair, P., Zaslavskiy, M., and Ricci, L. (2022). Can machine learning bring cardiovascular risk assessment to the next level? Eur. Heart J. Digit. Health 3, 38–48. [https://doi.org/10.1093/ehjdh/ztab093](https://doi.org/10.1093/ehjdh/ztab093).

45. Weng, S.F., Reps, J., Kai, J., Garibaldi, J.M., and Qureshi, N. (2017). Can machine-learning improve cardiovascular risk prediction using routine clinical data? PLoS One 12, e0174944. [https://doi.org/10.1371/journal.pone.0174944](https://doi.org/10.1371/journal.pone.0174944).

46. Akyea, R.K., Qureshi, N., Kai, J., and Weng, S.F. (2020). Performance and clinical utility of supervised machine-learning approaches in detecting familial hypercholesterolaemia in primary care. npj Digit. Med. 3, 142–149. [https://doi.org/10.1038/s41746-020-00349-5](https://doi.org/10.1038/s41746-020-00349-5).

47. Desai, R.J., Wang, S.V., Vaduganathan, M., Evers, T., and Schneeweiss, S. (2020). Comparison of Machine Learning Methods With Traditional Models for Use of Administrative Claims With Electronic Medical Records to Predict Heart Failure Outcomes. JAMA Netw. Open 3, e1918962. [https://doi.org/10.1001/jamanetworkopen.2019.18962](https://doi.org/10.1001/jamanetworkopen.2019.18962).

48. Li, Y.M., Jiang, L.C., He, J.J., Jia, K.Y., Peng, Y., and Chen, M. (2020). Machine Learning to Predict the 1-Year Mortality Rate After Acute Anterior Myocardial Infarction in Chinese Patients. TCRM 16, 1–6. [https://doi.org/10.2147/TCRM.S236498](https://doi.org/10.2147/TCRM.S236498).

49. Shwartz-Ziv, R., and Armon, A. (2022). Tabular data: Deep learning is not all you need. Inf. Fusion 81, 84–90. [https://doi.org/10.1016/j.inffus.2021.11.011](https://doi.org/10.1016/j.inffus.2021.11.011).

50. [Grinsztajn, L., Oyallon, E., and Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? Adv. Neural Inf. Process. Syst. 35, 507–520](http://refhub.elsevier.com/S2666-3899%2826%2900007-3/sref50).

51. Snoek, J., Larochelle, H., and Adams, R.P. (2012). Practical Bayesian optimization of machine learning algorithms. In Proceedings of the 25th International Conference on Neural Information Processing Systems - Volume 2 NIPS’12 (Curran Associates Inc.), pp. 2951–2959. [https://papers.nips.cc/paper\_files/paper/2012/hash/05311655a15b75fab86956663e1819cd-Abstract.html](https://papers.nips.cc/paper_files/paper/2012/hash/05311655a15b75fab86956663e1819cd-Abstract.html).

52. E. Bartz, T. Bartz-Beielstein, M. Zaefferer, and O. Mersmann, eds. (2023). Hyperparameter Tuning for Machine and Deep Learning with R: A Practical Guide (Springer Nature). [https://doi.org/10.1007/978-981-19-5170-1](https://doi.org/10.1007/978-981-19-5170-1).

53. Bischl, B., Binder, M., Lang, M., Pielok, T., Richter, J., Coors, S., Thomas, J., Ullmann, T., Becker, M., Boulesteix, A.-L., et al. (2023). Hyperparameter optimization: Foundations, algorithms, best practices, and open challenges. WIREs Data Min. Knowl. 13, e1484. [https://doi.org/10.1002/widm.1484](https://doi.org/10.1002/widm.1484).

54. [Binder, M., Pfisterer, F., and Bischl, B. (2020). Collecting Empirical Data About Hyperparameters for Data Driven AutoML. In 7th ICML Workshop on Automated Machine Learning](http://refhub.elsevier.com/S2666-3899%2826%2900007-3/sref54).

55. Johnson, J.M., and Khoshgoftaar, T.M. (2021). Medical Provider Embeddings for Healthcare Fraud Detection. SN Comput. Sci. 2, 276. [https://doi.org/10.1007/s42979-021-00656-y](https://doi.org/10.1007/s42979-021-00656-y).

56. El Emam, K., Pilgram, L., and Liu, D. Sdgm Machine Learning R Package. OSF. [https://doi.org/10.17605/OSF.IO/DCJM6](https://doi.org/10.17605/OSF.IO/DCJM6).

57. Bouwmeester, W., Zuithoff, N.P.A., Mallett, S., Geerlings, M.I., Vergouwe, Y., Steyerberg, E.W., Altman, D.G., and Moons, K.G.M. (2012). Reporting and Methods in Clinical Prediction Research: A Systematic Review. PLoS Med. 9, 1–12. [https://doi.org/10.1371/journal.pmed.1001221](https://doi.org/10.1371/journal.pmed.1001221).

58. Botchkarev, A. (2019). Performance Metrics (Error Measures) in Machine Learning Regression, Forecasting and Prognostics: Properties and Typology. IJIKM 14. 045–076. [https://doi.org/10.28945/4184](https://doi.org/10.28945/4184).

59. Morley, S.K., Brito, T.V., and Welling, D.T. (2018). Measures of Model Performance Based On the Log Accuracy Ratio. Space Weather 16, 69–88. [https://doi.org/10.1002/2017SW001669](https://doi.org/10.1002/2017SW001669).

60. Yu, S., Eder, B., Dennis, R., Chu, S.-H., and Schwartz, S.E. (2006). New unbiased symmetric metrics for evaluation of air quality models. Atmos. Sci. Lett. 7, 26–34. [https://doi.org/10.1002/asl.125](https://doi.org/10.1002/asl.125).

61. Mitsakakis, N., Liu, D., and El Emam, K. Sample Size Calculation for Training Ensemble Machine Learning Models on Health Data. OSF. [https://doi.org/10.17605/OSF.IO/7BS8Q](https://doi.org/10.17605/OSF.IO/7BS8Q).

62. Sowkarthika, B., Gyanchandani, M., Wadhvani, R., and Shukla, S. (2024). Data complexity measures for classification of a multi-concept dataset. Multimed Tools Appl 84, 571–602. [https://doi.org/10.1007/s11042-024-18965-8](https://doi.org/10.1007/s11042-024-18965-8).

63. Silvey, S., and Liu, J. (2024). Sample Size Requirements for Popular Classification Algorithms in Tabular Clinical Data: Empirical Study. J. Med. Internet Res. 26, e60231. [https://doi.org/10.2196/60231](https://doi.org/10.2196/60231).

64. Health Canada, US Federal Drug Agency, and Medicines and Healthcare products Regulatory Agency (2021). Good Machine Learning Practice for Medical Device Development: Guiding principles. [https://www.canada.ca/en/health-canada/services/drugs-health-products/medical-devices/good-machine-learning-practice-medical-device-development.html](https://www.canada.ca/en/health-canada/services/drugs-health-products/medical-devices/good-machine-learning-practice-medical-device-development.html).

65. Klement, W., and El Emam, K. (2023). Consolidated Reporting Guidelines for Prognostic and Diagnostic Machine Learning Modeling Studies: Development and Validation. J. Med. Internet Res. 25, e48763. [https://doi.org/10.2196/48763](https://doi.org/10.2196/48763).

66. El Emam, K., Klement, W., and Malin, B. (2023). Reporting and Methodological Observations on Prognostic and Diagnostic Machine Learning Studies. JMIR 2, e47995. [https://doi.org/10.2196/47995](https://doi.org/10.2196/47995).

67. Collins, G.S., Moons, K.G.M., Dhiman, P., Riley, R.D., Beam, A.L., Van Calster, B., Ghassemi, M., Liu, X., Reitsma, J.B., van Smeden, M., et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical pre-diction models that use regression or machine learning methods. BMJ 385, e078378. [https://doi.org/10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378).

68. Liu, D., Kababji, S.E., Mitsakakis, N., Pilgram, L., Walters, T., Clemons, M., Pond, G., El-Hussuna, A., and Emam, K.E. (2025). Synthetic Data Generation for Augmenting Small Samples. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2501.18741](https://doi.org/10.48550/arXiv.2501.18741).

69. Heart Disease (1989). Dataset for predicting heart disease presence. UCI Machine Learning Repository. [https://doi.org/10.24432/C52P4X](https://doi.org/10.24432/C52P4X).

70. Breast Cancer Wisconsin (1993). Breast cancer diagnostic dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).

71. Chronic Kidney Disease (2015). Kidney disease prediction dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C5G020](https://doi.org/10.24432/C5G020).

72. Breast Cancer Coimbra (2018). Diagnostic Coimbra breast cancer dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C52P59](https://doi.org/10.24432/C52P59).

73. Breast Cancer (1988). Breast cancer prediction dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C51P4M](https://doi.org/10.24432/C51P4M).

74. EEG Eye State (2013). EEG measurement dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C57G7J](https://doi.org/10.24432/C57G7J).

75. Adult (1996). Adult income classification dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C5XW20](https://doi.org/10.24432/C5XW20).

76. Bank note (2012). Bank note dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C55P57](https://doi.org/10.24432/C55P57).

77. Titanic Survival (1912). Titanic Survival Prediction Dataset (Kaggle). [https://www.kaggle.com/datasets/hesh97/titanicdataset-traincsv](https://www.kaggle.com/datasets/hesh97/titanicdataset-traincsv).

78. Stroke (2023). Stroke Prediction Dataset (OSF). [https://doi.org/10.17605/OSF.IO/7BS8Q](https://doi.org/10.17605/OSF.IO/7BS8Q).

79. Colposcopy/green (2017). Digital Colposcopy (green) dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C5C022](https://doi.org/10.24432/C5C022).

80. Colposcopy/hinselmann (2017). Digital Colposcopy (hinselmann) dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C5C022](https://doi.org/10.24432/C5C022).

81. Colposcopy/schiller(2017). Digital Colposcopy (schiller) dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C5C022](https://doi.org/10.24432/C5C022).

82. Thoracic Surgery (2014). Post-operative life expectancy classification pre-diction dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C5Z60N](https://doi.org/10.24432/C5Z60N).

83. Diabetic Retinopathy Debrecen (2014). Diabetic retinopathy prediction dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C5XP4P](https://doi.org/10.24432/C5XP4P).

84. Z-Alizadeh Sani (2013). Coronary artery disease prediction dataset. UCI Machine Learning Repository. [https://doi.org/10.24432/C5Q31T](https://doi.org/10.24432/C5Q31T).

85. Pima Indians Diabetes (1988). Diabetes dataset from Pima Indians (OSF). [https://doi.org/10.17605/OSF.IO/7BS8Q](https://doi.org/10.17605/OSF.IO/7BS8Q).