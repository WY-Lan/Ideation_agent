## Patterns

# IoT-LLM: A framework for enhancing large language model reasoning from real-world sensor data

## Highlights

• Introduces IoT-LLM, a unified framework for reasoning over heterogeneous sensor data

• Combines multi-modal preprocessing, expert knowledge retrieval, and chain-of-thought reasoning

• Demonstrates strong generalization across five IoT domains, from human activity to industry

• Enables interpretable, expert-level understanding for safer and more transparent AI systems

## Authors

Tuo An, Yunjiao Zhou, Han Zou, Jianfei Yang

## Correspondence

[jianfei.yang@ntu.edu.sg](mailto:jianfei.yang@ntu.edu.sg)

## In brief

IoT-LLM enables language models to understand and reason about the physical world through real-world sensors. By converting diverse signals, such as motion and electrocardiography data, into meaningful insights, it bridges data and understanding, advancing explainable and human-aware intelligence for future embodied AI.

**Article**

# IoT-LLM: A framework for enhancing large language model reasoning from real-world sensor data

Tuo An,<sup>1</sup> Yunjiao Zhou,<sup>2</sup> Han Zou,<sup>1</sup> and Jianfei Yang<sup>1,2,3</sup>,\*

<sup>1</sup>MARS Lab, School of Mechanical and Aerospace Engineering, Nanyang Technological University, Singapore 639798, Singapore <sup>2</sup>School of Electrical and Electronics Engineering, Nanyang Technological University, Singapore 639798, Singapore <sup>3</sup>Lead contact

\*Correspondence: [jianfei.yang@ntu.edu.sg](mailto:jianfei.yang@ntu.edu.sg)

[https://doi.org/10.1016/j.patter.2025.101429](https://doi.org/10.1016/j.patter.2025.101429)

**THE BIGGER PICTURE** The physical world is rapidly becoming digitized through billions of sensors embedded in homes, cities, factories, and healthcare systems. However, most Internet of Things (IoT) applications remain narrowly programmed. They can collect large amounts of data but cannot truly understand what those data mean. At the same time, large language models (LLMs) show impressive reasoning and communication abilities but lack direct access to the sensory world. IoT-LLM unites these two domains by enabling LLMs to interpret and reason about real-world sensor signals, moving us toward embodied AI. This transformation from raw measurement to semantic understanding represents an important step in how machines perceive and explain their environment. Beyond technical performance, IoT-LLM contributes to a broader goal of human-centered AI. It supports systems that can describe, justify, and adapt their behavior based on context. By turning sensor data into reasoning, IoT-LLM provides a foundation for more intelligent, interpretable, and collaborative technologies across healthcare, industry, and daily life.

## SUMMARY

Large language models (LLMs) excel in textual tasks but often struggle with physical-world reasoning tasks. Inspired by human cognition—where perception is fundamental to reasoning—we explore augmenting LLMs with enhanced perception abilities using Internet of Things (IoT) data and pertinent knowledge. In this work, we systematically study LLMs’ capability to address IoT-sensory tasks, by augmenting their perception and knowledge base, and then propose a unified framework, IoT-LLM, to enhance such capability. In IoT-LLM, we customize three steps: preprocessing IoT data into suitable formats, expanding LLMs’ knowledge via IoT-oriented retrieval-augmented generation, and activating LLMs’ commonsense knowledge through chain-of-thought prompting. We design a benchmark comprising five real-world tasks with varying data types and reasoning complexities to evaluate the performance of IoT-LLM. Experimental results reveal that IoT-LLM significantly improves the performance of IoT-sensory task reasoning of LLMs, with models such as GPT-4o-mini showing a 49.4% average improvement over previous methods.

## INTRODUCTION

Recent advances in large generative models have showcased their exceptional performance and versatility in handling complex tasks across textual and visual domains, as evidenced by the GPT series<sup>1–4</sup> and visual generation models.<sup>5–8</sup> Given that current large language models (LLMs) possess extensive commonsense and world knowledge, they are promising candidates to serve as the core foundation for embodied AI tasks. In this context, enabling LLMs to accurately perceive and understand the physical world is fundamental to the future development of embodied AI and robotics. For example, by leveraging

LLMs as base models and further training them with robotics data, it is possible to develop a unified vision-language-action (VLA) model capable of handling a wide range of robotics tasks, such as daily household activities.<sup>9–11</sup> However, these models could occasionally generate outputs that are physically implausible, often referred to as ‘‘hallucinations.’’<sup>12,13</sup> Even advanced video generation models, e.g., Sora,<sup>14</sup> are susceptible to producing animations that contravene fundamental physical laws, such as a video clip containing a tipping water glass that appears to defy gravity. These observations suggest that generative models may not really comprehend and apply physical laws of the physical world as accurately as humans when acting as world simulators. This has renewed interest in research on the world model that focuses on understanding and modeling the physical world in a brain-like manner.15–17

![](images/page_2_image_2.jpg)

Figure 1. Inspired by human cognitive science, we augment LLMs with physical world perception from IoT data Furthermore, by retrieving pertinent knowledge about IoT tasks, we enhance the reasoning capabilities of LLMs in executing real-world applications.

Unlike LLMs that map descriptions of the physical world to a latent space and perform reasoning by predicting the text sequence according to the probability, research on human cognitive science illustrates a different mechanism. The human brain comprises multiple mutually functional areas, of which the important components include the temporal and occipital lobes for perception and the frontal cortex for reasoning.<sup>18–21</sup> Notably, perception is the primary mechanism through which information about the physical world is acquired, and then effective reasoning is inherently dependent on accurate perception. However, in LLMs, the physical world is only ‘‘perceived’’ through natural language, i.e., concepts and words in the semantic space, which denotes an indirect representation and abstraction of the physical world. A recent study in Nature shows that language primarily serves as a tool for communication rather than a mechanism for cognition,<sup>22</sup> implying that reasoning about physical-world states and dynamics using language alone without grounding in sensory, numerical, or temporal signals is inherently limited. To enable LLMs with better reasoning capability in the real world, perception is highly demanded. Recent research on vision language models (VLMs) builds the connection between visual perception and languages,<sup>23</sup> yet vision is only one of the various perceptual modalities. Many aspects of the physical world are still not perceived by existing LLMs.

We draw inspiration from human cognition, which integrates perception and reasoning with domain knowledge. Humans perceive the world through sensory organs (e.g., eyes and ears), while Internet of Things (IoT) sensors serve as analogous ‘‘sensory organs’’ for machines, capturing physical-world data for automation. Since the first IoT sensor was introduced in the 1980s to monitor Coke machine inventories,<sup>24</sup> these sensors have become essential for modeling the physical environment. Humans further process perception data using domain knowledge acquired through experience and education. Similarly, LLMs can leverage in-context learning to integrate domain knowledge about the physical world and IoT sensors, enhancing their reasoning capabilities. As illustrated in Figure 1, we hypothesize that combining IoT-enabled perception data with relevant knowledge can enable LLMs to tackle complex real-world tasks. In this work, we aim to explore three key questions: (1) what types of real-world tasks can LLMs perform using IoT-enabled perception? (2) How can LLM capabilities be further enhanced for such tasks? (3) Do LLMs truly comprehend perception data and apply knowledge effectively to solve real-world problems?

Previous studies have primarily shown the viability of using LLMs for IoT-sensory task reasoning,<sup>25,26</sup> but we find that these studies are not carefully scrutinized. (1) These studies only focus on specific tasks, such as R-peak identification and action recognition. The choices of tasks are not comprehensive, thus lacking a benchmark to evaluate the performance of the methods. (2) They directly input raw IoT data into LLMs for reasoning, but LLMs are not good at processing dense numerical data and calculations.<sup>27,28</sup> (3) They only evaluate their effectiveness on closed-source LLMs and lack a comprehensive study of benchmarking open-source LLMs with different parameter sizes. (4) While some of them also incorporate external domain knowledge to aid LLMs in task handling, they rely on expert-designed knowledge, which is costly, time consuming, and challenging to adapt to additional tasks due to the need for bespoke expert input.

To bridge this gap and address the proposed questions, we conduct a comprehensive study on leveraging LLMs for various IoT tasks in the physical world. First, we evaluate LLMs’ ability to handle IoT classification and regression challenges by introducing a unified benchmark comprising five representative IoTsensory tasks: human activity recognition (HAR), industrial anomaly detection, heartbeat anomaly detection, WiFi-based human sensing, and indoor localization. These tasks encompass a wide range of domains, including daily life, industrial applications, and healthcare, with varying degrees of complexity. The datasets involved cover not only common modalities, such as inertial measurement unit (IMU) readings and industrial sensor measurements (e.g., temperature and pressure), but also high-dimensional signals, such as electrocardiogram (ECG) data and even higherdimensional inputs, such as Wi-Fi channel state information (CSI). Next, we propose IoT-LLM, a unified framework to enhance LLMs’ reasoning capabilities with IoT data. IoT-LLM includes three key components: IoT data simplification and enrichment, IoT-oriented knowledge retrieval augmentation, and prompt configuration. Finally, we assess LLMs’ comprehension and problem-solving abilities by analyzing their generated reasoning processes. Results demonstrate that IoT-LLM enables LLMs to perform more precise and domain-specific analyses compared to baseline methods, achieving expert-level insights across IoT tasks. In addition, because the domain knowledge in our framework is automatically retrieved from the knowledge base, there is no need to manually craft expert knowledge for each additional task. When adapting to an additional IoT task, simply adding relevant documents to the IoT knowledge base is sufficient, and the rest of the framework’s pipeline remains unchanged. In real-world scenarios, it would be impractical to individually tailor expert knowledge for thousands of IoT tasks, which underscores the advantage of our approach. In summary, our contributions are as follows:

• We systematically study how LLMs can address real-world problems by perceiving the physical world via IoT sensor data.

• We propose a unified framework to address IoT-related real-world problems, which enhances the capability of LLMs through three tailored steps. To the best of our knowledge, this is the first unified framework for IoT-sensory tasks in the physical world.

• We establish the first benchmark for IoT-sensory task reasoning, including five real-world tasks with various types of IoT data. Empirical results show that our IoT-LLM significantly improves the performance of all base LLMs on IoT-sensory tasks.

## RESULTS

## IoT-LLM framework overview

To begin, we formally define the problem of IoT-sensory task reasoning using LLMs. We then introduce the IoT-LLM framework, which is specifically designed to enhance the reasoning capabilities of LLMs when addressing complex IoT-sensory tasks.

The formulated research problem is how to leverage LLM and incontext learning for task reasoning for IoT data, termed as IoT-sensory task reasoning. Typical examples include using accelerometer data for HAR or machine sensor data for anomaly detection. In this context, the LLM prompt consists of two essential components: (1) the data, which serve as a way to perceive the physical world, and (2) the task description, such as ‘‘is this a normal heartbeat (N) or a premature ventricular contraction (V)?’’, which acts as the query in a heartbeat anomaly detection task.

To systematically assess the ability of current LLMs to handle IoT-sensory tasks, we construct a unified benchmark comprising five real-world tasks that span diverse IoT data types and varying levels of difficulty, covering both classification and regression problems. Initially, we evaluate LLMs in a basic setting, akin to penetrative AI,<sup>25</sup> where the prompt provided to the LLM includes raw IoT data, the associated query, and, optionally, manually curated expert knowledge. However, the performance of LLMs in this setting remains suboptimal. As shown by the baseline results in Table 2, even GPT-4o-mini achieves only 37.3% accuracy for 3-way activity recognition and 44% for heartbeat anomaly detection. These results, which are close to random guessing, indicate that naive prompting fails to enable LLMs to comprehend IoT data and tasks effectively.

Through an analysis of IoT data characteristics and IoT-sensory task requirements, we identify two primary challenges: the abstraction of dense numerical IoT data and the lack of domain-specific knowledge within LLMs. To address these issues, we propose a unified framework (Figure 2) comprising three key stages: (1) IoT data simplification and enrichment, (2) IoT-oriented knowledge augmentation, and (3) prompt configuration. Each stage is designed to tackle specific obstacles faced by LLMs in IoT-sensory task reasoning.

In the IoT data simplification and enrichment stage, we focus on enhancing the physical interpretability of the data and simplifying complex, long-sequence raw IoT data. This processing makes it easier for LLMs to understand the data and their underlying physical meaning, thereby improving their ability to utilize the information for IoT-sensory task reasoning.

In the IoT-oriented knowledge augmentation stage, we address the challenge that LLMs often lack the specialized domain knowledge required for certain tasks. We automatically retrieve relevant domain knowledge from constructed knowledge bases, providing LLMs with expert-level information through in-context learning. Notably, unlike prior approaches that rely on manually curated expert knowledge for each specific task,<sup>25,26</sup> our automated retrieval method eliminates the need for manual annotation, significantly reducing human effort and making it more practical to scale to additional IoT tasks.

Finally, in the prompt configuration stage, all LLM-friendly IoT data descriptions generated in the previous stages, along with the retrieved domain documents, are integrated into a predefined prompt template. This results in the final prompt, which is then input to the downstream LLM for task execution.

## IoT reasoning benchmark

## IoT-sensory tasks

To comprehensively assess the capability boundaries of LLMs for IoT-sensory task reasoning, we develop a unified benchmark comprising five real-world tasks with diverse IoT data types and difficulty levels: (1) HAR using IMU data; (2) industrial anomaly detection using metrics such as temperature, cooling power, and cooling efficiency; (3) heartbeat anomaly detection using ECG data; (4) human sensing using WiFi CSI; and (5) indoor localization based on WiFi signal strength.

## LLM baselines

In the conducted experiments, we utilize a combination of proprietary and open-source LLMs, including GPT-3.5-turbo, GPT-4o-mini, Claude-3.5-sonnet, Gemini-pro, Mistral-7B, and LLama2-7B. This diverse selection of models enables a comprehensive evaluation of the LLMs’ capabilities in executing

Stage2: loT-oriented Knowledge Retrieval Augmentation

Stage1: loT Data Simplification And Enrichment

![](images/page_4_image_4.jpg)

Figure 2. In our framework, IoT data are initially preprocessed to create a data description Next, relevant IoT domain knowledge and task-specific demonstrations are retrieved. These elements are then combined into a prompt, which is input into an LLM to generate the final output.

IoT-sensory tasks and provides insights into their respective strengths and limitations in real-world applications.

## Baseline method

To evaluate the efficacy of our proposed framework in enhancing the capabilities of IoT-sensory task reasoning for LLMs, we employ penetrative $A \mathbb { I } ^ { 2 5 }$ as a baseline method. This involves utilizing prompts that incorporate raw IoT data, corresponding task descriptions, and, optionally, specially designed expert knowledge. To achieve this, we strictly adhere to the methodology outlined in the penetrative AI paper, ensuring a rigorous replication of their approach. The overall performance of LLMs on IoT-sensory tasks is shown in Tables 1 and 2. The results indicate that our proposed framework significantly enhances the performance of all the LLMs in completing IoT-sensory tasks in realworld scenarios. After analyzing the overall performance of LLMs in the task reasoning, we can answer the questions we proposed in the introduction now. Here, we provide a summary of our arguments regarding IoT-sensory task reasoning with LLMs.

## LLMs excel in various IoT-sensory tasks but struggle with complex data challenges

Experimental results indicate that advanced LLMs, such as GPT-4o-mini and Claude-3.5, can effectively perform various IoTsensory tasks, particularly excelling in HAR using IMU data. However, their performance is limited when faced with more challenging tasks that involve complex data and require specialized knowledge. For example, in heartbeat anomaly detection, LLMs perform suboptimally due to the time-series nature and numerical complexity of ECG data. Simplifying the data mitigates some challenges but does not address the fundamental model limitations. Additionally, LLMs lack the extensive medical knowledge necessary for comprehensive analysis. While retrieved knowledge may suffice for simpler tasks, more complex problems might require further model fine-tuning to incorporate deeper medical expertise.

Table 1. Performance of LLMs on Wi-Fi-based indoor localization task

|  | Model |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- |
| Method | Llama2-7B | Mistral-7B | Claude-3.5 | Gemini-pro | GPT-3.5 | GPT-4o-mini |
| Baseline |  |  |  |  |  |  |
| RMSE (m) | 0.374 | 11.570 | 0.829 | 2.318 | 2.598 | 0.741 |
| MAE (m) | 0.313 | 9.347 | 0.696 | 1.814 | 1.937 | 0.581 |
| SD | 0.903 | 6.856 | 1.607 | 5.999 | 6.715 | 1.502 |
| Ours |  |  |  |  |  |  |
| RMSE (m) | 0.355 | 9.995 | 0.404 | 0.313 | 0.719 | 0.402 |
| MAE (m) | 0.295 | 7.980 | 0.341 | 0.265 | 0.592 | 0.341 |
| SD | 0.852 | 11.146 | 0.706 | 0.763 | 1.765 | 0.697 |
| Improvement |  |  |  |  |  |  |
| RMSE (m) | +5.1% | +13.6% | +51.3% | +86.5% | +72.3% | +45.7% |
| MAE (m) | +5.8% | +14.6% | +51.0% | +85.4% | +69.4% | +41.3% |

Since this is a regression task, we choose the root-mean-square error (RMSE), mean absolute error (MAE), and standard deviation (SD) of the RMSE as the main performance metrics. All error metrics reported with "m" are measured in meters, reflecting the physical distance error in the indoor localization task.

## LLMs are excellent learners in IoT-sensory task reasoning

Without domain-specific knowledge and relevant demonstrations, LLMs face significant challenges in performing IoT-sensory tasks, often resorting to near-random guessing, especially in tasks such as heartbeat anomaly detection. This indicates that real-world tasks remain challenging for LLMs to execute directly. However, LLMs are excellent learners, and their capabilities can be significantly enhanced through our proposed framework. Specifically, the LLama2-7B, Mistral-7B, Claude-3.5, Gemini-pro, GPT-3.5, and GPT-4o-mini models exhibit average performance improvements of 30%, 58%, 48%, 41%, 48%, and 49%, respectively, across various tasks, underscoring the effectiveness of our methodology.

## LLMs can address tasks from an expert perspective

Compared with the baseline method, our framework enables LLMs to perform in-depth, targeted data analysis akin to that of a domain expert. While the baseline allows LLMs to provide logically consistent but often superficial analyses based on IoT data— lacking specificity and deep exploration of data characteristics— our framework enhances their capabilities through advanced data and knowledge integration. This results in more comprehensive analyses and professional responses. For example, in heartbeat anomaly detection (see Figure 3; more examples can be seen in Figures S1–S5), the baseline method mentions general features such as peaks and rhythms but offers only broad descriptions of fluctuations, failing to identify critical abnormalities such as compensatory pauses and waveform irregularities. This leads to vague and incomplete reasoning. In contrast, our method meticulously identifies and examines key features, such as premature ventricular contractions (PVCs) characterized by early ventricular contractions followed by compensatory pauses, which are essential for accurate PVC diagnosis. This comparison demonstrates that by enhancing perceptual and knowledge-based capabilities, our framework significantly improves LLMs’ ability to deeply understand IoT data and their physical context, enabling precise, expert-level analysis.

## Ablation study and retrieval sensitivity analysis Ablation study

To assess the contribution of each component in IoT-LLM, we conduct an ablation using GPT-4o-mini under four incremental configurations: (1) IoT data simplification and enrichment, (2) + retrieved domain knowledge, (3) + retrieved demonstrations, and (4) the full setting that further incorporates role prompting and chain of thought, as specified in the prompt configuration stage. To isolate module effects and avoid confounding, we use a validated retrieval setting throughout; sensitivity to retrieval parameters will be analyzed separately in the following section.

The results presented in Table 3 show a consistent, stepwise improvement. For relatively straightforward tasks (e.g., HAR-2cLs), IoT data simplification and enrichment already help by stabilizing tokenization and exposing salient statistics, and adding retrieved domain knowledge is sufficient to reach a strong performance. For more challenging settings (e.g., HAR-3cLs, machine anomaly, heartbeat, and occupancy), retrieved demonstrations further guide label mapping and decision heuristics, and the full configuration yields the best overall accuracy by eliciting multi-step reasoning.

In summary, the ablation shows that the components work well together and add up. Data simplification and enrichment improve numeric stability and highlight key patterns in the signal; retrieved domain knowledge provides task-specific context; retrieved demonstrations clarify label meanings and typical decision rules; and the final prompting (role prompting with chain of thought) guides step-by-step reasoning. Used together, these parts deliver a clear, steady improvement over partial settings and help the LLM reason more reliably on IoT-sensory tasks.

## Retrieval sensitivity analysis

During retrieval, we employ two retriever types (sparse and dense) to fetch 2n candidate paragraphs (n paragraphs per retriever), followed by a cross-encoder re-ranker that selects the top-m passages based on the similarity between the retrieved content and the query to serve as domain knowledge to feed the LLM (details are provided in the methods section). To assess sensitivity to retrieval depth and keep ratio, we vary n ∈ {1,2,3,5,7,10} and m ∈ {0,1,2,3,4,6,10,14,20} (subject to m ≤ 2n) and evaluate the 3-class HAR task with GPT-4o-mini. The accuracy heatmap is shown in Figure 4, while the corresponding m/n sensitivity is provided in Figure 5. From these results, we draw the following insights.

Table 2. Average performance of LLMs on IoT tasks

|  | IoT tasks (accuracy ↑) |  |  |  |  |
| --- | --- | --- | --- | --- | --- |
| Model | HAR-2cLs | HAR-3cLs | Heartbeat | Machine | Occupancy |
| Llama2-7B |  |  |  |  |  |
| Baseline | 50.0% | 32.8% | 50.0% | 35.0% | 48.4% |
| Ours | 57.2% | 38.0% | 54.5% | 56.4% | 82.5% |
| Improvement | +14.4% | +15.9% | +9.0% | +61.1% | +70.5% |
| Mistral-7B |  |  |  |  |  |
| Baseline | 66.0% | 21.8% | 46.0% | 50.0% | 50.0% |
| Ours | 89.0% | 54.0% | 66.0% | 92.1% | 61.1% |
| Improvement | +34.8% | +147.7% | +43.5% | +84.2% | +22.2% |
| Claude-3.5 |  |  |  |  |  |
| Baseline | 98.4% | 72.0% | 52.0% | 50.5% | 50.0% |
| Ours | 100.0% | 98.7% | 83.0% | 86.3% | 82.5% |
| Improvement | +1.6% | +37.1% | +59.6% | +70.9% | +65.0% |
| Gemini-pro |  |  |  |  |  |
| Baseline | 96.0% | 56.7% | 49.0% | 48.5% | 55.9% |
| Ours | 98.0% | 82.8% | 73.5% | 70.1% | 66.2% |
| Improvement | +2.1% | +46.0% | +50.0% | +44.5% | +18.4% |
| GPT-3.5 |  |  |  |  |  |
| Baseline | 81.0% | 40.7% | 37.0% | 49.5% | 50.0% |
| Ours | 92.1% | 55.3% | 58.5% | 61.5% | 92.1% |
| Improvement | +13.7% | +35.9% | +58.1% | +24.2% | +84.2% |
| GPT-4o-mini |  |  |  |  |  |
| Baseline | 89.0% | 37.3% | 44.0% | 57.0% | 82.3% |
| Ours | 100.0% | 77.8% | 68.0% | 92.5% | 92.7% |
| Improvement | +12.4% | +108.6% | +54.5% | +62.3% | +12.6% |

HAR-2cLs, classifying walking and standing activities; HAR-3cLs, classifying lying, walking upstairs, and transitioning from lying to sitting activities; heartbeat, classifying normal and abnormal heartbeats; Machine, determining whether the coolers work properly or not; occupancy, detecting the presence of a person in a room.

Overall gains and saturation. Even a small amount of retrieved knowledge yields a large improvement over the no-retrieval domain knowledge baseline (m = 0: 56.4%). With only a few passages, accuracy rises to the 74%–77% range. The best result is attained at a moderate candidate pool and a small keep ratio, peaking at (n,m) = (5,2) with 77.3%. A broad near-optimal plateau is observed around n ∈ {3,5,7} and m ∈ {1,2,3}—e.g., (5,1): 76.8%, (5,3): 76.5%, (3,3): 76.2%, and (7,2): 76.8%. Beyond this region, increasing m (and thus context length) leads to diminishing or negative returns.

Too many passages introduces noise. For a fixed n, accuracy typically degrades as m grows: at n = 5, performance drops from 77.3% (m = 2) to 73.1% (m = 4), 63.2% (m = 6), and 62.1% (m = 10). A similar trend holds for n = 7 and n = 10. This suggests that (1) longer prompts accumulate redundant or offtopic paragraphs that dilute salient evidence and (2) re-ranking, while helpful, cannot fully suppress topical drift when the keep set becomes large.

Too small a pool can also hurt. When n is very small, adding more kept passages can reduce accuracy because the re-ranker has limited headroom to separate signal from noise (e.g., at n = 1, m = 1: 74.0% vs. m = 2: 70.7%). This highlights the need for a minimally sufficient candidate pool and a conservative keep ratio.

In summary, retrieval brings large benefits with only a handful of passages, and performance saturates—or even degrades— when the kept set grows beyond a small, high-precision subset. These findings justify our design choice of hybrid retrieval plus re-ranking, and they provide actionable defaults for both accuracy-oriented and edge-oriented settings.

## DISCUSSION

## Summary

LLMs have demonstrated remarkable performance in traditional domains, such as natural language processing and computer vision. However, these tasks are primarily confined to the digital realm. In contrast, LLMs often struggle with real-world tasks that require interaction with the physical environment. Meanwhile, the proliferation of IoT devices has enabled the collection of diverse and rich data from the physical world, which can be leveraged to address a wide range of practical tasks. This raises an important question: how can we effectively utilize IoT data to solve real-world problems within a unified framework? Given that LLMs are pre-trained on large-scale datasets and possess extensive common-sense knowledge, we hypothesize that they are well suited to serve as the core model in such a framework. To further enhance the ability of LLMs to process and reason over IoT sensory data, we propose a unified framework, IoT-LLM, that aims to improve both the perception and reasoning capabilities of LLMs.

![](images/page_7_image_2.jpg)

Figure 3. Response examples comparing the baseline method and our approach in heartbeat anomaly detection The baseline method offers logically coherent but generalized analyses, whereas our method provides deeper insights and more precise descriptions of ventricular premature contraction characteristics, resulting in more professional and accurate responses.

To comprehensively evaluate the effectiveness of LLMs on IoT-sensory tasks, we establish the first benchmark for IoT-sensory task reasoning, encompassing five real-world tasks with diverse types of IoT data. In our benchmark, we compare our method with a baseline approach. The results clearly demonstrate that our method significantly outperforms the baseline across all LLMs and IoT tasks. For relatively simple tasks, such as HAR, our approach achieves substantial performance improvements. For more challenging tasks, such as heartbeat anomaly detection, the accuracy of LLMs increases from nearrandom guessing to 83%. These findings validate the feasibility of our framework and demonstrate that leveraging LLMs with IoT data can effectively address real-world physical tasks.

Beyond quantitative metrics, LLMs also provide deeper analytical insights compared to baseline methods. For instance, in the heartbeat anomaly detection task, LLMs can emulate the reasoning process of a professional diagnostician, offering wellfounded inferences based on features such as the QRS complex (the characteristic electrocardiographic waveform associated with ventricular depolarization), T wave (corresponding to ventricular repolarization), and P wave (reflecting atrial depolarization). This level of interpretability and persuasiveness stands in stark contrast to end-to-end deep learning models trained solely for specific domain tasks, which typically only output final predictions. Our results further confirm that LLMs have the potential to utilize provided knowledge to perform robust reasoning on complex tasks.

Last but not least, it is important to highlight that, unlike previous studies that have primarily focused on deploying LLMs within specific domains, the proposed IoT-LLM framework provides a generalizable and unified approach applicable to a wide range of IoT-sensory tasks. This framework can be readily extended to additional tasks, provided that relevant IoT data are available. In this study, we design and implement five representative IoT-sensory tasks in real-world settings, encompassing data modalities ranging from conventional IMU measurements to high-dimensional WiFi CSI signals. The pronounced performance improvements achieved across these tasks provide strong empirical evidence for the effectiveness and superiority of the framework. The unified nature of our approach facilitates easy adaptation to additional scenarios. We believe that, in the future, LLMs will not only serve as valuable assistants for digital tasks such as text polishing but will also have a broader and more profound impact on real-world physical tasks, thereby offering significant benefits in various aspects of everyday life.

Table 3. Ablation study of different modules within our framework

|  | IoT tasks (accuracy | ↑) |  |  |  |
| --- | --- | --- | --- | --- | --- |
| Method | HAR-2cLs | HAR-3cLs | Machine | Heartbeat | Occupancy |
| Baseline | 89.0% | 37.3% | 57.0% | 44.0% | 82.3% |
| + IoT data simplification and enrichment | 92.0% | 43.3% | 58.3% | 53.0% | 83.0% |
| + Retrieved domain knowledge | 92.4% | 59.3% | 66.4% | 55.3% | 85.3% |
| + Retrieved demonstrations | 99.0% | 66.7% | 86.4% | 64.0% | 87.7% |
| Full setting | 100.0% | 77.8% | 92.5% | 68.0% | 92.7% |

## Challenges and future directions

In our experiments, the proposed IoT-LLM framework has been deployed across a diverse range of IoT-sensory tasks. The data types span from low-dimensional signals such as IMU measurements to higher-dimensional inputs such as WiFi CSI data. For example, our WiFi CSI dataset has the shape (T, 3, 114), where T denotes the time-series length, 3 represents the number of antennas, and 114 corresponds to the subcarrier dimension for each antenna. This inherently constitutes a high-dimensional temporal dataset, and in our implementation, we applied feature compression and dimensionality reduction techniques to enable efficient integration with the LLM module.

Nevertheless, the core reasoning component in our framework is an LLM, which is primarily trained on natural language corpora. The capability of such LLMs to directly process super-highdimensional and cross-modal sensory data, such as high-resolution video streams, LiDAR point clouds that represent threedimensional spatial measurements obtained via light detection and ranging, or dense 3D reconstructions, remains limited without additional modality adaptation. Such modalities require specialized encoders and tokenization schemes to bridge the gap between raw high-dimensional signals and the textual/ embedding space where LLMs excel. For real-world scenarios involving extremely high-dimensional data, we identify two general solution pathways.

## Feature-based compression for text-convertible modalities

For modalities whose data structure can be naturally transformed into sequential or symbolic representations—such as high-dimensional time series (e.g., WiFi CSI, millimeter-wave radar, electroencephalogram [EEG], or ECG) or structured event logs—it is effective to apply feature selection or dimensionality reduction to extract salient information before passing it to the LLM. For example, classical dimensionality reduction techniques such as principal-component analysis (PCA), linear discriminant analysis (LDA), t-distributed stochastic neighbor embedding (t-SNE), and uniform manifold approximation and projection (UMAP) can be employed to extract the most informative components from high-dimensional complex data while reducing redundancy.<sup>29–32</sup> In our human sensing experiments with WiFi CSI data, we adopted a PCA-based reduction workflow before feeding the processed features into the LLM.

**Modality-specific encoding for non-textual modalities** For sensory modalities that cannot be easily expressed in textual form—such as high-resolution video, raw images, LiDAR point clouds, or unprocessed audio—specialized neural encoders, such as convolutional neural networks (CNNs) or vision transformers for imagery and video<sup>5,33–35</sup> or sparse point cloud encoders for 3D data,<sup>36,37</sup> are required to transform the raw data into semantic embeddings. These embeddings must then be aligned with the textual embedding space of the LLM, typically via multi-modal pre-training on large-scale paired datasets. This process yields multi-modal LLMs (MMLLMs) capable of reasoning over both textual and non-textual inputs. Representative approaches include OneLLM<sup>38</sup> and Meta-Transformer,<sup>39</sup> which integrate modality-aware tokenization and embedding alignment to enable unified multi-modal understanding.

In summary, while our current implementation can already process certain high-dimensional data types such as WiFi CSI, extending the IoT–LLM framework to ultra-high-dimensional and cross-modal inputs will require lightweight feature extraction or modality-specific encoders, paired with large-scale multi-modal fine-tuning. Nonetheless, our primary contribution lies in showing that the proposed framework can enhance IoT-specific reasoning capabilities of existing models and in establishing a benchmark to explore LLMs’ capability boundaries on IoTrelated real-world tasks. With the continuous advancement of LLMs and their training on increasingly diverse multi-modal datasets, we expect the framework to naturally expand to more complex domains, further improving the generalizability and applicability of LLM-driven IoT systems.

## METHODS

## Related works

Recently, with the rapid advancement of LLMs, exemplified by the GPT series, there has been a growing interest in leveraging these models to address various challenges within the IoT domain. The existing literature primarily explores the application of LLMs in IoT as user interfaces, coordinators among different modules in smart devices, or third-party assistant tools—such as data generators and analyzers.<sup>40–44</sup> For example, LLMind<sup>41</sup> treats LLMs as coordinators and proposes a unified framework that integrates LLMs with AI-specific modules across domains such as IoT, computer vision, and network management. Using LLMs as orchestration agents, this approach enables effective integration of IoT devices and addresses shortcomings in complex task planning and operational efficiency. FuzzCoder<sup>43</sup> uses LLMs as intelligent mutation generators and optimizers. By fine-tuning on a large corpus of successful mutations (FuzzInstruct), the model learns mutation patterns that trigger crashes or reveal unseen execution paths and predicts optimal mutation positions and strategies in a byte-level sequence-to-sequence framework, delivering a substantial boost to IoT fuzz-testing efficiency and vulnerability discovery. $\mathsf { F C L L M { - } D T ^ { 4 4 } }$ uses the LLM as a virtual data generator, leveraging retrieval-augmented generation (RAG) with a knowledge base of historical sensor data to enhance synthetic data quality. During sensor outages, it generates high-quality synthetic data to ensure the continuous operation of IoT-based industrial fault diagnosis and the stability of model training, thereby mitigating accuracy loss caused by data interruptions.

![](images/page_9_chart_2.jpg)

Figure 4. Accuracy heatmap over $( n ,   m )$

Cells report accuracy (%) for candidates per retriever n (rows) and kept passages after re-ranking m (columns). Missing cells are infeasible $( m > 2 n ) ;$ the orange polyline marks the feasibility boundary m = 2n. The optimum appears at a small keep set (m = 2) with moderate candidates (n = 5); accuracy degrades for larger m, while increasing n beyond ∼5 yields diminishing returns.

However, in these studies, LLMs primarily serve an auxiliary role rather than directly interpreting IoT data to perform realworld tasks as a core component, which is the central focus of our work. Recent studies, such as penetrative $\mathbb { A } ^ { 4 5 }$ and HarGPT,<sup>26</sup> have begun integrating IoT data into LLMs for specific tasks, leveraging their inherent knowledge bases. Despite these advances, the exploration of LLMs processing IoT data remains nascent. Penetrative AI converts IoT data into textual and numerical formats for basic tasks such as R-peak identification in ECG data, heavily relying on manually crafted expert knowledge, which limits automation and scalability. Similarly, HarGPT processes raw IMU data to recognize human activities using a chain-of-thought technique but is restricted to this specific data type and task, not demonstrating the broader applicability of LLMs. While these studies offer initial insights into using LLMs in the IoT domain, they lack a comprehensive framework to fully leverage LLM capabilities or systematically benchmark current LLMs on IoT-sensory tasks, which is the gap our research aims to address.

## IoT-LLM framework architecture

## IoT data simplification and enrichment

Unlike textual human tasks that have been learned by LLMs, IoT data for IoT-sensory task reasoning present unique challenges that hinder LLMs’ comprehension. Firstly, IoT data encompass a diverse range of types and forms, many of which are complex time-series data (e.g., ECG readings)<sup>46</sup> or multi-variant data (e.g., WiFi CSI).<sup>47</sup> LLMs often struggle with accurately interpreting dense numerical data, especially when they involve longsequence time-series data.<sup>48</sup> Secondly, IoT data are typically composed of raw numerical values. These data often lack essential textual annotations, such as units of measurement and metadata about the data collection process, which are critical for LLMs to interpret effectively in real-world applications. In summary, raw IoT data require (1) appropriate simplification and (2) information enrichment. Previous studies<sup>25,26</sup> have employed down-sampling techniques for time-series data, but they only achieved coarse-grained simplification at a length level without enhancing the informational content of the IoT data. In contrast, we not only simplify IoT data at the token level but also enrich them by providing additional information to facilitate better understanding by LLMs. In this way, we transform complex raw IoT data into an LLM-friendly format for IoT-sensory task reasoning (as illustrated in Figure 6).

IoT data simplification. LLMs face inherent challenges when processing dense numerical streams from IoT sensors, largely due to limitations in tokenization methods such as byte pair encoding (BPE). As shown in prior studies,<sup>28,49,50</sup> numeric values— especially floating-point numbers—are often fragmented into sub-tokens that do not align with their digit structure, leading to inconsistencies and complicating arithmetic reasoning. To address this, we first apply temporal down-sampling and fixed-precision formatting (e.g., two decimal places) to control sequence length, followed by inserting spaces between individual digits to enforce consistent token boundaries and using commas (‘‘,’’) to separate time steps in a series.

Beyond token-level issues, the inherent complexity and high dimensionality of long-sequence IoT data also make direct interpretation challenging for LLMs. To mitigate this, we extract compact statistical features—such as mean, variance, and fast Fourier transform (FFT) mean—using external tools (e.g., Python scripts). These features are provided to the LLM alongside a simplified yet sequential numeric representation, which pre-serves basic temporal patterns that might be overlooked by purely statistical summaries while emphasizing salient characteristics to reduce the cognitive load on the model. This design balances information retention with efficiency, leveraging statistical features that have demonstrated strong performance in prior IoT research and have proven effective in improving reasoning under context-length constraints.<sup>51–53</sup> In our experiments, this combination of statistical summaries and simplified sequences is sufficient for accurate reasoning in representative IoT-sensory tasks. While this approach effectively addresses context limitations, richer temporal dependencies could be modeled in future work using lightweight temporal encoders, symbolic approximations (e.g., SAX<sup>54</sup> or PAA<sup>55</sup>), or hybrid embeddings that capture both global statistics and fine-grained dynamics without significantly increasing the sequence length.

IoT data enrichment. As previously noted, IoT data alone are insufficient for LLMs to effectively perform real-world tasks. To address this, we enrich the data by incorporating contextual information about the physical world. Specifically, we provide a comprehensive overview of IoT data collection and the integration of physical information. For instance, in HAR tasks using IMU data, including triaxial acceleration and angular velocity from accelerometers and gyroscopes, we detail the data collection process by specifying metadata such as sampling frequency (e.g., 10 Hz), device placement, and measurement units (e.g., gravitational acceleration and radians per second). This method allows LLMs to align the 3-axis IMU data with the body’s spatial orientations and grasp the physical significance of these values, thereby improving their understanding of the task in the physical world.

Per-n curves: Accuracy vs m

![](images/page_10_chart_3.jpg)

Figure 5. Retrieval quantity sensitivity—Per-n and per-m views

Top: accuracy vs. kept passages m for fixed $n \in \{ 1 , 2 , 3 , 5 , 7 , 1 0 \}$ . Bottom: accuracy vs. candidates n for fixed m ∈ {1,2,3,4,6,10}. Across settings, accuracy rises steeply from m = 0 to a small keep set and peaks at m ∈ {2,3} and then declines as m grows, consistent with noise/attention dilution. Increasing n helps up to a saturation around $n \approx 5 ,$ after which returns diminish. Together, these views show that a small m and a moderate n are sufficient and robust.

**IoT-oriented knowledge retrieval augmentation**

In IoT-sensory task reasoning, the knowledge of LLMs to perform tasks is significant. For example, detecting abnormal heartbeats from ECG data requires interpreting ECG signals and associating them with specific heartbeat states (e.g., ${ \mathsf { P V C } } ) ,$ necessitating specialized domain knowledge. Although previous research<sup>25</sup> proposes including specific expert knowledge for specific tasks, the augmentation is task specific and added manually, which is time consuming and not scalable. To address this, we enable LLMs with IoT knowledge in an automatic fashion. Inspired by the in-context learning capability of LLMs, we also retrieve task-specific demonstrations, such as question-answer pairs, to guide LLMs in effectively utilizing IoT data for analyzing IoT-sensory tasks.

Construct IoT knowledge base. We first construct the IoT domain knowledge base and demonstration knowledge base, which will be utilized for retrieving domain knowledge and task-specific demonstrations. For the IoT domain knowledge base, we gather relevant documents (e.g., Wikipedia articles and research papers) through web searches. To ensure comprehensive coverage of IoT data and tasks, we focus on documents encompassing the following themes: (1) IoT data domain knowledge, (2) IoT task domain knowledge, and (3) expert insights on leveraging IoT data for task execution. For instance, in the context of using ECG data to detect abnormal heartbeats, we collect documents that (1) provide detailed explanations of ECG data, such as the significance of various fluctuations; (2) describe the task of heartbeat anomaly detection and the distinctions between normal and abnormal heartbeats; and (3) elucidate the phenomena observed in ECG data when a heartbeat is abnormal. For the demonstration knowledge base, we create task-specific demonstrations authored by human experts or AI models (e.g., ChatGPT). These demonstrations include a task description (question), a step-by-step analysis of the task using the provided IoT data (optional), and the final answer to the task.

![](images/page_11_image_2.jpg)

Figure 6. During IoT data simplification and enrichment stage, raw IoT data are transformed into an IoT data description, which is easier for LLMs to understand

Raw IoT data are enriched with descriptive metadata, including natural language expressions of implicit physical information like units. Specialized tokenization techniques and extraction of temporal or frequency domain features further enhance LLMs’ understanding of numerical and time-series data. These improvements make IoT data more accessible and interpretable for LLMs, facilitating their use in real-world applications.

Embed knowledge base into vector database. After constructing the knowledge bases, we employ an embedding model (e.g., thenlper-gte-large model) to transform the knowledge base into a vector database. Specifically, we segment documents into smaller chunks (e.g., split every two sentences). Demonstrations, being shorter in length, are embedded as single chunks. The embedding model then converts these chunks into vector embeddings. Finally, we store these text chunks and corresponding embeddings as key-value pairs, which allows for efficient and scalable search capabilities. To improve the quality of retrieved contents, we also store metadata (e.g., IoT data type for the IoT domain knowledge base and task type for the demonstration knowledge base) alongside the vector embeddings within the vector database. This approach allows for advanced post-processing techniques, such as metadata filtering,<sup>56</sup> to refine search results and improve task-specific retrieval accuracy.

IoT-oriented retrieval. In this step, we retrieve relevant knowledge using both IoT data descriptions and task descriptions as the query. We employ two types of retrievers for this purpose: (1) sparse keyword-based retrievers and (2) dense embeddingbased retrievers. The former identifies similar documents based on shared keywords between the document and the query, excelling in keyword matching but potentially missing semantically similar information. The latter operates at the embedding level, requiring the embedding of IoT data descriptions and task descriptions using the same embedding model as in the previous step to generate query vectors. This kind of retriever is adept at identifying semantically relevant content but may overlook precise interpretations of technical terms. Given that our data descriptions and task descriptions contain numerous numerical data and specialized terminology, we adopt a hybrid search method, which means utilizing both types of retrievers to harness their unique strengths, ensuring the consistent retrieval of highly relevant and context-rich information. Specifically, we retrieve 2n pieces of text using each type of retriever (n pieces per type) and then apply a re-ranking technique to recalibrate the similarity between the query and documents using ranker models (e.g., bge-reranker-base), filtering out the top-m most relevant pieces. Ultimately, this process yields pertinent knowledge, encompassing documents with specific domain knowledge and task demonstrations relevant to the task at hand. It is important to note that we do not need to construct each knowledge base for each task specifically; instead, we just need to construct two knowledge bases in total (i.e., one IoT domain knowledge base and one demonstration knowledge base), each of which contains all the domain/demonstration knowledge about the total five tasks. During the retrieval phase, we can easily fetch pertinent knowledge precisely corresponding to the task utilizing metadata (e.g., IoT data type and task type) stored within the bases. For demonstrations, we utilize the one-shot setting, which means we retrieve one example for each category in classification tasks.

Seamless expansion to additional tasks. By employing this automatic retrieval method to acquire relevant knowledge, as opposed to the manual design of expert knowledge utilized in penetrative AI,<sup>25</sup> our approach allows for seamless expansion to address additional tasks. This is achieved simply by adding additional documents pertinent to the additional task into the IoT knowledge base, while the rest of the framework’s pipeline remains unchanged. In the real world, it is not possible to tailor the expert knowledge in the prompt for thousands of IoT tasks, highlighting our advantages.

## Prompt configuration

In addition to augmenting LLMs’ knowledge by providing external documents in the context of utilizing the in-context learning capability of LLMs, we further invoke LLMs’ internal knowledge by carefully configuring the prompt. Recent research highlights LLMs’ robust role-playing abilities.<sup>57</sup> We exploit this by assigning specific roles to LLMs for particular tasks. For example, we have LLMs adopt the role of a professional doctor for heartbeat anomaly detection, thereby utilizing their internal domain knowledge. Furthermore, since LLMs’ reasoning capabilities can be significantly improved by decomposing problems into smaller parts,<sup>58</sup> we divide the reasoning process into two steps: first prompting LLMs to analyze IoT data and tasks and then providing the final answer based on this analysis. This approach also allows us to assess the LLMs’ understanding of IoT data and their ability to perform IoT tasks through the generated analysis. Finally, we use a prompt template (as illustrated in Figure 7) to structure the content discussed. The final prompt is crafted based on the template and then input into a downstream LLM (refer to Figure 8), which produces the final output, including both an analysis and the answer to the specified task.

## IoT dataset usage

In our study, we select publicly available IoT datasets for five tasks to ensure fairness. Specifically, for HAR, we use the smartphone-based recognition of human activities and postural transitions dataset.<sup>59</sup> For industrial anomaly detection, we use the condition monitoring of hydraulic systems dataset.<sup>60</sup> For heartbeat anomaly detection, we employ the MIT-BIH Arrhythmia Database.<sup>46</sup> For the human sensing task, we utilize a dataset collected with a TP-Link TL-WDR4300 WiFi router operating at 5 GHz with a 40 MHz bandwidth.<sup>61</sup> For the indoor localization task, we use a dataset collected in a laboratory environment using an IoT system developed in Varifi.<sup>62</sup> Due to the substantial scale and class complexity of certain datasets, we use representative subsets—only where necessary—to reduce computational cost, particularly given the high expense of large-scale LLM API calls. This subsampling approach draws on established practices in similar studies (e.g., HarGPT<sup>26</sup>) and is carefully designed to preserve the key statistical characteristics of the original datasets while enabling us to execute nearly 6,000 task instances per model (about 36,000 in total), thereby ensuring both fairness and robustness in subsequent comparisons with baseline methods.

HAR. We employ the smartphone-based recognition of human activities and postural transitions dataset.<sup>59</sup> This dataset comprises raw IMU data, specifically 3-axial linear acceleration and 3-axial angular velocity, captured at a sampling rate of 50 Hz by the smartphone’s accelerometer and gyroscope. The data encompass twelve distinct activities. To reduce both the sequence length and data complexity, we down-sample the data to 10 Hz. Given the challenges associated with multi-class classification for LLM, instead of utilizing all twelve activity categories, we conduct a binary classification task involving the WALKING and STANDING labels and a ternary classification task with the LYING, WALKING UPSTAIRS, and LIE TO SIT labels. We evaluate the average correction performance using 100 samples per label.

| {Role definition} The combined application of these knowledge and skills would enable you to accurately perform the task and |
| --- |
| provide relevant analysis and interpretation EXPERT: |
| {Retrieved domain knowledge} EXAMPLES: |
| {Retrieved task-specific demonstrations} |
| THE GIVEN DATA: {loT data description} |
| QUESTION: |
| {Task description} |
| Please analyze the data step by step to explain what it reflects, and then provide your answer based on your analysis. |
| ANALYSIS: ANSWER: |

Industrial anomaly detection. We employ the condition monitoring of hydraulic systems dataset,<sup>60</sup> which facilitates the assessment of a hydraulic test rig’s condition using multi-sensor data, including temperature, cooling power, and efficiency factor series, all experimentally derived from the rig. The dataset categorizes cooler conditions into three severity grades: (1) close to failure, (2) reduced efficiency, and (3) full efficiency. For simplicity, we focus on a binary classification task using only the ‘‘close to failure’’ and ‘‘full efficiency’’ categories. We evaluate the average correction performance using 700 samples per label.

Heartbeat anomaly detection. We employ the MIT-BIH Arrhythmia Database.<sup>46</sup> This dataset comprises ECG recordings from 48 subjects, each sampled at 360 Hz, and categorizes heartbeats into several types, including normal beat (N), atrial premature beat (A), and PVC (V), among others. To reduce the difficulty of the task, we down-sample the signals to 72 Hz and focus on a binary classification task using only the normal beat (N) and PVC (V) categories. We evaluate the average correction performance using 500 samples per category.

Human sensing task. We utilize a dataset collected using a TP-Link TL-WDR4300 WiFi router operating at 5 GHz with a 40 MHz bandwidth.<sup>61</sup> The dataset specifically captures the absence of human presence across three different rooms. Each room’s environment is carefully monitored to record CSI that reflects the presence or absence of occupants, providing a robust basis for occupancy detection tasks. For the experiment, we evaluate the average correction performance using 500 samples per category.

Indoor localization task. We utilize a dataset collected in a laboratory environment using an IoT system developed in Varifi.<sup>62</sup> The dataset consists of RSSI signals, which refer to received signal strength indicator measurements that are commonly used to determine human positions within a space. By collecting RSS fingerprints at various reference points, a signal radio map is constructed using a modified Gaussian process regression (GPR) method. This approach allows us to estimate the RSS distribution at any given location, providing a reliable means of localizing human presence in the environment. A total of 2,000 samples were utilized to compute the evaluation metrics mentioned in the experiment.

**Figure 7. Final prompt template**

## Experimental cost

The most closely related works to ours are penetrative AI and HarGPT, both of which rely on hand-crafted IoT domain knowledge designed by experts. This manual process requires precise, task-specific expertise and does not scale well to additional domains. As a result, adapting to different IoT tasks demands substantial effort, with each task necessitating careful modification of its corresponding knowledge base. Consequently, these approaches typically address only one or a few tasks. In contrast, our method elimi-

nates the need for manual, task-specific knowledge engineering. Instead, we construct a knowledge base by collecting relevant domain-specific articles from online resources and literature. The RAG module in our framework then automatically retrieves the required knowledge for each task. Extending to an additional IoT task merely involves adding relevant documents to the repository, without incurring additional expert labor. Compared to penetrative AI and HarGPT, our approach completely removes human expert costs, with the primary experimental expense limited to API usage fees for closed-source models.

For open-source LLMs such as LLama2-7B, inference was conducted locally, utilizing an A6000 GPU equipped with 48 GB of VRAM. In contrast, for closed-source models such as GPT-4o-mini, Gemini-pro, and Claude, inference was performed via their respective official APIs, where costs are determined by the number of tokens processed. In our experiments, the average inference costs per 100 samples were \$0.26 for GPT-3.5-turbo, \$0.10 for GPT-4o-mini, \$1.00 for Gemini-pro, and \$2.50 for Claude-3.5-sonnet. Based on the total number of samples processed, the overall API expenditure amounted to approximately \$450.

Regarding inference time, we did not optimize for speed and inference timescales with input length. On average, finishing a single task instance takes 7.45 s in our framework. This latency is acceptable for the five real-world IoT tasks in our benchmark, as real-time feedback is not required. By contrast, the penetrative AI method completes a task in approximately 5.51 s. The longer runtime of our framework is primarily due to the retrieval of deeper expert knowledge, which increases the input length. Experimental results indicate that our method substantially outperforms penetrative AI in performance. Consequently, there is an inherent trade-off between performance and inference time. For deployment on resource-constrained IoT edge devices or tasks requiring rapid feedback, the core LLM can be replaced with lighter alternatives to reduce latency and resource consumption. For example, in our experiments, the core model (e.g., Mistral-7B) can be substituted with a lightweight model, including models produced via knowledge distillation or through pruning and quantization.<sup>63–66</sup> Nevertheless, efficient inference and task performance are in tension, requiring a practical balance determined by the application’s requirements.

You are an experienced physician who is familiar with various types of electrocardiogram (ECG) data. You can easily make preliminary judgments on whether heartbeats are abnormal based on ECG data. You possess the following medical and domain knowledge:

1. ECG Interpretation: You understand the basic principles of electrocardiography and know how to interpret ECG waveforms, including identifying different phases of the cardiac cycle and recognizing abnormalities.

2. Cardiac Physiology: You are familiar with the physiological functions of the heart, the generation and propagation of cardiac electrical signals, and the characteristics and manifestations of various cardiac arrhythmias.

3. Recognition of ECG Abnormalities: You are able to identify abnormal waveforms in ECG data, such as arrhythmias, myocardial ischemia, myocardial infarction, etc., and differentiate them from normal ECG patterns.

4. Medical Statistics: You are proficient in statistical analysis of ECG data, identification of outliers, and quantitative assessment of abnormalities.

5. Clinical Experience: You have extensive clinical experience to integrate ECG data with patient symptoms and medical history for accurate diagnosis and evaluation.

6. Medical Ethics and Legal Knowledge: You understand medical ethics and legal regulations to ensure confidentiality and lawful use of patient data.

The combined application of these domain knowledge and skills would enable you to accurately assess whether there are any abnormalities in the ECG data and provide relevant analysis and interpretation.

## EXPERT:

Electrocardiography is the process of producing an electrocardiogram (ECG or EKG[a]), a recording of the heart's electrical activity through repeated cardiac cycles.[4] It is an electrogram of the heart which is a graph of voltage versus time of the electrical activity of the heart[5] using electrodes placed on the skin. In clinical applications, labeled ECG data are used to build a heartbeat classification system. Then this system is used to determine the types of heartbeats in unknown patients ’ECG recordings. The overall magnitude of the heart's electrical potential is then measured from twelve different angles ("leads") and is recorded over a period of time (usually ten seconds). In this way, the overall magnitude and direction of the heart's electrical depolarization is captured at each moment throughout the cardiac cycle. A premature heart beat or extrasystole[1] is a heart rhythm disorder corresponding to a premature contraction of one of the chambers of the heart. Premature heart beats come in two different types: premature atrial contractions and premature ventricular contractions. Diagnosis Normal sinus rhythm and ectopic beats - premature ventricular contractions (PVC) and premature atrial contractions (PAC) shown on an EKG PVCs may be found incidentally on cardiac tests such as a 12-lead electrocardiogram (ECG/EKG) performed for another reason. In those with symptoms suggestive of premature ventricular complexes, the ECG/EKG is the first investigation that may identify PVCs as well as other cardiac rhythm issues that may cause similar symptoms. You can analyze whether the heartbeat is normal by considering a combination of factors such as the amplitude of peaks or valleys appearing in the electrocardiogram (ECG) time series, the time intervals between adjacent peaks or valleys, and the fluctuations in voltage values within the ECG data.

## EXAMPLE1:

THE GIVEN ECG DATA:

-0.39mV, -0.38mV, -0,36mV, -0.355mV, -0.35mV, -0.37mV, -0.365mV, -0.35mV, -0,335mV, -0.35mV, -0,345mV, -0.355mV, -0,35mV. 0.33mV, -0.32mV, -0.295mV, -0.29mV, -0.295mV, -0.285mV, -0.23mV, -0.165mV, -0.08mV, -0.03mV, -0.1mV, -0.15mV, -0.185mV, - 0.185mV, -0.16mV, -0.095mV, 0.325mV, 1.02mV, 0.53mV, -0.15mV, -0.22mV, -0.26mV, -0.305mV, -0.335mV, -0.31mV, -0.295mV, 0.275mV, -0.27mV, -0.245mV, -0.21mV, -0.145mV, -0.09mV, -0.03mV, 0.04mV, 0.105mV, 0.23mV, 0.365mV, 0.475mV, 0.52mV, 0.48mV, 0.375mV, 0.275mV, 0.16mV, 0.075mV, 0.0mV, -0.08mV, -0.135mV

-0.55mV, -0.41mV, -0.29mV, -0.24mV, -0.16mV, -0.105mV, -0.08mV, -0.04mV, -0.055mV, -0.005mV, 0.085mV, 0.21mV, 0.42mV, 0.63mV, 0.785mV, 0.875mV, 0.9mV, 0.83mV, 0.705mV, 0.56mV, 0.405mV, 0.21mV, 0.125mV, 0.12mV, 0.08mV, 0.065mV, 0.06mV, 0.18mV, 0.48mV, 1.05mV, 1.57mV, 1.25mV, 0.81mV, 0.9mV, 0.05mV, -0.365mV, -0.525mV, -0.69mV, -0.76mV, -0.62mV, -0.79mV, - 0.115mV, -0.11mV, -0.115mV, -0.11mV, -0.085mV, -0.095mV

-0.205mV, -0.195mV, -0.155mV, -0.05mV, -0.015mV, 0.02mV, 0.125mV, 0.21mV, 0.345mV, 0.47mV, 0.615mV, 0.675mV, 0.705mV, 0.655mV, 0.6mV, 0.47mV, 0.36mV, 0.2mV, 0.135mV, 0.095mV, 0.045mV, 0.09mV, 0.025mV, 0.055mV, 0.05mV, 0.065mV, 0.14mV, 0.27mV, 0.29mV, 0.825mV, 1.35mV, 0.655mV, -1.18mV, -0.96mV, -0.89mV, -0.67mV, -0.47mV, -0.335mV, -0.27mV, -0.145mV, - 0.12mV, -0.08mV, -0.1mV, -0.07mV, -0.005mV, 0.055mV, 0.155mV, 0.31mV, 0.52mV, 0.705mV, 0.875mV, 0.92mV, 0.865mV, 0.75mV, 0.6mV, 0.44mV, 0.245mV, 0.19mV, 0.125mV, 0.055mV

The ECG data is collected from a patient's heart. The data consists of a series of electrical signals that represent the heart's electrical activity. The signals are measured in millivolts (mV) and are recorded over a period of time at the sampling frequency of 60Hz. This means there is an interval of 0.017 seconds between the two voltage values. The data is divided into two categories: normal heartbeats (N) and ventricular ectopic beats (V). The normal heartbeats represent the regular electrical activity of the

QUESTION:

Is the ECG heartbeat signal normal or abnormal?

Figure 8. Final prompt example for heartbeat anomaly detection Note that role description is generated automatically by AI models (e.g., ChatGPT).

## RESOURCE AVAILABILITY

## Lead contact

Requests for further information and resources should be directed to and will be fulfilled by the lead contact, Jianfei Yang ([yang0478@ntu.edu.sg](mailto:yang0478@ntu.edu.sg)).

**Materials availability**

This study did not generate new materials.

## Data and code availability

• The datasets used in this paper are publicly available from the following sources. The smartphone-based recognition of human activities and postural transitions dataset is available from Mendeley Data: [https://doi.org/10.24432/C54G7M](https://doi.org/10.24432/C54G7M). The condition monitoring of hydraulic systems dataset is available from Mendeley Data: [https://doi.org/10.24432/C5CW21](https://doi.org/10.24432/C5CW21). The MIT-BIH Arrhythmia Database is available on PhysioNet: [https://doi.org/10.13026/C2F305](https://doi.org/10.13026/C2F305). The dataset for the human sensing task is available at Figshare: [https://doi.org/10.6084/m9.figshare.14386892](https://doi.org/10.6084/m9.figshare.14386892). The dataset for the WiFi-based indoor localization task was collected in a laboratory environment using an IoT system developed in Varifi.<sup>62</sup> For access to the dataset, please contact the lead author.

• The codes generated during this study have been deposited in GitHub ([https://github.com/Morpheus-An/IoT-Agent](https://github.com/Morpheus-An/IoT-Agent)) and Zenodo.<sup>67</sup>

• Any additional information required to reanalyze the data reported in this paper is available from the lead contact upon request.

## ACKNOWLEDGMENTS

This work is supported by a start-up grant from Nanyang Technological University and is jointly funded by the Singapore Ministry of Education (MOE) under a Tier-1 research grant.

## AUTHOR CONTRIBUTIONS

Conceptualization, T.A. and J.Y.; methodology, T.A. and J.Y.; investigation, T.A. and Y.Z.; validation, T.A.; data curation, T.A. and Y.Z.; writing – original draft, T.A.; writing – review & editing, H.Z. and J.Y.; funding acquisition, J.Y.

## DECLARATION OF INTERESTS

The authors declare no competing interests.

## SUPPLEMENTAL INFORMATION

Supplemental information can be found online at [https://doi.org/10.1016/j.patter.2025.101429](https://doi.org/10.1016/j.patter.2025.101429).

Received: August 22, 2025 Revised: October 6, 2025 Accepted: November 5, 2025 Published: December 30, 2025

## REFERENCES

1. Radford, A., Narasimhan, K., Salimans, T., and Sutskever, I. (2018). Improving language understanding by generative pre-training. Tech. Rep. OpenAI. [https://cdn.openai.com/research-covers/language-unsupervised/language\_understanding\_paper.pdf](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf).

2. [Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., and Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI blog 1, 9](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref2).

3. [Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J.D., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. (2020). Language models are few-shot learners. Adv. Neural Inf. Process. Syst. 33, 1877–1901](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref3).

4. Achiam, J., Adler, S., Agarwal, S., Ahmad, L., Akkaya, I., Aleman, F.L., Almeida, D., Altenschmidt, J., Altman, S., Anadkat, S., et al. (2023). Gpt-4 technical report. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2303.08774](https://doi.org/10.48550/arXiv.2303.08774).

5. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., et al. (2021). An image is worth 16× 16 words: Transformers for image recognition at scale. In Proceedings of the International Conference on Learning Representations (ICLR) 2021 [https://openreview.net/forum?id=YicbFdNTTy](https://openreview.net/forum?id=YicbFdNTTy).

6. Ho, J., Jain, A., and Abbeel, P. (2020). Denoising diffusion probabilistic models. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2006.11239](https://doi.org/10.48550/arXiv.2006.11239).

7. [Peebles, W., and Xie, S. (2023). Scalable diffusion models with transformers. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 4195–4205](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref7).

8. Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D., Levi, Y., English, Z., Voleti, V., Letts, A., et al. (2023). Stable video diffusion: Scaling latent video diffusion models to large datasets. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2311.15127](https://doi.org/10.48550/arXiv.2311.15127).

9. Kim, M.J., Pertsch, K., Karamcheti, S., Xiao, T., Balakrishna, A., Nair, S., Rafailov, R., Foster, E., Lam, G., Sanketi, P., et al. (2024). Openvla: An open-source vision-language-action model. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2406.09246](https://doi.org/10.48550/arXiv.2406.09246).

10. [Mu, Y., Zhang, Q., Hu, M., Wang, W., Ding, M., Jin, J., Wang, B., Dai, J., Qiao, Y., and Luo, P. (2023). Embodiedgpt: Vision-language pre-training via embodied chain of thought. Adv. Neural Inf. Process. Syst. 36, 25081–25094](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref10).

11. Wang, J., Wu, Z., Li, Y., Jiang, H., Shu, P., Shi, E., Hu, H., Ma, C., Liu, Y., Wang, X., et al. (2024). Large language models for robotics: Opportunities, challenges, and perspectives. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2401.04334](https://doi.org/10.48550/arXiv.2401.04334).

12. [Alkaissi, H., and McFarlane, S.I. (2023). Artificial hallucinations in chatgpt: implications in scientific writing. Cureus 15, e35179](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref12).

13. Huang, L., Yu, W., Ma, W., Zhong, W., Feng, Z., Wang, H., Chen, Q., Peng, W., Feng, X., Qin, B., and Liu, T. (2025). A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions. Preprint at arXiv 43, 1–55. [https://doi.org/10.1145/3703155](https://doi.org/10.1145/3703155).

14. Brooks, T., Peebles, B., Holmes, C., DePue, W., Guo, Y., Jing, L., Schnurr, D., Taylor, J., Luhman, T., Luhman, E., et al. (2024). Video generation models as world simulators. [https://openai.com/research/video-generation-models-as-world-simulators](https://openai.com/research/video-generation-models-as-world-simulators).

15. Dawid, A., and LeCun, Y. (2023). Introduction to latent variable energybased models: A path towards autonomous machine intelligence. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2306.02572](https://doi.org/10.48550/arXiv.2306.02572).

16. Garrido, Q., Assran, M., Ballas, N., Bardes, A., Najman, L., and LeCun, Y. (2024). Learning and leveraging world models in visual representation learning. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2403.00504](https://doi.org/10.48550/arXiv.2403.00504).

17. Liu, H., Yan, W., Zaharia, M., and Abbeel, P. (2024). World model on million-length video and language with ringattention. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2402.08268](https://doi.org/10.48550/arXiv.2402.08268).

18. [Churchland, P.S., and Sejnowski, T.J. (1988). Perspectives on cognitive neuroscience. Science 242, 741–745](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref18).

19. [Saxe, R.R., Whitfield-Gabrieli, S., Scholz, J., and Pelphrey, K.A. (2009). Brain regions for perceiving and reasoning about other people in schoolaged children. Child Dev. 80, 1197–1209](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref19).

20. [Hobeika, L., Diard-Detoeuf, C., Garcin, B., Levy, R., and Volle, E. (2016). General and specialized brain correlates for analogical reasoning: A meta-analysis of functional imaging studies. Hum. Brain Mapp. 37, 1953–1969](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref20).

21. [Grezes, J., Fonlupt, P., Bertenthal, B., Delon-Martin, C., Segebarth, C., and Decety, J. (2001). Does perception of biological motion rely on specific brain regions? Neuroimage 13, 775–785](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref21).

22. [Fedorenko, E., Piantadosi, S.T., and Gibson, E.A.F. (2024). Language is primarily a tool for communication rather than thought. Nature 630, 575–586](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref22).

23. Zhang, J., Huang, J., Jin, S., and Lu, S. (2024). Vision-language models for vision tasks: A survey. IEEE Trans. Pattern Anal. Mach. Intell. 46, 5625–5644. [https://doi.org/10.1109/TPAMI.2024.3369699](https://doi.org/10.1109/TPAMI.2024.3369699).

24. [Madakam, S., Ramaswamy, R., and Tripathi, S. (2015). Internet of things (iot): A literature review. J. Comput. Commun. 03, 164–173](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref24).

25. [Xu, H., Han, L., Yang, Q., Li, M., and Srivastava, M. (2024). Penetrative ai: Making llms comprehend the physical world. In Proceedings of the 25th International Workshop on Mobile Computing Systems and Applications, pp. 1–7](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref25).

26. Ji, S., Zheng, X., and Wu, C. (2024). Hargpt: Are llms zero-shot human activity recognizers?. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2403.02727](https://doi.org/10.48550/arXiv.2403.02727).

27. [Zhou, L., Schellaert, W., Martı´nez-Plumed, F., Moros-Daval, Y., Ferri, C.,](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref27) and Herná ndez-Orallo, J. (2024). Larger and more instructable language [models become less reliable. Nature 634, 1–8](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref27).

28. [Gruver, N., Finzi, M., Qiu, S., and Wilson, A.G. (2024). Large language models are zero-shot time series forecasters. Adv. Neural Inf. Process. Syst. 36](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref28).

29. [Abdi, H., and Williams, L.J. (2010). Principal component analysis. WIREs Computational Stats. 2, 433–459](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref29).

30. [Tharwat, A., Gaber, T., Ibrahim, A., and Hassanien, A.E. (2017). Linear discriminant analysis: A detailed tutorial. AI communications 30, 169–190](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref30).

31. [Cieslak, M.C., Castelfranco, A.M., Roncalli, V., Lenz, P.H., and Hartline, D.K. (2020). t-distributed stochastic neighbor embedding (t-sne): A tool for eco-physiological transcriptomic analysis. Mar. Genom. 51, 100723](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref31).

32. McInnes, L., Healy, J., and Melville, J. (2018). Umap: Uniform manifold approximation and projection for dimension reduction. Preprint at arXiv. [https://doi.org/10.48550/arXiv.1802.03426](https://doi.org/10.48550/arXiv.1802.03426).

33. [Howard, A., Sandler, M., Chu, G., Chen, L.C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., et al. (2019). Searching for mobilenetv3. In Proceedings of the IEEE/CVF international conference on computer vision, pp. 1314–1324](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref33).

34. [Tan, M., and Le, Q. (2019). Efficientnet: Rethinking model scaling for convolutional neural networks. In International conference on machine learning (PMLR), pp. 6105–6114](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref34).

35. [Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., and Guo, B. (2021). Swin transformer: Hierarchical vision transformer using shifted windows. In Proceedings of the IEEE/CVF international conference on computer vision, pp. 10012–10022](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref35).

36. [Qi, C.R., Yi, L., Su, H., and Guibas, L.J. (2017). Pointnet++: Deep hierarchical feature learning on point sets in a metric space. Adv. Neural Inf. Process. Syst. 30](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref36).

37. [Hu, Q., Yang, B., Xie, L., Rosa, S., Guo, Y., Wang, Z., Trigoni, N., and Markham, A. (2020). Randla-net: Efficient semantic segmentation of large-scale point clouds. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 11108–11117](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref37).

38. [Han, J., Gong, K., Zhang, Y., Wang, J., Zhang, K., Lin, D., Qiao, Y., Gao, P., and Yue, X. (2024). Onellm: One framework to align all modalities with language. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 26584–26595](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref38).

39. Zhang, Y., Gong, K., Zhang, K., Li, H., Qiao, Y., Ouyang, W., and Yue, X. (2023). Meta-transformer: A unified framework for multimodal learning. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2307.10802](https://doi.org/10.48550/arXiv.2307.10802).

40. [Li, F., Huang, J., Gao, Y., and Dong, W. (2023). Chatiot: Zero-code generation of trigger-action based iot programs with chatgpt. In Proceedings of the 7th Asia-Pacific Workshop on Networking, pp. 219–220](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref40).

41. Cui, H., Du, Y., Yang, Q., Shao, Y., and Liew, S.C. (2023). Llmind: Orchestrating ai and iot with llms for complex task execution. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2312.09007](https://doi.org/10.48550/arXiv.2312.09007).

42. [Du, J., Jia, B., and Fu, X. (2023). Space brain: An ai autonomous spatial decision system. In CAAI International Conference on Artificial Intelligence (Springer), pp. 61–67](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref42).

43. [Yang, L., Wei, C., Yang, J., Xia, W., Yang, Y., Luo, Y., Niyato, D., Sun, L., and Liu, Z. (2025). Fuzzcode: Code large language model-based fuzz testing for industrial iot programs. IEEE Internet Things J.](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref43)

44. [Xia, Y., Chen, Y., Zhao, Y., Kuang, L., Liu, X., Hu, J., and Liu, Z. (2024). Fcllm-dt: Enpowering federated continual learning with large language models for digital twin-based industrial iot. IEEE Internet Things J. 12, 6070–6081](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref44).

45. Xu, H., Han, L., Yang, Q., Li, M., and Srivastava, M. (2024). Penetrative AI: Making LLMs comprehend the physical world. In Findings of the Association for Computational Linguistics ACL 2024. Bangkok, Thailand and virtual meeting, L.W. Ku, A. Martins, and V. Srikumar, eds. (Association for Computational Linguistics), pp. 7324–7341. [https://aclanthology.org/2024.findings-acl.437](https://aclanthology.org/2024.findings-acl.437).

46. Moody, G.B., and Mark, R.G. (2001). The impact of the mit-bih arrhythmia database. IEEE Eng. Med. Biol. Mag. 20, 45–50. [https://doi.org/10.1109/51.932724](https://doi.org/10.1109/51.932724).

47. [Yang, J., Huang, H., Zhou, Y., Chen, X., Xu, Y., Yuan, S., Zou, H., Lu, C.X., and Xie, L. (2024). Mm-fi: Multi-modal non-intrusive 4d human dataset for versatile wireless sensing. Adv. Neural Inf. Process. Syst. 36](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref47).

48. Zhang, X., Chowdhury, R.R., Gupta, R.K., and Shang, J. (2024). Large language models for time series: A survey. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2402.01801](https://doi.org/10.48550/arXiv.2402.01801).

49. [Spathis, D., and Kawsar, F. (2024). The first step is the hardest: pitfalls of representing and tokenizing temporal data for large language models. J. Am. Med. Inf. Assoc. 31, 2151–2158](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref49).

50. Singh, A.K., and Strouse, D. (2024). Tokenization counts: the impact of tokenization on arithmetic in frontier llms. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2402.14903](https://doi.org/10.48550/arXiv.2402.14903).

51. [Krishnamurthi, R., Kumar, A., Gopinathan, D., Nayyar, A., and Qureshi, B. (2020). An overview of iot sensor data processing, fusion, and analysis techniques. Sensors 20, 6076](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref51).

52. [Kim, D., and Heo, T.Y. (2022). Anomaly detection with feature extraction based on machine learning using hydraulic system iot sensor data. Sensors 22, 2479](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref52).

53. [Wu, D., Shi, H., Wang, H., Wang, R., and Fang, H. (2019). A feature-based learning system for internet of things applications. IEEE Internet Things J. 6, 1928–1937](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref53).

54. [Lin, J., Keogh, E., Wei, L., and Lonardi, S. (2007). Experiencing sax: a novel symbolic representation of time series. Data Min. Knowl. Discov. 15, 107–144](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref54).

55. [Keogh, E., Chakrabarti, K., Pazzani, M., and Mehrotra, S. (2001). Dimensionality reduction for fast similarity search in large time series databases. Knowl. Inf. Syst. 3, 263–286](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref55).

56. Poliakov, M., and Shvai, N. (2024). Multi-meta-rag: Improving rag for multi-hop queries using database filtering with llm-extracted metadata. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2406.13213](https://doi.org/10.48550/arXiv.2406.13213).

57. [Park, J.S., O’Brien, J., Cai, C.J., Morris, M.R., Liang, P., and Bernstein, M.S. (2023). Generative agents: Interactive simulacra of human behavior. In Proceedings of the 36th annual acm symposium on user interface software and technology, pp. 1–22](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref57).

58. [Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E.H., Le, Q.V., and Zhou, D. (2022). Chain-of-thought Prompting Elicits Reasoning in Large Language Models (NeurIPS)](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref58).

59. Reyes-Ortiz, J., Anguita, D., Oneto, L., and Parra, X. (2015). Smartphonebased recognition of human activities and postural transitions. UCI Machine Learning Repository. [https://doi.org/10.24432/C54G7M](https://doi.org/10.24432/C54G7M).

60. Helwig, N., Pignanelli, E., and Schtze, A. (2018). Condition monitoring of hydraulic systems. In UCI Machine Learning Repository. [https://doi.org/10.24432/C5CW21](https://doi.org/10.24432/C5CW21).

## Patterns Article

61. [Zhuravchak, A., Kapshii, O., and Pournaras, E. (2022). Human activity recognition based on wi-fi csi data-a deep neural network approach. Procedia Comput. Sci. 198, 59–66](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref61).

62. [Huang, H., Yang, J., Fang, X., Jiang, H., and Xie, L. (2023). Varifi: Variational inference for indoor pedestrian localization and tracking using imu and wifi rss. IEEE Internet Things J. 10, 9049–9061](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref62).

63. Behdin, K., Dai, Y., Fatahibaarzi, A., Gupta, A., Song, Q., Tang, S., Sang, H., Dexter, G., Zhu, S., Zhu, S., et al. (2025). Efficient ai in practice: Training and deployment of efficient llms for industry applications. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2502.14305](https://doi.org/10.48550/arXiv.2502.14305).

64. Fang, L., Yu, X., Cai, J., Chen, Y., Wu, S., Liu, Z., Yang, Z., Lu, H., Gong, X., Liu, Y., et al. (2025). Knowledge distillation and dataset distillation of large language models: Emerging trends, challenges, and future directions. Preprint at arXiv. [https://doi.org/10.48550/arXiv.2504.14772](https://doi.org/10.48550/arXiv.2504.14772).

65. [Douzandeh Zenoozi, A., Erhan, L., Liotta, A., and Cavallaro, L. (2025). A comparative study of neural network pruning strategies for industrial applications. Front. Comput. Sci. 7, 1563942](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref65).

66. [Lang, J., Guo, Z., and Huang, S. (2024). A comprehensive study on quantization techniques for large language models. In 2024 4th International Conference on Artificial Intelligence, Robotics, and Communication (ICAIRC) (IEEE), pp. 224–231](http://refhub.elsevier.com/S2666-3899%2825%2900277-6/sref66).

67. An, T. (2025). Morpheus-an/iot-agent: cell patterns (v1.0.0). Zenodo. [https://doi.org/10.5281/zenodo.17310907](https://doi.org/10.5281/zenodo.17310907).