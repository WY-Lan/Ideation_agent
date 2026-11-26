**Perspective**

# Agentic AI as a coordination paradigm in digital health and agri-food systems

Anand K. Gavai<sup>1,2</sup>,\* and Miranda P.M. Meuwissen<sup>2</sup>

<sup>1</sup>Industrial Engineering & Business Information Systems, University of Twente, Enschede, the Netherlands

<sup>2</sup>Business Economics Group, Wageningen University and Research, Wageningen, the Netherlands

\*Correspondence: [anand.gavai@gmail.com](mailto:anand.gavai@gmail.com)

[https://doi.org/10.1016/j.patter.2026.101496](https://doi.org/10.1016/j.patter.2026.101496)

**THE BIGGER PICTURE** Digital health technologies promise more personalized care, improved prevention, and better population health. Yet many digital health systems struggle to scale or to earn public trust despite rapid advances in artificial intelligence and data analytics. A central reason is that these infrastructures are often designed as technical solutions to problems that are fundamentally institutional. They depend on governance arrangements, regulatory compliance, and social consent elements that are rarely embedded into system design from the outset. As a result, interoperability remains fragile, accountability unclear, and public confidence difficult to sustain.

These challenges are not unique to healthcare. Similar barriers recur in other data-intensive domains, such as greenhouse agriculture and environmental monitoring, where large volumes of valuable data are generated continuously but remain difficult to reuse. Across sectors, fragmented governance, proprietary platforms, and ambiguous responsibility structures limit transparency and data sharing even when technical capabilities exist. By comparing digital health and agri-food data infrastructures, this perspective shows why technical innovation alone cannot overcome these constraints. Reimagining digital infrastructures as institutional systems where governance, ethics, and interoperability are treated as first-class design concerns opens new possibilities for trustworthy, cross-domain data use. Such an approach is essential not only for advancing digital health but also for addressing broader societal challenges at the intersection of health, food systems, and environmental sustainability.

## SUMMARY

Digital health and agri-food data systems increasingly rely on sophisticated machine learning and data-sharing infrastructures. Yet persistent challenges in scalability, accountability, and public trust indicate that technical capability alone does not resolve systemic failure. This perspective argues that these limitations primarily arise from architectural misalignment with governance rather than from algorithmic insufficiency. Through a comparative examination of federated learning, blockchain-based infrastructures, and FAIR-aligned platforms, recurring coordination bottlenecks are identified across both health and agricultural domains. Building on these observations, this perspective introduces an agentic coordination model in which task-bounded agentic components operate under explicit institutional and regulatory constraints. The model context protocol (MCP) is presented as a reference mechanism for mediating policy, provenance, and accountability across distributed agents without centralizing control. Rather than prescribing a universal solution, this work frames agentic architectures as a governance-aware design space for future digital health and food systems.

## INTRODUCTION

Digital infrastructures in health and agriculture are undergoing rapid transformation, driven by advances in artificial intelligence, distributed data architectures, and large-scale analytics. Despite these advances, many deployed systems continue to struggle with interoperability, reproducibility, regulatory alignment, and institutional trust. These challenges persist even as technical performance improves, suggesting that architectural design choices rather than algorithmic limitations play a decisive role in shaping system outcomes.<sup>1–3</sup> Similar coordination, accountability, and trust failures have been documented across digital health infrastructures,<sup>4</sup> public sector data platforms, and agricultural data ecosystems,<sup>5,6</sup> indicating that these challenges are systemic rather than domain specific.

![](images/page_1_image_2.jpg)

Figure 1. Evolution of digital health architectures and governance capabilities Conceptual evolution of digital data architectures in health and agri-food systems, highlighting shifts in coordination, governance, and institutional responsibility across centralized, federated, and interoperability-focused paradigms.

In practice, coordination failures across digital health and agrifood systems rarely arise from algorithmic limitations alone. They often reflect layered institutional constraints that manifest at the level of decision-making: a system may ‘‘not be able’’ to act due to technical limitations, ‘‘lack the resources’’ to act due to administrative capacity, ‘‘decline to act’’ due to political or organizational priorities, or ‘‘be prohibited from acting’’ due to ethical or legal obligations. These distinct yet interacting constraints help explain why data-driven interventions frequently stall despite technical feasibility and why coordination, rather than optimization, emerges as the dominant challenge.

Across domains, similar patterns recur, as evidenced by persistent barriers in clinical data sharing,<sup>7</sup> agricultural data governance, and digital infrastructure development.<sup>4,8,9</sup> Health data platforms face difficulties in coordinating across institutional boundaries, while agri-food systems encounter comparable barriers in data sharing, provenance, and accountability. In both contexts, governance obligations are frequently addressed downstream, through audits or compliance layers, rather than embedded into system architecture. This separation between technical execution and institutional oversight has contributed to fragmented responsibility and limited scalability.

This perspective examines these challenges through a governance-oriented lens, focusing on how architectural paradigms shape coordination rather than on task-level performance. By comparing dominant approaches and synthesizing their limitations, the article motivates a shift toward architectures that explicitly integrate institutional constraints into system design.

This perspective proceeds in three steps. First, it analyzes pre-vailing digital data architectures through a comparative governance lens. Second, it synthesizes recurring coordination failures observed across health and agricultural systems. Third, it introduces an agentic coordination framework, instantiated through the model context protocol (MCP), as a conceptual response to these systemic constraints. Rather than proposing a new technical standard, this perspective examines how architectural design choices condition governance outcomes and uses this analysis to motivate a coordination-oriented alternative.

## CONCEPTUAL COMPARISON OF ARCHITECTURAL PARADIGMS

Figure 1 presents a conceptual comparison of three dominant architectural paradigms, federated learning,<sup>10</sup> blockchainbased infrastructures,<sup>11</sup> and FAIR-aligned data platforms,<sup>12,13</sup> across governance-relevant dimensions. The comparison emphasizes structural trade-offs rather than empirical performance, highlighting how design assumptions influence accountability, coordination, and institutional alignment.

Federated learning emphasizes decentralized computation and privacy preservation yet often relies on implicit trust in coordinating entities and opaque aggregation processes. Blockchain-based infrastructures foreground immutability and transparency but can struggle with institutional adaptability and governance evolution. FAIR-aligned platforms promote interoperability and reuse but frequently depend on voluntary compliance and external enforcement mechanisms. Empirical studies in both healthcare and agri-food contexts show that federated learning<sup>14</sup> reduces data centralization while introducing new **Figure 2. Relative alignment of digital architectures with GDPR, FAIR, and the EU AI Act**

![](images/page_2_chart_2.jpg)

Qualitative comparison of dominant architectural paradigms across governance dimensions. The schematic scores illustrate relative trade-offs discussed in the literature and are intended for conceptual comparison rather than quantitative evaluation.

challenges related to privacy leakage,<sup>15</sup> coordination overhead, and trust in aggregation mechanisms.<sup>16</sup> Although blockchain technologies are frequently proposed for traceability and provenance in healthcare and food supply chains, their governance implications, scalability constraints, and institutional adaptability remain contested.<sup>17–19</sup> Evidence from biomedical research, omics data sharing, and agri-food systems highlights both the benefits and practical limitations of FAIR adoption, particularly regarding metadata quality, incentives, and institutional enforcement.<sup>12,20–22</sup>

Viewed collectively, these paradigms demonstrate that governance challenges are not incidental implementation issues but rather emerge from foundational architectural choices. Figure 1 therefore serves as a qualitative reference point for understanding how technical design decisions shape institutional outcomes rather than as a benchmark for system performance.

## DEFINITION OF AGENTIC ARCHITECTURES

In this work, the term ‘‘agentic’’ refers to software entities capable of performing delegated tasks within explicitly bounded goals, operating under predefined institutional, regulatory, and contextual constraints. Unlike autonomous systems, agentic architectures do not imply independent goal formation or self-directed optimization. Instead, agency is limited, inspectable, and contingent on external policy, provenance, and oversight mechanisms.<sup>23,24</sup>

This framing emphasizes coordination and accountability rather than autonomy. Agentic systems are positioned as intermediaries that execute constrained actions within governanceaware environments rather than as independent decisionmakers. Such an interpretation aligns agency with institutional responsibility and enables the embedding of governance requirements directly into system operation.

## ANALYTICAL FRAMEWORK

The analytical framework adopted here is comparative and conceptual, drawing on peer-reviewed literature, policy documents, and documented system deployments. Rather than evaluating technical performance metrics, the analysis focuses on how architectural paradigms structure coordination, accountability, and institutional alignment across domains.

The framework examines how design assumptions, such as decentralization, immutability, or interoperability, interact with governance requirements in practice. By applying a consistent set of governance-oriented criteria, the analysis surfaces cross-domain patterns that may not be apparent when systems are evaluated solely within their original application contexts. This governance-oriented perspective builds on institutional theories of digital infrastructure and data governance that emphasize coordination work, accountability structures, and sociotechnical alignment.<sup>1,23</sup>

## COMPARATIVE ANALYSIS OF EXISTING PARADIGMS

Across paradigms, recurring limitations emerge. Mechanisms designed to protect privacy or ensure transparency often introduce new coordination burdens, while systems optimized for technical performance may obscure responsibility and accountability.<sup>25,26</sup> Such trade-offs have been repeatedly observed in federated and distributed systems, where technical safeguards interact with organizational complexity and governance capacity.<sup>4,27</sup> These patterns appear consistently across health<sup>28</sup> and agricultural contexts,<sup>29</sup> suggesting that they reflect structural constraints rather than domain-specific failures. Figure 2 contrasts dominant architectural paradigms along governance-relevant dimensions discussed in the literature.

## GOVERNANCE REFUSALS AND DESIGN BOUNDARIES

The analysis reveals a set of governance-related refusals that shape the proposed architectural direction. These include refusals to centralize authority, to automate normative judgment, and to substitute technical compliance for institutional responsibility. Such refusals are not limitations of implementation but intentional design constraints. These design boundaries align with data protection principles articulated in the General Data Protection Regulation (GDPR), particularly regarding purpose limitation, accountability, and the avoidance of unjustified centralization of personal data.<sup>30</sup> Similarly, emerging requirements under the European Union Artificial Intelligence Act (EU AI Act) emphasize human oversight and context-sensitive risk management, reinforcing the refusal to automate normative judgment within agentic coordination architectures.<sup>31</sup> Beyond formal regulation, recent scholarship has highlighted the need for complementary audit ecosystems involving technical, institutional, and civil society actors, suggesting that architectural accountability cannot be reduced to statutory compliance alone.<sup>32</sup>

![](images/page_3_image_2.jpg)

Figure 3. From personalized nutrition pipelines to context-aware agentic coordination Proposed reference architecture for agentic co-ordination, illustrating how agentic components interact with policy, provenance, and data services within a governance-aware environment.

By articulating what the architecture does not attempt to do, these boundaries clarify the conditions under which coordination can remain accountable. They also motivate the transition toward an agentic coordination model that embeds governance considerations directly into system operation rather than addressing them post hoc. These architectural refusals resonate with regulatory and governance debates surrounding data protection, trustworthy AI oversight, and the growing recognition that accountability requires complementary audit ecosystems beyond statutory compliance.<sup>32,33</sup>

## AGENTIC COORDINATION AND THE MCP

Building on the identified limitations, this work proposes an agentic coordination model in which agentic components operate within explicitly defined policy and provenance contexts. In this work, the term ‘‘agentic’’ refers specifically to agentic AI systems-computational components capable of goal-directed action under explicit contextual, institutional, and governance constraints rather than to generic software agents or unconstrained autonomous systems. The MCP<sup>34</sup> is introduced as a reference mechanism for mediating interactions among agents, data resources, and governance constraints.<sup>35</sup> The feasibility of such coordination depends on shared semantic infrastructures, including ontologies and controlled vocabularies, which play a critical role in interoperability across health and life science domains.<sup>36,37</sup>

Rather than functioning as a centralized authority, the MCP structures how contextual information, such as policy rules, data lineage, and accountability requirements, is made available to agents at execution time. This approach enables distributed coordination while preserving institutional oversight and traceability.<sup>35</sup>

![](images/page_4_image_2.jpg)

Figure 4. Governance-aware multi-agent coordination using the model context protocol

Alternative reference configuration demonstrating agentic coordination across institutional boundaries, emphasizing distributed control and contextual policy mediation.

The adoption of MCP-like mechanisms introduces non-trivial operational considerations. Policy formalization, ontology maintenance,38 and agent certification require sustained institutional investment. Without shared infrastructure or intermediaries, these requirements may disadvantage smaller organizations or resource-constrained settings, highlighting the importance of governance support structures alongside technical design.

## PROPOSED REFERENCE ARCHITECTURES

Figures 3 and 4 illustrate proposed reference architectures that instantiate agentic coordination within governance-aware environments. These diagrams depict conceptual deployment patterns rather than observed systems, emphasizing structural relationships among agents, policy services, and data resources. Figure 3 illustrates agentic coordination within a single institutional context, while Figure 4 extends the same coordination logic across institutional boundaries, highlighting differences in governance scope rather than architectural mechanism.

The reference architectures are intended to support discussion of coordination logic and institutional integration rather than prescribe specific implementation choices. They demonstrate how governance constraints can be made operational through architectural design without centralizing control.

## DISCUSSION

The findings presented here suggest that reproducibility, accountability, and trust in digital health and agricultural systems emerge less from algorithmic sophistication than from institutional alignment. Architectural choices that separate technical execution from governance oversight risk reproducing coordination failures even as computational capability improves.

Agentic coordination reframes reproducibility as a governance property rather than a purely technical one, emphasizing traceability, policy context, and institutional responsibility. This shift raises ethical considerations<sup>39</sup> related to collective consent, shared stewardship,<sup>23</sup> and the distribution of administrative burden across stakeholders.<sup>33</sup> Prior work in biomedical ethics and data governance underscores that collective consent, stewardship models, and auditability are essential complements to technical design in sustaining public trust.<sup>40</sup>

Rather than resolving these tensions, the proposed framework makes them explicit, enabling more deliberate institutional negotiation. In doing so, it positions governance-aware architecture as a prerequisite for sustainable digital infrastructure rather than as an optional compliance layer. Taken together, these observations point toward practical pathways for building open, reproducible, and trustworthy digital infrastructures across food and health systems.

This perspective argues that persistent failures in digital health and agri-food data systems reflect architectural misalignment with governance rather than insufficient technical capability. Examining dominant paradigms through a comparative lens highlights the need for coordination mechanisms that embed institutional constraints directly into system design.

Agentic coordination frameworks, exemplified by the MCP, offer a conceptual pathway toward governance-aware digital infrastructure. Their evaluation should prioritize accountability, traceability, and institutional fit over predictive performance alone. Regulatory sandboxes and shared public infrastructure may provide important venues for testing such approaches under real-world conditions.

## ACKNOWLEDGMENTS

This work was supported through the ’High Tech for a Sustainable Future’ capacity building programme of the 4TU Federation in the Netherlands.

## DECLARATION OF INTERESTS

The authors declare no competing interests.

## DECLARATION OF GENERATIVE AI AND AI-ASSISTED TECHNOLOGIES IN THE WRITING PROCESS

During the preparation of this manuscript, generative artificial intelligence (AI) tools were used to improve the narrative flow, enhance clarity, and make the content more accessible to a broad audience. The authors take full responsibility for the integrity, accuracy, and content of the publication.

## REFERENCES

1. Yeow, A., Lim, W.-K., and Faraj, S. (2025). Digital Infrastructure Development Through Digital Infrastructuring Work: An Institutional Work Perspective. J. Assoc. Inform. Syst. 26, 66–94. [https://doi.org/10.17705/1jais.00900](https://doi.org/10.17705/1jais.00900).

2. Janssen, M., and Kuk, G. (2016). The challenges and limits of big data algorithms in technocratic governance. Gov. Inf. Q. 33, 371–377. [https://doi.org/10.1016/j.giq.2016.08.011](https://doi.org/10.1016/j.giq.2016.08.011).

3. Micheli, M., Ponti, M., Craglia, M., and Berti Suman, A. (2020). Emerging models of data governance in the age of datafication. Big Data Soc. 7, 2053951720948087. [https://doi.org/10.1177/2053951720948087](https://doi.org/10.1177/2053951720948087).

4. Van Panhuis, W.G., Paul, P., Emerson, C., Grefenstette, J., Wilder, R., Herbst, A.J., Heymann, D., and Burke, D.S. (2014). A systematic review of barriers to data sharing in public health. BMC Public Health 14, 1144. [https://doi.org/10.1186/1471-2458-14-1144](https://doi.org/10.1186/1471-2458-14-1144).

5. Ye, L. (2025). Digital economy and high-quality agricultural development. Int. Rev. Econ. Finance 99, 104028. [https://doi.org/10.1016/j.iref.2025.104028](https://doi.org/10.1016/j.iref.2025.104028).

6. Lokers, R., Knapen, R., Janssen, S., Van Randen, Y., and Jansen, J. (2016). Analysis of Big Data technologies for use in agro-environmental science. Environ. Model. Software 84, 494–504. [https://doi.org/10.1016/j.envsoft.2016.07.017](https://doi.org/10.1016/j.envsoft.2016.07.017).

7. Zhang, R., George, A., Kim, J., Johnson, V., and Ramesh, B. (2019). Benefits of Blockchain Initiatives for Value-Based Care: Proposed Framework. J. Med. Internet Res. 21, e13595. [https://doi.org/10.2196/13595](https://doi.org/10.2196/13595).

8. Chen, A.T.-Y., and Thio, K.W. (2021). Exploring the drivers and barriers to uptake for digital contact tracing. Soc. Sci. Humanit. Open 4, 100212. [https://doi.org/10.1016/j.ssaho.2021.100212](https://doi.org/10.1016/j.ssaho.2021.100212).

9. Eastwood, C.R., Edwards, J.P., and Turner, J.A. (2021). Review: Anticipating alternative trajectories for responsible Agriculture 4.0 innovation in livestock systems. Animal 15, 100296. [https://doi.org/10.1016/j.ani-mal.2021.100296](https://doi.org/10.1016/j.animal.2021.100296).

10. Gavai, A., Bouzembrak, Y., Mu, W., Martin, F., Kaliyaperumal, R., Soest, J.v., Choudhury, A., Heringa, J., Dekker, A., and Marvin, H. (2022). A federated learning approach to data sharing in a food supply chain (In Review) [https://doi.org/10.21203/rs.3.rs-2350301/v1](https://doi.org/10.21203/rs.3.rs-2350301/v1).

11. Ahmad, R.W., Salah, K., Jayaraman, R., Yaqoob, I., Omar, M., and Ellahham, S. (2021). Blockchain-Based Forward Supply Chain and Waste Management for COVID-19 Medical Equipment and Supplies. IEEE Access 9, 44905–44927. [https://doi.org/10.1109/ACCESS.2021.3066503](https://doi.org/10.1109/ACCESS.2021.3066503).

12. Giuffrida, R., De Majo, C., Giuffrida, M., and Broadbent, I.D. (2025). FAIR data management practices to introduce circular economy in aquaculture: benefits, barriers and a preliminary roadmap. Int. J. Data Sci. Anal. 20, 4995–5015. [https://doi.org/10.1007/s41060-025-00765-4](https://doi.org/10.1007/s41060-025-00765-4).

13. Heringa, J., Dumon, O., van der Lei, J., Sansone, S.-A., Brookes, A.J., Dillo, I., da Silva Santos, L.B., Grethe, J.S., Goble, C., Waagmeester, A., et al. (2016). The FAIR Guiding Principles for Scientific Data Management and Stewardship (Scientific Data). [https://doi.org/10.1038/sdata.2016.18](https://doi.org/10.1038/sdata.2016.18).

14. Rahman, M.A., Bristy, I.J., Islam, M.I., and Tabassum, M. (2025). Federated Learning for Secure Inter-Agency Data Collaboration in Critical Infrastructure. Saudi J. Eng. Technol. 10, 421–430. [https://doi.org/10.36348/sjet.2025.v10i09.005](https://doi.org/10.36348/sjet.2025.v10i09.005).

15. Melis, L., Song, C., De Cristofaro, E., and Shmatikov, V. (2019). Exploiting Unintended Feature Leakage in Collaborative Learning. In 2019 IEEE Symposium on Security and Privacy (SP) (IEEE), pp. 691–706. [https://doi.org/10.1109/SP.2019.00029](https://doi.org/10.1109/SP.2019.00029).

16. Mateus, P., Savino, M., Capocchiano, N.D., Berbee, M., Gambacorta, M.A., Chiloiro, G., Willems, Y.C.P., Damiani, A., Osong, B., Dekker, A., and Bermejo, I. (2025). Predicting near-complete pathological response to (chemo)radiotherapy in patients with rectal cancer: A federated learning study. Med. Phys. 52, e18034. [https://doi.org/10.1002/mp.18034](https://doi.org/10.1002/mp.18034).

17. Udechukwu, L.M., Olaniyi, O.M., Oluyinka, E.A., Olateju, O.O., and Olasege, R.O. (2025). Blockchain-Enabled Secure Credentialing and Access Management for Remote Healthcare Providers and Patients Across Fragmented Digital Health Platforms. Asian J. Res. Com. Sci. 18, 18–31. [https://doi.org/10.9734/ajrcos/2025/v18i11776](https://doi.org/10.9734/ajrcos/2025/v18i11776).

18. Payandeh, R., Delbari, A., Fardad, F., Helmzadeh, J., Shafiee, S., and Ghatari, A.R. (2025). Unraveling the potential of blockchain technology in enhancing supply chain traceability: A systematic literature review and modeling with ISM. Blockchain: Research and Applications 6, 100240. [https://doi.org/10.1016/j.bcra.2024.100240](https://doi.org/10.1016/j.bcra.2024.100240).

19. Lukacs, M., Toth, F., Horvath, R., Solymos, G., Alpár, B., Varga, P., Kertesz, I., Gillay, Z., Baranyai, L., Felfoldi, J., et al. (2025). Advanced Digital Solutions for Food Traceability: Enhancing Origin, Quality, and Safety Through NIRS, RFID, Blockchain, and IoT. JSAN 14, 21. [https://doi.org/10.3390/jsan14010021](https://doi.org/10.3390/jsan14010021).

20. Wilkinson, M.D., Verborgh, R., Bonino da Silva Santos, L.O., Clark, T., Swertz, M.A., Kelpin, F.D.L., Gray, A.J.G., Schultes, E.A., van Mulligen, E.M., Ciccarese, P., et al. (2017). Interoperability and FAIRness through a novel combination of Web technologies. PeerJ Comput. Sci. 3, e110. [https://doi.org/10.7287/peerj.preprints.2522v2](https://doi.org/10.7287/peerj.preprints.2522v2).

21. Radha, S.K., Kuehlkamp, A., and Nabrzyski, J. (2025). Advancing Transparency and Responsibility in Machine Learning: The Critical Role of FAIR Principles - A Comprehensive Review. ACM J. Responsib. Comput. 2, 1–38. [https://doi.org/10.1145/3768151](https://doi.org/10.1145/3768151).

22. Wolf, M., Logan, J., Mehta, K., Jacobson, D., Cashman, M., Walker, A.M., Eisenhauer, G., Widener, P., and Cliff, A. (2021). Reusability First: Toward FAIR Workflows. In 2021 IEEE International Conference on Cluster Computing (CLUSTER) (IEEE), pp. 444–455. [https://doi.org/10.1109/Clus-ter48925.2021.00053](https://doi.org/10.1109/Cluster48925.2021.00053).

23. Bartlett, B. (2024). Towards Accountable, Legitimate and Trustworthy AI in Healthcare: Enhancing AI Ethics with Effective Data Stewardship. New Bioeth. 30, 285–309. [https://doi.org/10.1080/20502877.2025.2482282](https://doi.org/10.1080/20502877.2025.2482282).

24. Bé lisle-Pipon, J.-C., Powell, M., English, R., Malo, M.-F., Ravitsky, V.; Bridge2AI–Voice Consortium, and Bensoussan, Y. (2024). Stakeholder perspectives on ethical and trustworthy voice AI in health care. Digit. Health 10. 20552076241260407. [https://doi.org/10.1177/20552076241260407](https://doi.org/10.1177/20552076241260407).

25. [Zhu, L., Liu, Z., and Han, S. (2019). Deep Leakage from Gradients. In Advances in Neural Information Processing Systems, H. Wallach, H. Laro](http://refhub.elsevier.com/S2666-3899%2826%2900005-X/sref25)chelle, A. Beygelzimer, F. d’Alché-Buc, E. Fox, and R. Garnett, eds. [(Curran Associates, Inc.)](http://refhub.elsevier.com/S2666-3899%2826%2900005-X/sref25).

26. Nasr, M., Shokri, R., and Houmansadr, A. (2019). Comprehensive Privacy Analysis of Deep Learning: Passive and Active White-box Inference Attacks against Centralized and Federated Learning. In 2019 IEEE Symposium on Security and Privacy (SP) (IEEE), pp. 739–753. [https://doi.org/10.1109/SP.2019.00065](https://doi.org/10.1109/SP.2019.00065).

27. Dembani, R., Karvelas, I., Akbar, N.A., Rizou, S., Tegolo, D., and Fountas, S. (2025). Agricultural data privacy and federated learning: A review of challenges and opportunities. Comput. Electron. Agric. 232, 110048. [https://doi.org/10.1016/j.compag.2025.110048](https://doi.org/10.1016/j.compag.2025.110048).

28. Corbie, G., D’Agostino, E.M., Knox, S., Richmond, A., Woods, C.W., Dave, G., Perreira, K.M., Marsolo, K., Wruck, L.M., Kibbe, W.A., and Cohen-Wolkowiez, M. (2022). RADx-UP Coordination and Data Collection: An Infrastructure for COVID-19 Testing Disparities Research. Am. J. Public Health 112, S858–S863. [https://doi.org/10.2105/AJPH.2022.306953](https://doi.org/10.2105/AJPH.2022.306953).

29. Gavai, A.K., Bouzembrak, Y., Xhani, D., Sedrakyan, G., Meuwissen, M.P.M., Souza, R.G.-S., Marvin, H.J.P., and Van Hillegersberg, J. (2025). Agricultural Data Privacy: Emerging Platforms & Strategies. Food Human. 4, 100542. [https://doi.org/10.1016/j.foohum.2025.100542](https://doi.org/10.1016/j.foohum.2025.100542).

30. Voigt, P., and Von Dem Bussche, A. (2017). The EU General Data Protection Regulation (GDPR) (Springer International Publishing). [https://doi.org/10.1007/978-3-319-57959-7](https://doi.org/10.1007/978-3-319-57959-7).

31. Smuha, N.A. (2025). Regulation 2024/1689 of the Eur. Parl. & Council of June 13, 2024 (EU Artificial Intelligence Act). Int. Leg. Mater. 64, 1234–1381. [https://doi.org/10.1017/ilm.2024.46](https://doi.org/10.1017/ilm.2024.46).

32. Hartmann, D., De Pereira, J.R.L., Streitbö rger, C., and Berendt, B. (2025). Addressing the regulatory gap: moving towards an EU AI audit ecosystem beyond the AI Act by including civil society. AI Ethics 5, 3617–3638. [https://doi.org/10.1007/s43681-024-00595-3](https://doi.org/10.1007/s43681-024-00595-3).

33. Hummel, P., Braun, M., Tretter, M., and Dabrock, P. (2021). Data sovereignty: A review. Big Data Soc. 8, 2053951720982012. [https://doi.org/10.1177/2053951720982012](https://doi.org/10.1177/2053951720982012).

34. Model Context Protocol. ([https://modelcontextprotocol.io/docs/getting-started/intro](https://modelcontextprotocol.io/docs/getting-started/intro)).

35. Hou, X., Zhao, Y., Wang, S., and Wang, H. (2025). Model Context Protocol (MCP): Landscape, Security Threats, and Future Research Directions. Preprint at arXiv. [https://doi.org/10.48550/ARXIV.2503.23278](https://doi.org/10.48550/ARXIV.2503.23278).

36. Ambalavanan, R., Snead, R.S., Marczika, J., Towett, G., Malioukis, A., and Mbogori-Kairichi, M. (2025). Ontologies as the semantic bridge between artificial intelligence and healthcare. Front. Digit. Health 7, 1668385. [https://doi.org/10.3389/fdgth.2025.1668385](https://doi.org/10.3389/fdgth.2025.1668385).

37. Ayams J.N., Okunlola F.O., Chimbekujwo K.I., Taiwo D.I., Oyewole O.A., Adetunji C.O., Adetuyi B.O., Chinazaekpele C.C., Adetuyi T.G., Okunlola A.R., et al. Domain specific semantic categories in biomedical applications. Mining Biomedical Text, Images and Visual Features for Information Retrieval. Elsevier; S. Dash, S.K. Pani, W.P. Dos Santos, J.Y. Chen, eds. 2025. p. 607–634. doi:10.1016/B978-0-443-15452-2.00029-7.

38. McLaughlin, J., Lagrimas, J., Iqbal, H., Parkinson, H., and Harmse, H. (2025). OLS4: a new Ontology Lookup Service for a growing interdisci-

plinary knowledge ecosystem. Bioinformatics 41, btaf279. [https://doi.org/10.1093/bioinformatics/btaf279](https://doi.org/10.1093/bioinformatics/btaf279).

39. Iniesta, R. (2025). The human role to guarantee an ethical AI in healthcare: a five-facts approach. AI Ethics 5, 385–397. [https://doi.org/10.1007/s43681-023-00353-x](https://doi.org/10.1007/s43681-023-00353-x).

40. Kass, N.E., Faden, R.R., Angus, D.C., and Morain, S.R. (2025). Making the Ethical Oversight of All Clinical Trials Fit for Purpose. JAMA 333, 75–80. [https://doi.org/10.1001/jama.2024.0269](https://doi.org/10.1001/jama.2024.0269).

## About the authors

**Anand K. Gavai** is a digital health scientist and AI systems architect working at the intersection of health, food, and environmental data infrastructures. His work focuses on privacy-preserving and governance-aware AI architectures, including federated, semantic, and agentic multi-agent systems for cross-domain decision support. He is involved in the 4TU-Redesign program on data-driven food systems and has led or contributed to the design of scalable data platforms across academic, public sector, and applied research contexts under European regulatory frameworks such as GDPR and the EU AI Act. He holds a PhD in Bayesian networks and data integration.

**Miranda Meuwissen** is professor of business economics at Wageningen University & Research, the Netherlands, and academic director of the Executive MBA Leadership in Food & Agribusiness track. She leads the 4TU-Redesign program ‘‘Rethinking the food system together: designing a high-tech and data-driven food system of the future’’ and coordinates the Wageningen Global Sustainability Program INTRINSIC, which focuses on resilience, governance, and sustainable transitions in agri-food systems. She holds a PhD in agricultural economics from Wageningen University.