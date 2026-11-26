# SELLING INFORMATION WHILE BEING AN INTERESTED PARTY

**ARXIV PREPRINT**

**Matteo Castiglioni Politecnico di Milano** matteo.castiglioni@polimi.it

**Alberto Marchesi Politecnico di Milano** alberto.marchesi@polimi.it

**Francesco Bacchiocchi Politecnico di Milano** francesco.bacchiocchi@polimi.it

**Giulia Romano Politecnico di Milano** giulia.romano@polimi.it

**Nicola Gatti Politecnico di Milano** nicola.gatti@polimi.it

**February 1, 2023**

## ABSTRACT

**We study the algorithmic problem faced by an information holder (**seller**) who** wants to optimally sell such information **to a budged-constrained decision maker (**buyer**) that has to undertake some action. Differently from previous works addressing this problem, we consider the case in which the seller is an** interested party**, as the action chosen by the buyer does** not **only influence their utility, but also seller’s one. This happens in many real-world settings, where the way in which businesses use acquired information may positively or negatively affect the seller, due to the presence of externalities on the information market. The utilities of both the seller and the buyer depend on a random** state of nature**, which is revealed to the seller, but it is unknown to the buyer. Thus, the seller’s goal is to (partially) sell their information about the state of nature to the buyer, so as to concurrently maximize revenue and induce the buyer to take a desirable action.**

**We study settings in which buyer’s budget and utilities are determined by a random buyer’s** type **that is unknown to the seller. In such settings, an optimal** protocol **for the seller must propose to the buyer a** menu **of information-revelation policies to choose from, with the latter acquiring one of them by paying its corresponding** price**. Moreover, since in our model the seller is an interested party, an optimal protocol must also prescribe the seller to pay back the buyer contingently on their action.**

**First, we show that the problem of computing a seller-optimal protocol can be solved in polynomial time. This result relies on a quadratic formulation of the problem, which we solve by means of a linear programming relaxation. Next, we switch the attention to the case in which a seller’s protocol employs a single information-revelation policy, rather than proposing a menu. In such a setting, we show that computing a seller-optimal protocol is** APX**-hard, even when either the number of actions or that of states of nature is fixed. We complement such a negative result by providing a quasi-polynomial-time approximation algorithm that, given any** $\rho   >   0$ **a**nd $\epsilon \; > \; 0$ as input, provides a **multiplicative approximation** $\rho$ **of the optimal seller’s expected utility, by only suffering a negligible** $2 ^ { - \Omega ( \hat { 1 } / \rho ) } +$ **ǫ additive loss. Such an algorithm runs in polynomial time whenever either the number of buyer’s actions or that of states of nature is fixed. In order to derive our results, we draw a connection between our information-selling problem and principal-agent problems with observable actions. Finally, we complete the picture of the computational complexity of finding seller-optimal protocols without menus by providing additional results for the specific setting in which the buyer has limited liability, and by designing a polynomial-time algorithm for the case in which buyer’s types are fixed.**

## 1 Introduction

**Nowadays, there is a terrific amount of information being collected on the Web and other online platforms. Such information ranges from consumer preferences,** e.g.**, in e-commerce and streaming websites, to credit reports and location histories. As a result, recent years have witnessed the born and exponential blowout of markets where specialized companies sell information that is valuable to other businesses, such as advertisers, retailers, and loan providers.**

**Very recently, information markets have also received the attention of the algorithmic game theory research community. However, while works addressing classical settings such as auctions (Daskalakis and Syrgkanis, 2022), signaling (Dughmi and Xu, 2019), and contract design (Dütting et al., 2019) are now proliferating, only few papers studied the problem of information selling, with (Babaioff et al., 2012) and (Chen et al., 2020) constituting two notable examples.**

**We study the algorithmic problem faced by an information holder (**seller**) who** wants to optimally sell such information **to a budged-constrained decision maker (**buyer**) that has to undertake some action. Differently from previous works addressing such a problem (see,** $e . g .$ **, (Chen et al., 2020)), we consider the case in which the seller is an** interested party**, as the action chosen by the buyer does** not **only influence their utility, but also seller’s one. This happens in many real-world settings, where the way in which businesses use acquired information may positively or negatively affect the seller, due to the presence of externalities on the information market. The utilities of both the seller and the buyer depend on a** state of nature **that is drawn according to a commonly-known probability distribution. The realized state of nature is revealed to the seller, while it remains unknown to the buyer. Thus, the seller’s goal is to (partially) sell their information about the state of nature to the buyer, so as to concurrently maximize revenue and induce the buyer to take a desirable action.**

**We study settings in which buyer’s budget and utilities are determined by a random buyer’s** type **that is unknown to the seller. In such settings, in order to optimally sell information, the seller has to commit upfront to a** protocol **working as follows. First, the seller proposes to the buyer a** menu **of information-revelation policies to choose from, and the latter acquires an expected-utility-maximizing one according to their (private) type, by paying its corresponding** price. **By building on the** Bayesian persuasion **framework introduced by Kamenica and Gentzkow (2011), an informationrevelation policy is implemented as a** signaling scheme**, which is a randomized mapping from states of nature to signals issued to the buyer. Then, the realized state of nature is disclosed to the seller, who reveals information about it to the buyer according to the acquired signaling scheme. Finally, the buyer selects a best-response action according to the just acquired information, and the seller pays back the buyer with a** payment **which depends on both the chosen action and the signal that has been previously sent by the seller. Our protocol extends the one of Chen et al. (2020) by adding a final payment from the seller to the buyer. As we show later, this is crucial in order to design seller-optimal protocols in our setting where the seller is an interested party, since the latter is** not **only concerned with revenue, but also with the buyer’s action. Moreover, the addition of payments from the buyer to the seller is also reasonable in many real-world scenarios. For instance, think of a case in which the information holder asks the buyer to deposit additional money, and this is given back to them only if the performed action respects some given rules on which the two parties agreed upfront.**

## 1.1 Original Contributions

**After introducing all the needed concepts in Section 2, we start providing our results in Section 3, where we analyze the case of general protocols in which the seller proposes a menu of signaling schemes to the buyer. We show that a seller-optimal protocol can be computed in polynomial time. In order to do that, we first formulate the problem of finding a seller-optimal protocol as a quadratic problem. Then, we show that one can focus on** direct **and** persuasive **signaling schemes, which are those that send signals corresponding to action recommendations for the buyer and properly incentivize the latter to follow such recommendations. This in turn allows us to restrict the attention to protocols that ask the buyer to pay their entire budget upfront and, then, pay back the buyer only if they take the recommended action. These results allow us to formulate a suitable linear relaxation of the quadratic problem. A similar technique has been employed in generalized principal-agent problems (Gan et al., 2022), where it is possible to show that an optimal solution to the linear relaxation can be efficiently cast to an approximately-optimal solution to the quadratic problem. Indeed, Castiglioni et al. (2022b) show that, even in the special case of hidden-action principalagent problems, obtaining an optimal solution to the quadratic problem is** not **possible in general, since the principal’s optimization problem may** not **admit a maximum. Surprisingly, in our information-selling setting, we prove that an optimal solution to our linear relaxation, which can be computed in polynomial time, can be used to recover a selleroptimal protocol in polynomial time. As a byproduct, this also shows that, in our setting, the seller’s problem always admits a maximum.**

**In the second part of the paper, we switch the attention to the case of protocols** without menus**, in which the seller does** not **propose a menu of signaling schemes to the buyer, but they rather commit to a single signaling scheme. This is the case in many real-world applications, where it is unreasonable that a buyer is asked to choose an information-revelation policy among a range of options. Computing a seller-optimal protocol without menus begets considerable additional computational challenges, since, intuitively, the seller has no way of extracting information about the buyer’s private type, as instead it is the case when proposing a menu to choose from.**

**In Section 4, we draw a connection between the problem of computing a seller-optimal protocol without menus and principal-agent problems with** observable actions**. These are problems in which a principal commits to an actiondependent payment scheme in order to incentivize an agent to take some costly, observable action, in order to maximize their expected utility. We prove that observable-action principal-agent problems are a special case of our informationselling problem, and that, in such problems, computing an expected-utility-maximizing payment-scheme for the principal is** APX**-hard. In particular, these results show that our information-selling problem is** APX**-hard even when the number of states of nature is fixed and the buyer has** limited liability**, and, thus, the seller cannot charge a price for a signaling scheme upfront. We also provide some preliminary technical results on observable-action principal-agent problems, which are useful in order to prove some of our main claims in the paper, while also being of independent interest.**

**In Section 5, we show how to circumvent the** APX**-hardness for settings in which the seller employs protocols without menus and the buyer has limited liability. These special settings are of interested on their own, as a similar model has been recently addressed by Dughmi et al. (2019). We focus on special cases where one of the parameters characterizing a problem instance is fixed. In particular, we study what happens if we fix the number of buyer’s actions, showing that the problem admits a PTAS. Moreover, we prove that, when instead the number of states of nature is fixed, there exists a polynomial-time** bi-criteria **approximation algorithm that, given any** $\rho > 0$ **a**nd $\epsilon > 0$ as input, provides a multiplicative approximation ρ of the optimal seller’s expected utility, by only suffering a $1 2 ^ { - \Omega ( 1 / \rho ) } + \epsilon$ **additive loss.** Notice that such a loss is exponentially small in ${ \frac { 1 } { \rho } } ,$ **and, thus, it is negligible even for reasonably large values of ρ. As shown by Castiglioni et al. (2022a), such an approximation result is tight for hidden-action principal-agent problems. It remains an open problem to establish whether such an approximation guarantee is also tight for principal-agent problems with observable actions, which are a special case of our information-selling problem.**

Table 1: Summary of the results provided in the paper. Each cell specifies, on the first line, the computational complexity of finding a seller-optimal protocol, while, additionally, on the second line, it specifies the approximation guarantees that we can obtain in polynomial time, where OPT denotes the seller’s expected utility in an optimal protocol. The approximation guarantees that are shaded in gray can only be obtained by means of a quasi-polynomial-time algorithm.

<table><tr><td></td><td>general</td><td>fixed # actions</td><td>fixed # states</td><td>fixed # types</td></tr><tr><td>Protocols with menus</td><td>P</td><td>P</td><td>P</td><td>P</td></tr><tr><td>Protocols w/o menusBuyer w. limited liability</td><td>APX-hard $\rho _ { \mathrm { O P T } }   -   2 ^ { - \Omega \left( 1 / \rho \right) }   -   \epsilon$ </td><td>PTAS</td><td>APX-hard $\rho _ { \mathrm { O P T } }   -   2 ^ { - \Omega \left( 1 / \rho \right) }   -   \epsilon$ </td><td>P</td></tr><tr><td rowspan=2>Protocols w/o menusBuyer w/o limited liability</td><td>APX-hard</td><td rowspan=2>APX-hard $\rho \mathrm { O P T } - 2 ^ { - \Omega \left( 1 / \rho \right) } - \epsilon \left[ \rho \mathrm { O P T } - 2 ^ { - \Omega \left( 1 / \rho \right) } - \epsilon \right] \rho \mathrm { O P T } - 2 ^ { - \Omega \left( 1 / \rho \right) } - \epsilon$ </td><td rowspan=2>APX-hard</td><td rowspan=2>P</td></tr><tr><td>ρOPT−2−Ω(½p) −€</td></tr></table>

**In conclusion, in Section 6 we study the problem of computing seller-optimal protocols without menus in general settings in which the buyer does** not **have limited liability, and, thus, the seller can charge a price for a signaling scheme. We first prove a stronger negative result, by showing that, in such a setting, the problem of computing a selleroptimal protocol is** APX**-hard even if the number of buyer’s actions is fixed. Then, we show how to circumvent such a negative result by providing a quasi-polynomial-time** bi-criteria **approximation algorithm that, given any** $\rho > 0$ **and** $\epsilon > 0$ as input, provides a multiplicative approximation $\rho$ of the optimal seller’s expected utility, plus $\widetilde { \mathrm { a } 2 ^ { - \Omega ( 1 / \rho ) } } + \epsilon$ **additive loss. We prove that, when either the number of buyer’s action or that of states of nature is fixed, such an algorithm runs in polynomial time. Finally, we show that, when the number of buyer’s types is fixed, the problem admits a polynomial-time algorithm. This also implies that the seller’s optimization problem for protocols without menus always admits a maximum.**

**We summarize the results provided in this paper in Table 1. All the proofs are in the Appendix.**

## 1.2 Related Works

**The study of algorithmic ways of selling information to an imperfectly-informed buyer has received some attention in the past. Babaioff et al. (2012) initiated the study by considering a buyer with an unlimited budget. They provide an exponentially-sized** linear program **(LP) for computing an optimal mechanism for selling information, and they efficiently solve it through the ellipsoid method. The main drawback of the approach presented by Babaioff et al. (2012) is that an optimal mechanism may require a significant money transfer from the buyer to the seller and** viceversa, **in order to only achieve a small, overall net transfer. Chen et al. (2020) complement the results in (Babaioff et al., 2012) by studying the problem of selling information when both the buyer and the seller are budget-constrained. Moreover, they also consider a setting in which the buyer’s budget is private, and the seller needs to elicit it in the mechanism. Chen et al. (2020) show that the addition of budget constraints considerably simplifies the problem of computing an optimal mechanism, since it can be formulated as a polynomially-sized LP.**

**The problem of selling information has also been addressed by Bergemann et al. (2018), who study the case of binary actions and states of nature, characterizing a revenue-maximizing mechanism in such a setting. Furthermore, Bergemann et al. (2022) extend the analysis to the case in which there are more than two actions and binary states of nature. In contrast, Liu et al. (2021) study a revenue-maximizing mechanism for selling information when the stochasticity of the state of nature only affects a subset of the actions of the decision maker.**

**Our problem is also related to the** Bayesian persuasion **framework originally introduced by Kamenica and Gentzkow (2011), where an informed sender wants to influence the behavior of a self-interested receiver via the strategic provision of information. Dughmi et al. (2019) generalize the classical framework by considering the case in which there are monetary transfers between the sender and the receiver. Our information-selling setting in which the buyer has limited liability generalizes the model of Dughmi et al. (2019) by also introducing buyer’s types.**

**Finally, let us remark that our information-selling problem shares critical features with** Bayesian principal-agent problems **(see,** $e . g .$ **, (Castiglioni et al., 2022a; Alon et al., 2021, 2022; Guruganesh et al., 2021; Castiglioni et al., 2022c) for some references). Indeed, as we show in Section 4, the problem of computing a seller-optimal protocol generalizes particular principal-agent problems in which the agent’s action is observable. Such a connection between the two settings is also demonstrated in terms of results. In particular, notice that Castiglioni et al. (2022a) design bicriteria approximation algorithms whose guarantees are similar to those provided in this paper. Moreover, Gan et al. (2022) show how to find optimal protocols in generalized principal-agent problems by using a linear relaxation of the principal’s optimization problem, which is quadratic.**

## 2 Preliminaries

**We study the problem faced by an information holder (**seller**) selling information to a budget-constrained decision maker (**buyer**). The information available to the seller is collectively termed** state of nature **and encoded as an element** of a finite set $\Theta : = \{ \theta _ { i } \} _ { i = 1 } ^ { d }$ of d possible states, while the set of the m actions available to the buyer is $\mathcal { A } : = \{ a _ { i } \} _ { i = 1 } ^ { m } .$ The buyer is also characterized by a private type, which is unknown to the seller and belongs to a finite set $\mathcal { K } : = \{ k _ { i } \} _ { i = 1 } ^ { n }$ of n possible types. Each buyer’s type $k \in \mathcal { K }$ is characterized by a utility function $u _ { \theta } ^ { k } : \mathcal { A } \rightarrow [ 0 , 1 ]$ associated to each state $\theta \in \Theta$ and a budget $b _ { k }   \in   \mathbb { R } .$ + representing how much they can afford to pay. In our model, the seller’s utility is not only determined by how much the buyer pays for acquiring information, but it also depends on the buyer’s action. Specifically, for every state $\theta \in \Theta$ , the sender gets an additional utility contribution determined by a function $u _ { \theta } ^ { s } : \mathcal { A } \stackrel { - } { \rightarrow } [ 0 , 1 ]$ . We assume that both the seller and the buyer know the probability distribution $\mu \in \Delta _ { \Theta }$ according to which the state of nature is drawn, as well as the probability distribution $\lambda \in \Delta _ { \mathcal { K } }$ **d**etermining the buyer’s type.<sup>1</sup> We let $\mu _ { \theta }$ be the probability assigned to state $\theta \in \Theta$ , while $\lambda _ { k }$ is the probability of type $k \in \mathcal { K }$

**As in (Chen et al., 2020), we assume w.l.o.g. that information revelation happens only once during the seller-buyer interaction. Thus, as it is the case in** Bayesian **persuasion Kamenica and Gentzkow (2011), the seller reveals information to the buyer by committing to a** signaling scheme **φ, which is a randomized mapping from states of nature to** signals being issued to the buyer. Formally, $\phi : \Theta \to \Delta _ { \mathcal { S } }$ , where S is a finite set of signals. We denote by $\phi _ { \theta } \in \Delta _ { \mathcal { S } }$ the probability distribution employed when the state of nature is $\theta \in \Theta$ **, with** $\phi _ { \theta } ( s )$ **being the probability of sending** $s \in S$

## 2.1 Protocols with Menus

**An information-selling** protocol **for the seller is defined as follows. The seller first proposes a** menu **of signaling schemes to the buyer, with each signaling scheme being assigned with a** price**. Then, the buyer chooses a signaling** **scheme and pays its price upfront, before information is revealed.**<strong><sup>2</sup></strong> **The seller also commits to action-dependent payments, which are made by the seller in favor of the buyer after information is revealed and the latter has taken an action. This is in contrast with what happens in the protocol introduced by Chen et al. (2020), where there are no action-dependent money transfers. Intuitively, such payments are needed in order to incentivize the agent to play an action that is profitable for the seller, and, thus, they are** not **needed in the setting of Chen et al. (2020) where the seller’s utility function is only determined by how much the buyer pays for acquiring information. Formally, we define a seller’s protocol as follows:**

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>In this work, given a finite set $X .$ , we let $\Delta _ { X }$ be the set of all the probability distributions defined over the elements of X.</span></small>

**Definition 1 (Seller’s protocol).** A **protocol** for the seller is a tuple $\{ ( \phi ^ { k } , p _ { k } , \pi _ { k } ) \} _ { k \in \mathcal { K } } ,$ , where:

$\{ \phi ^ { k } \} _ { k \in \mathcal { K } }$ is a menu of signaling schemes $\phi ^ { k } : \Theta \to \Delta _ { \mathcal { S } } ,$ , one for each receiver’s type $k \in \mathcal { K } ;$

$\{ p _ { k } \} _ { k \in \mathcal { K } }$ is a **menu of prices**, with $p _ { k } \in \mathbb { R } _ { + }$ representing how much the seller charges the buyer for selecting the signaling scheme **φk**;<sup>3</sup> $\phi ^ { k }$

$\{ \pi _ { k } \} _ { k \in \mathcal { K } }$ is a **menu of payment functions**, which are defined as $\pi _ { k } : \mathcal { S } \times \mathcal { A } \to \mathbb { R } _ { + }$ with $\pi _ { k } ( s , a )$ encoding how much the seller pays the buyer whenever the latter plays action **a ∈ A** after selecting the signaling scheme $\phi ^ { k }$ and receiving signal $\dot { s } \in \mathcal { S } . ^ { 4 }$

The seller and the buyer interact as follows: (i) the seller commits to a protocol $\{ ( \phi ^ { k } , p _ { k } , \pi _ { k } ) \} _ { k \in \mathcal { K } } ; \: ( \dot { \mathbf { i i } } )$ **the buyer** selects a signaling scheme $\phi ^ { k }$ and pays $p _ { k }$ **to the seller (with** $k \in \mathcal { K }$ **possibly different from their true type); (iii) the** seller observes the realized state of nature $\theta \sim \mu ,$ draws a signal $s \stackrel { - } { \sim } \phi _ { \theta } ^ { k }$ **according to the selected signaling scheme,** and communicates s to the buyer; (iv) given the signal $\mathcal { S } _ { \flat }$ the buyer infers a posterior distribution $\xi ^ { s } \in \Delta _ { \Theta }$ **over states** of nature, where the probability $\xi _ { \theta } ^ { s }$ of state $\theta \in \Theta$ **is computed with the** Bayes **rule, as follows:**

$$
\xi _ { \theta } ^ { s } : = \frac { \mu _ { \theta }   \phi _ { \theta } ^ { k } ( s ) } { \sum _ { \theta ^ { \prime } \in \Theta } \mu _ { \theta ^ { \prime } } \phi _ { \theta ^ { \prime } } ^ { k } ( s ) } ;
$$

(v) given the posterior $\xi ^ { s } ,$ , the buyer selects an action $a \in { \mathcal { A } } ;$ **and (vi) the seller pays** $\pi _ { k } ( s , a )$ **to the buyer. As in the model by Chen et al. (2020), we assume that the seller is committed to following the protocol, while the buyer is** not, $i . e .$ **, the buyer is free of leaving the interaction at any point.**

In step (v), after observing a signal $s \in S$ and computing the posterior $\xi ^ { s }$ **, the buyer plays a** best response **by choosing an action** $a \in \mathcal { A }$ **maximizing their expected utility. Formally:**

**Definition 2 (ǫ-Best-response).** Let $\epsilon \geq 0 .$ . Given a signal $s \in { \mathcal { S } } ,$ the induced posterior $\xi ^ { s } \in \Delta _ { \Theta }$ , and a payment function $\pi : \mathcal { S } \times \mathcal { A } \to \mathbb { R } _ { + }$ , the **ǫ-best-response set** of a buyer of type $k \in \mathcal { K }$ is:

$$
\mathcal { B } _ { \xi ^ { s } , \pi } ^ { k , \epsilon } : = \left\{ a \in \mathcal { A } : \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s } u _ { \theta } ^ { k } ( a ) + \pi ( s , a ) \geq \operatorname* { m a x } _ { a ^ { \prime } \in \mathcal { A } } \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s } u _ { \theta } ^ { k } ( a ^ { \prime } ) + \pi ( s , a ^ { \prime } ) - \epsilon \right\} .
$$

We let $b _ { \xi ^ { s } , \pi } ^ { k , \epsilon } \in \mathcal { B } _ { \xi ^ { s } , \pi } ^ { k , \epsilon }$ be an **ǫ-best response** played by the buyer. The best-response set $\mathcal { B } _ { \xi ^ { s } , \pi } ^ { k }$ of a buyer of type $k \in \mathcal { K }$ is defined for $\epsilon = 0 ,$ , while $b _ { \xi ^ { s } , \pi } ^ { k } \in \mathcal { B } _ { \xi ^ { s } , \pi } ^ { k }$ is a **best response** played by the buyer.<sup>5</sup>

**In the following, we will oftentimes work in the space of the distributions over posteriors. In that case, given a posterior** $\xi \in \Delta _ { \Theta }$ , we abuse notation and write $\mathcal { B } _ { \xi , \pi } ^ { k } , \mathcal { B } _ { \xi , \pi } ^ { k , \epsilon } , \bar { b _ { \xi , \pi } ^ { k , \epsilon } }$ , and $b _ { \xi , \pi } ^ { k }$

The seller’s goal is to implement an optimal $( i . e .$ , utility-maximizing) protocol $\{ ( \phi ^ { k } , p _ { k } , \pi _ { k } ) \} _ { k \in \mathcal { K } }$ **. We focus on seller’s protocols that are** incentive compatible **(IC) and** individually rational $[ \mathrm { { ( I R ) . ^ { 6 } } }$ **Specifically, a seller’s protocol is IC if for** every pair of buyer’s types k, $\bar { k ^ { \prime } } \in \mathcal { K } ;$

$$
\sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( s ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) + \pi _ { k } ( s , b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) \right] - p _ { k } \geq \sum _ { s \in \mathcal { S } } \operatorname* { m a x } _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k ^ { \prime } } ( s ) \left[ u _ { \theta } ^ { k } ( a ) + \pi _ { k ^ { \prime } } ( s , a ) \right] - p _ { k ^ { \prime } } ,
$$

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>Notice that proposing a menu of signaling schemes is equivalent to asking the buyer to report their type and then choosing a signaling scheme based on that, as it is the case in (Chen et al., 2020).</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>3</sup>Assuming $p _ { k } \geq 0$ is w.l. $. 0 . \mathbf { g } .$ , since, intuitively, the seller is never better off paying the buyer before they played any action.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>4</sup>The assumption that $\pi _ { k } ( s , a ) \geq 0$ is w.l.o.g., since the buyer does not commit to following the protocol, and, thus, $\pi _ { k } ( s , a ) < 0$ would result in the buyer leaving the protocol without paying after taking an action.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>5</sup>When the buyer is indifferent among multiple best responses (respectively, ǫ-best responses), we always assume that they break ties in favor of the seller, choosing an action in $\mathcal { B } _ { \xi ^ { s } , \pi } ^ { k }$ (respectively, $\bar { \mathcal { B } } _ { \xi ^ { s } , \pi } ^ { k , \epsilon } )$ maximizing the seller’s expected utility.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>6</sup>By a revelation-principle-style argument (see (Shoham and Leyton-Brown, 2008) for some examples), focusing on IC and IR protocols is w.l.o.g. when looking for an optimal protocol.</span></small>

while it is IR if for every buyers’ type $k \in \mathcal { K } ;$

$$
\sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( s ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) + \pi _ { k } ( s , b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) \right] - p _ { k } \geq \operatorname* { m a x } _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( a ) .
$$

Intuitively, an IC protocol incentivizes the buyer to select the signaling scheme $\phi ^ { k }$ **corresponding ot their true type** $k \in \mathcal { K }$ **, while an IR protocol ensures that the buyer gets more utility by acquiring information rather than leaving the protocol before step (ii) and playing an action without information. Then, the seller’s expected utility is computed as follows:**

$$
\sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( s ) \left[ u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) - \pi _ { k } ( s , b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) \right] + p _ { k } \right] .
$$

**A crucial component of our results is that we can restrict the attention to protocols that are** direct **and** persuasive**. We say that protocol is direct if it uses signaling schemes whose signals correspond to action recommendations for the buyer, namely** $\mathcal { S } = \mathcal { A }$ **, while a direct protocol is said to be persuasive whenever playing the recommended action is always a best response for the buyer.**

## 2.2 Protocols without Menus

**In the second part of the paper, we study the case of seller’s** protocols without menus**, in which the seller does** not **propose a menu of signaling schemes to the buyer, but they rather commit to a single signaling scheme and a single payment function.**<strong><sup>7</sup></strong> **This allows us to simplify the definition of a protocol (see Definition 1), by denoting a seller’s protocol without menus as a tuple** $( \phi , p , \pi )$ **, where** $\phi   :   \Theta   \rightarrow   \bar { \Delta _ { \mathcal { S } } }$ **is a signaling scheme,** $p   \in   \mathbb { R } _ { + }$ **is a price for such a signaling scheme, representing how much the seller charges the buyer to reveal information to them, and** $\pi : \mathcal { S } \times \mathcal { A } \to \mathbb { R } _ { + }$ **is a payment function. The seller-buyer interaction unfolds as in the general case with menus, but, in this case, step (ii) only involves the payment of price** $p \in \mathbb { R } _ { + }$ **on buyer’s part.**

**Some of our results on protocols without menus address the special case in which the buyer has** limited liability, **which means that the buyer has no budget, and, thus, the seller cannot charge a price for a signaling scheme upfront. Formally, this amounts to asking that** $b _ { k }   =   0$ **f**or all $k   \in   { \mathcal { K } } .$ Notice that, while such a special case may seem of **scarce appeal for the problem of selling information, it is indeed interesting on its own, as it is similar to the model studied by Dughmi et al. (2019). Indeed, our model can be seen as a generalization of the one in (Dughmi et al., 2019), which adds buyer’s private types. Moreover, in the general case in which the buyer has** no **limited liability, our model additionally builds on top of that of Dughmi et al. (2019) by adding the possibility for the seller to ask the buyer a payments before information is revealed.**

**For protocols without menus, IC constraints are** not **needed anymore, while IR constraints are still required in order to ensure that the buyer is incentivized to acquire information from the principal. Given a protocol without menus** $( \phi , p , \pi )$ **, only some of the buyer’s types are actually incentivized to participate in the protocol,** $i . e .$ **, all the types whose corresponding IR constraint is satisfied. Formally, a protocol determines a subset** $\bar { \mathcal { R } _ { \phi , p , \pi } } \subseteq \mathcal { K }$ **of buyer’s types such** that, for every $k \in \mathcal { R } _ { \phi , p , \pi } ,$ it holds that: (i) a buyer of type k has enough budget to buy information, namely $b _ { k } \geq p ;$ and (ii) the IR constraint is satisfied for a buyer of type $k ^ { \mathrm { ~ 8 ~ } }$ **In particular, point (ii) can be formally stated by saying** that the following condition is satisfied for every $k \in \mathcal { R } _ { \phi , p , \pi } ;$

$$
\sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) + \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) \right] - p \geq \operatorname* { m a x } _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( a ) .
$$

**Moreover, given a protocol without menus** $( \phi , \pi , p )$ **, the seller’s expected utility is given by:**

$$
\sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \left[ \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) \right] + p \right] + \sum _ { k \not \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \mu } ^ { k } ) ,
$$

where $\textstyle b _ { \xi } ^ { k } \in \operatorname { a r g } \operatorname* { m a x } _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a )$ **is a best response for a buyer’s type** $k \in \mathcal { K }$ **that only considers the posterior** $\xi \in \Delta _ { \Theta }$ P, where, as customary, ties are broken in favor of the seller. Notice that a buyer’s type $k \notin \mathcal { R } _ { \phi , p , \pi }$ **is among those who decide to do** not **acquire information from the seller, and, thus, they play a best response to the probability distribution** $\mu$ **(instead of a posterior).**

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>7</sup>From the point of view of Chen et al. (2020), this is equivalent to assuming that there is no type reporting stage.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>8</sup>Whenever the expected utility of a buyer’s type is the same by participating in the protocol as not doing that, we assume that they take the option maximizing the seller’s expected utility.</span></small>

**Finally, when dealing with protocols without menus, it will be useful to directly work with** distributions over posteriors **induced by signaling schemes, rather than with signaling schemes (Kamenica and Gentzkow, 2011). A signaling** scheme $\phi : \Theta \rightarrow \Delta _ { \mathcal { S } }$ induces a distribution $\gamma$ over $\Delta _ { \Theta }$ , which has a support ${ \mathrm { s u p p } } ( \gamma ) : = \{ \xi ^ { s } \mid s \in { \mathcal { S } } \}$ **and satisfies the following conditions:**

$$
\sum _ { \xi \in \operatorname { \mathsf { s u p p } } ( \gamma ) } \gamma _ { \xi } \: \xi _ { \theta } = \mu _ { \theta } \quad \forall \theta \in \Theta ,\tag{1}
$$

**where** $\gamma _ { \xi } \in [ 0 , 1 ]$ **is the probability that γ assigns to the posterior** $\xi \in \mathtt { s u p p } ( \gamma )$ **. Thus, instead of working with signaling** schemes $\phi ,$ one can w.l.o.g. work with distributions $\gamma$ over $\Delta _ { \Theta }$ that are consistent with the probability distribution $\mu ,$ i.e.**, they satisfy the condition in Equation (1).**

**When working with distributions over posteriors γ rather than with signaling schemes** $\phi ,$ **with a slight abuse of notation, we denote a seller’s protocol without menus as** $( \gamma , p , \pi )$ **, by identifying a signaling scheme with its induced distribution over posteriors** $\gamma .$ **Similarly, we slightly abuse notation in payment functions, by assuming that they are defined over posteriors rather than signals. Formally, we let** $\pi : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ **, with** $\pi ( \xi , a )$ **denoting how much the buyer pays** back the seller when the induced posterior is $\xi \in \Delta _ { \Theta }$ and they play action $a \in \mathcal { A }$

## 3 Computing a Seller-optimal Protocol with Menus

**We begin by studying the problem of computing a seller-optimal protocol in which the seller has the ability of proposing a menu of signaling schemes and payment functions to the buyer. Formally, the problem of computing an optimal IC and IR protocol with menus can be formulated as follows:**

**(2a)**

$$
\begin{aligned} { \operatorname* { s u p } _ { \stackrel { \phi _ { \theta } ^ { k } ( s ) \geq 0 } { p _ { k } \geq 0 } } \sum _ { \stackrel { k \in \mathcal { K } } { k } } \lambda _ { k } } & { { } \left[ \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( s ) \left[ u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) - \pi _ { k } ( s , b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) \right] + p _ { k } \right] \quad { s . t . } } \\ { } & { { } \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( s ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) + \pi _ { k } ( s , b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) \right] - p _ { k } } \\ { } & { { } \quad \geq \sum _ { s \in \mathcal { S } } \sum _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k ^ { \prime } } ( s ) \left[ u _ { \theta } ^ { k } ( a ) + \pi _ { k ^ { \prime } } ( s , a ) \right] - p _ { k ^ { \prime } } \qquad \forall k \in \mathcal { K } , \forall k ^ { \prime } \in \mathcal { K } } \\ { } & { { } \quad \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( s ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) + \pi _ { k } ( s , b _ { \xi ^ { s } , \pi _ { k } } ^ { k } ) \right] - p _ { k } \geq \operatorname* { m a x } _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( a ) \qquad \forall k \in \mathcal { K } } \\ { } & { { } \quad \sum _ { s \in \mathcal { S } } \phi _ { \theta } ^ { k } ( s ) = 1 \quad \forall k \in \mathcal { K } , \forall \theta \in \Theta . } \\ \end{aligned}\tag{2b}
$$

**(2c)**

**(2d)**

**Notice that Problem (2) is defined in terms of sup rather than max since, as it is the case in principal-agent problems (see,** e.g.**, (Castiglioni et al., 2022b; Gan et al., 2022)), it is** not **in general immediate to establish whether the seller’s optimization problem always admits a maximum or not. Indeed, in the following we show that our problem always admits a maximum.**

**As a first step, we prove that we can focus w.l.o.g on protocols which are direct and persuasive.**

**Lemma 1.** Given any IC and IR seller’s protocol, it is always possible to recover an IC and IR seller’s protocol that is direct and persuasive, and it provides the seller with the same expected utility.

Intuitively, Lemma 1 follows from the fact that, given any signaling scheme $\phi ^ { k }$ and price function $\pi _ { k }$ **corresponding to some type** $k \in \mathcal { K } ,$ **, if two signals induce the same best response for a buyer of type** $k ,$ **then it is possible to merge the two signals in a single one, recovering a new signaling scheme and a new price function for type k that achieve the same seller’s expected utility. By doing such a procedure for every buyer’s type until there are no two signals inducing the same best response for that type, we obtain a protocol that is direct and persuasive, and it has the same seller’s expected utility as the original protocol. Notice that, since in direct protocols it holds** $\S = \mathcal { A }$ **, whenever we** write $\pi _ { k } ( a , a ^ { \prime } )$ for $a , \; { \dot { a } } ^ { \prime } \in { \mathcal { A } } ,$ , the first action a **is** the seller’s recommendation (signal), while the second action $a ^ { \prime }$ is **the one actually played by the buyer.**

**As a second crucial step, we exploit Lemma 1 in order to show that, given an IC and IR protocol that is direct and persuasive, there exists another IC and IR protocol which is still direct and persuasive, it achieves the same seller’s** expected utility, and it is such that: (i) for every $k   \in   { \mathcal { K } } .$ , the price $p _ { k }$ of $\phi ^ { k ^ { \prime } }$ is equal to entire budget $b _ { k }$ **of a buyer of type** $k ,$ **and (ii) the buyer is** not **paid back** $( i . e .$ **, they get a null payment) if they deviate from the seller’s action recommendation. Formally:**

**Lemma 2.** Given an IC and IR protocol $\{ ( \phi ^ { k } , p _ { k } , \pi _ { k } ) \} _ { k \in \mathcal { K } }$ that is direct and persuasive, it is always possible to recover an IC and IR protocol $\{ ( \phi ^ { k } , \tilde { p } _ { k } , \tilde { \pi } _ { k } ) \widehat { \} _ { k \in \mathcal { K } }$ such that: it is direct and persuasive, it provides the same seller’s expected utility as the original protocol, and, for every buyers’ type $k \in \mathcal { K } _ { i }$ , it satisfies $\tilde { p } _ { k } = b _ { k }$ and $\tilde { \pi } _ { k } ( a , a ^ { \prime } ) = 0 ,$ for all $a \neq a ^ { \prime } \in { \dot { \mathcal { A } } } .$

**As a direct consequence of Lemma 2, we can compactly denote** $\pi _ { k } ( a , a )$ **as** $\pi _ { k } ( a )$ **for every** $a \in { \mathcal { A } } ,$ **s**ince we can focus w.l.o.g. on payment functions such that $\pi _ { k } ( a , a ^ { \prime } ) \stackrel { \cdot } { = } 0$ for all $a \neq a ^ { \prime }$

**We are now ready to introduce an LP with polynomially-many variables and constraints that is a linear relaxation of Problem (2). In order to formulate the LP, we exploit Lemmas 1 and 2 to restrict the attention to direct and persuasive** protocols, prices such that $p _ { k }   =   b _ { k }$ for every $\bar { k } \in \mathcal { K } ,$ , and payments such that $\pi _ { k } ( a , a ^ { \prime } )   =   0$ **for every** $\bar { k } \in \mathcal { K }$ **and** $a \neq a ^ { \prime } \in \mathcal { A }$ . Moreover, we encode the terms $\textstyle \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ) \pi _ { k } ( a )$ **a**s single variables $l _ { k } ( a )$ **. Then, the LP reads as follows:**

$$
\operatorname* { m a x } _ { \begin{array} { c } { \phi _ { \theta } ^ { k } ( a ) \geq 0 } \\ { l _ { k } ( a ) \geq 0 } \\ { u _ { k } , \ldots , \geq 0 } \\ \end{array} } \sum _ { k \in \mathcal { K } } \lambda _ { k } \sum _ { a \in \mathcal { A } } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ) u _ { \theta } ^ { s } ( a ) - l _ { k } ( a ) \right] + b _ { k } \quad \operatorname { s . t . }\tag{3a}
$$

$$
y _ { k , k ^ { \prime } , a } \geq \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k ^ { \prime } } ( a ) u _ { \theta } ^ { k } ( a ) + l _ { k ^ { \prime } } ( a )\tag{3b}
$$

$$
\forall k \in \mathcal { K } , \forall k ^ { \prime } \in \mathcal { K } , \forall a \in \mathcal { A }\tag{3c}
$$

$$
y _ { k , k ^ { \prime } , a } \geq \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k ^ { \prime } } ( a ) u _ { \theta } ^ { k } ( a ^ { \prime } )
$$

$$
\forall k \in \mathcal { K } , \forall k ^ { \prime } \in \mathcal { K } , \forall a \neq a ^ { \prime } \in \mathcal { A }\tag{3d}
$$

$$
\sum _ { a \in \mathcal { A } } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ) u _ { \theta } ^ { k } ( a ) + l _ { k } ( a ) \right] - b _ { k } \geq \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( a ^ { \prime } ) .
$$

$$
\forall k \in \mathcal { K } , \forall a ^ { \prime } \in \mathcal { A }\tag{3e}
$$

$$
\sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ) u _ { \theta } ^ { k } ( a ) + l _ { k } ( a ) \geq \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ) u _ { \theta } ^ { k } ( a ^ { \prime } )
$$

$$
\forall k \in \mathcal { K } , \forall a \neq a ^ { \prime } \in \mathcal { A }\tag{3f}
$$

$$
\sum _ { a \in \mathcal { A } } \phi _ { \theta } ^ { k } ( a ) = 1
$$

$$
\forall k \in \mathcal { K } , \forall \theta \in \Theta .\tag{3g}
$$

**In LP (3), Constraints (3b)–(3d) ensure that the protocol is IC, Constraints (3e) enforce that it is IR, while Constraints (3f) guarantee that the protocol is persuasive.**

Given how LP (3) is obtained from Problem (2), it is not immediately clear how, given a feasible solution to $\mathrm { L P } \left( 3 \right)$ one can recover a protocol that is a solution to Problem (2) with seller’s expected utility equal to the value of the solution to LP (3). Indeed, in a solution to $\operatorname { L P } { \left( 3 \right) } ,$ a variable $l _ { k } ( a )$ could be strictly positive even when the variables $\phi _ { \theta } ^ { k } ( a )$ are equal to zero. In such a case, it is not possible to immediately recover a value for $\pi _ { k } ( a )$ starting from a solution to LP (3), since $l _ { k } ( a )$ encodes $\textstyle \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ) \pi _ { k } ( a )$ **,** from which computing $\pi _ { k } ( a )$ **would require a division by zero.**

**In the following, we show how, given an optimal solution to** $\operatorname { L P } { \left( 3 \right) } ,$ **it is indeed possible to build in polynomial time a seller-optimal protocol with menus. First, we prove a preliminary result:**

**Lemma 3.** The optimal value of LP **(3)** is at least as large as the supremum in Problem **(2)**.

**Then, we show that, given a solution to LP (3), it is possible to recover in polynomial time an IC and IR protocol with at least the same value. Formally:**

**Lemma 4.** Given a feasible solution to $L P ~ ( 3 )$ , it is possible to recover in polynomial time an IC and IR protocol whose seller’s expected utility is greater than or equal to the value of the solution to $L P \left( 3 \right)$

**Intuitively, Lemma 4 is proved by showing that, given a feasible solution to** $\mathrm { L P } \left( 3 \right)$ **, it is possible to efficiently construct a new solution in which, whenever some variable** $l _ { k } ( a ) > 0$ **, then there exists at least one state of nature** $\theta \in \Theta$ **for** which $\phi _ { \theta } ^ { k } ( a )   >   0 ,   i . e .$ **, action a is recommended with strictly positive probability. Moreover, such a procedure does** not **detriment the objective function value and retains the IC and IR conditions. Then, from the new solution, one can** recover a protocol that is a valid solution to Problem (2), by letting $\pi _ { k } ( a ) = l _ { k } ( a ) / \textstyle \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a )$ **for all** $k \in \mathcal { K }$ **and** $a \in \mathcal { A }$

**Finally, by exploiting Lemmas 3 and 4, we can design a polynomial-time algorithm that finds a seller-optimal protocol with menus. Indeed, the algorithm can simply optimally solve LP (3) (in polynomial time), and use Lemma 4 to recover an IC and IR protocol having at least the same value. Tanks to Lemma 3, such a protocol is optimal for the seller.**

**Theorem 1.** There exists a polynomial-time algorithm that computes a protocol with menus that maximizes the seller’s expected utility.

**Theorem 1 also shows as a byproduct that Problem (2) always admits a maximum.**

**Let us remark that the idea of formulating a linear relaxation of a quadratic problem by introducing a new variable has already been used in generalized principal-agent problems by Gan et al. (2022). However, in such a setting, the linear relaxation cannot be used to solve the principal’s optimization problem exactly, but only to recover a desirable approximation of an optimal solution. This is because the problem may** not **admit a maximum, as shown by Castiglioni et al. (2022b) even in the special case of hidden-action principal-agent problems. Surprisingly, in our information-selling setting, the linear relaxation can be used to find an (exact) optimal solution. Intuitively, this is possible since, in our setting, the seller observes the action undertaken by the buyer, while in hidden-action principal-agent problems the principal does** not **directly observe the agent’s action.**

## 4 Drawing a Connection with Principal-agent Problems

**In this section, we show that our information-selling problem is intimately related to a particular class of principalagent problems. Specifically, we show that the problem of computing a seller-optimal protocol without menus is a generalization of the problem of computing an optimal contract in principal-agent problems in which the principal observes the action undertaken by the agent.**

**In Section 4.1, we formally introduce principal-agent problems with observable actions. Then, in Section 4.2, we show how such problems are related to our information-selling problem, and we prove an hardness result for them which carries over to our problem Finally, in Section 4.3, we provide some preliminary technical results that will be useful in the following sections.**

## 4.1 Principal-agent Problem with Observable Actions

**We start by formally defining an instance of** (Bayesian) observable-action principal-agent problem.**9 For ease of exposition, we reuse some of the notation already introduced in Section 2, in order to denote elements that in observableaction principal-agent problems have the same role as in our information-selling setting. The** agent **has a finite set K of possible** types**, and a type** $k \in \mathcal { K }$ **is drawn with probability** $\lambda _ { k }$ **according to a known distribution** $\lambda \in \Delta _ { \mathcal { K } }$ **. Each** agent’s type $k \in \mathcal { K }$ has a set A of actions**, with each action having a type-dependent** cost $c _ { a } ^ { k } \in [ 0 , 1 ]$ **. The** principal **is characterized by a** reward $r _ { a } \in [ 0 , 1 ]$ **for every agent’s action** $a \in \mathcal { A }$ **. Moreover, the principal can commit to a** contract, **which can be encoded by a function** $\pi : \mathcal { A } \stackrel { \cdot } { \rightarrow } \bar { \mathbb { R } } _ { + }$ **defining a payment** $\pi ( a )$ **from the principal to the agent for every** possible agent’s action $a \in \mathcal { A }$ . Given a contract, an agent of type $k \in \mathcal { K }$ plays a best response $b _ { \pi } ^ { k } \in { \mathcal { A } } ,$ **, defined as** $b _ { \pi } ^ { k } \in \operatorname { a r g } \operatorname { m a x } _ { a \in \mathcal { A } } \left\{ \pi ( a ) - c _ { a } ^ { k } \right\}$ , where, as usual, we assume that ties are broken in favor of the principal. Finally, the principal’s goal is to commit to a contract maximizing their expected utility, which is defined as $\textstyle \sum _ { k \in \mathcal { K } } \lambda _ { k } [ r _ { b _ { \pi } ^ { k } }   -   \pi ( b _ { \pi } ^ { k } ) ]$

## 4.2 From Selling Information to Observable-action Principal-agent Problems

**Next, we show that our information-selling problem in the case in which protocols are without menus and the buyer has** limited liability $( i . e . , b _ { k } = 0   \mathrm { f o r   a l l }   k \in \mathcal { K } )$ is strongly related to the problem of finding an optimal (i.e., expected-utility**maximizing) contract in observable-action principal-agent problems. Specifically, we show that, given a posterior** $\xi \in \Delta _ { \Theta }$ **, designing a payment function π** $: \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ **that maximizes the seller’s expected utility conditioned on the fact that the induced posterior is ξ is equivalent to finding an optimal contract in a suitably-defined principal-agent problem with observable actions. Formally, for ease of presentation, we introduce the following notion of payment function that is optimal for the seller in a given posterior:**

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>9</sup>Notice that observable-action principal-agent problems are a special case of Bayesian hidden-action principal-agent problems. Indeed, this can be easily seen by taking an instance of the hidden-action problem in which outcomes correspond one-to-one with agent’s actions, and each action deterministically determines its corresponding outcome.</span></small>

**Definition 3 (Optimal payment function in a posterior).** Given a posterior $\xi \in \Delta _ { \Theta }$ , we say that a payment function $\pi : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ is **optimal** in $\xi   i f$ the following holds:

$$
\pi \in \operatorname * { a r g m a x } _ { \pi ^ { \prime } } \sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \thinspace u _ { \theta } ^ { s } ( b _ { \xi , \pi ^ { \prime } } ^ { k } ) - \pi ( \xi , b _ { \xi , \pi ^ { \prime } } ^ { k } ) \right] .\tag{4}
$$

**Notice that, in Problem (4), the price p of the signaling scheme φ does** not **appear in the seller’s expected utility, since we are restricted to settings in which the buyer has limited liability, and, thus, it is always the case that** $p = 0$ **. For the same reason, we can safely assume that all the buyer’s types satisfy IR constraints. Then, we can state the following crucial result:**

**Lemma 5.** Given a posterior $\xi   \in   \Delta _ { \Theta } ,$ , solving Problem **(4)** is equivalent to computing a contract maximizing the principal’s expected utility in an instance of observable-action principal-agent problem such that, for every agent’s type $\bar { k } \in \mathcal { K }$ and action $a \in { \mathcal { A } } ,$ the following holds:

$$
c _ { a } ^ { k } = \sum _ { \theta \in \Theta } \xi _ { \theta } \left[ u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) - u _ { \theta } ^ { k } ( a ) \right] \quad \mathit { a n d } \quad r _ { a } = \sum _ { \theta \in \Theta } \xi _ { \theta }   u _ { \theta } ^ { s } ( a ) .
$$

Moreover, finding an optimal contract in any instance of observable-action principal-agent problem can be reduced in polynomial time to computing a seller-optimal protocol without menus in a problem instance in which the buyer has limited liability and there is only one state of nature.

**The first statement in Lemma 5 implies that, given an instance of our information-selling problem in which the buyer has limited liability and there is only one state of nature, it is possible to compute a seller-optimal protocol without menus by finding an optimal contract in an instance of observable-action principal-agent problem defined as in the lemma (notice that such an instance can be easily built in polynomial time). Thus, by Lemma 5, we can easily prove the following:**

**Theorem 2.** Restricted to instances in which the buyer has limited liability and there is only one state of nature, computing a seller-optimal protocol without menus is equivalent to the problem of finding an optimal contract in general instances of the observable-action principal-agent problem.

**While the computational complexity of finding optimal contracts in hidden-action principal-agent problems is well understood (see,** e.g.**, (Castiglioni et al., 2022a)), to the best of our knowledge, there are no results on problems with** observable actions. In following theorem, we prove a strong hardness result for them: there exists a constant $\alpha < 1$ **such that designing a contract which provides the principal with at least an α fraction of the expected utility in an optimal contract is computationally intractable. Formally:**

**Theorem 3.** In observable-action principal-agent problems, the problem of computing a contract maximizing the principal’s expected utility is APX-hard.

**Then, Theorem 2 immediately gives the following result:**

**Corollary 1.** The problem of computing a seller-optimal protocol without menus is APX-hard, even when the buyer has limited liability and the number of states of nature d is fixed.

**As we show in the following sections (see Theorems 8 and 11), whenever the number of states of nature is fixed, the problem of computing a seller-optimal protocol without menus admits a polynomial-time algorithm providing a particular** bi-criteria **approximation of the seller’s expected utility in an optimal protocol. Such an approximation is similar to the the bi-criteria guarantees provided by Castiglioni et al. (2022a) for** Bayesian **hidden-action principalagent problems. By Theorem 2, our polynomial-time bi-criteria approximation algorithm for the setting in which the buyer has limited liability (Theorem 8) can be easily adapted to work with observable-action principal-agent problems. Theorem 7 in (Castiglioni et al., 2022a) shows that, for hidden-action problems, such bi-criteria approximations are tight. We leave as an open problem to establish whether these are also tight in our observable-action principal-agent problems or one can obtain better guarantees in polynomial time for our specific case.**

## 4.3 Additional Preliminary Technical Results

**We conclude the section by recalling two already-known results on hidden-action principal-agent problems. Clearly, these also hold for the specific case of observable-action principal-agent problems. By Theorem 2, such results can be easily cast to our information-selling problem. Indeed, we also show that one of them can be strengthen in our setting.**

**The first result that we are going to introduce makes use of linear contracts, which are payment schemes that pay the agent a given fraction of the principal’s reward. Formally, in observable-action principal-agent problems, a contract** $\pi : \mathcal { A } \to \mathbb { R } _ { + }$ **is said to be** linear **if there exists a** $\beta \in [ 0 , 1 ]$ **such that π** $\tau ( a ) = \beta   r _ { a }$ **for all** $a \in \mathcal { A }$ **. Despite their simplicity, linear contracts provide good approximations with respect to general ones. In particular, the following holds:**

**Theorem 4 (Essentially Theorem 3 by Castiglioni et al. (2022a)).** In an observable-action principal-agent problem, for any $\rho \in ( 0 , 1 / 2 ]$ **,** there exists a linear contract $\pi : \mathcal { A } \to \mathbb { R } _ { + }$ such that:

$$
\sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ r _ { b _ { \pi } ^ { k } } - \pi ( b _ { \pi } ^ { k } ) \right] \geq \rho \operatorname* { m a x } _ { \pi ^ { \prime } } \sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ r _ { b _ { \pi ^ { \prime } } ^ { k } } - \pi ^ { \prime } ( b _ { \pi ^ { \prime } } ^ { k } ) \right] - 2 ^ { \Omega ( 1 / \rho ) } .
$$

Moreover, such a linear contract is defined by a parameter $\beta = 1 - 2 ^ { - i }$ , for some $i \in \{ 1 , \ldots , \lfloor \imath / 2 \rho \rfloor \}$

**We will make use of a stronger version of Theorem 4, which applies to our setting and directly follows from the analysis of Castiglioni et al. (2022a) and Lemma 5. Formally:**

**Corollary 2.** Given a posterior $\xi \in \Delta _ { \Theta } ,$ **,** for any $\rho   \in   ( 0 , 1 / 2 ]$ , there exists a payment function π $: \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ such that $\pi ( \xi , a ) = \beta \textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } \: \mathring { u } _ { \theta } ^ { s } ( a ) \: \mathring { f o r }$ every $a \in { \mathcal { A } } ,$ , where $\beta \in [ 0 , 1 ]$ is an (action-independent) parameter, and, Padditionally, the following holds:

$$
\sum _ { k \in \mathcal { K } } \lambda _ { k } \sum _ { \theta \in \Theta } \xi _ { \theta } \left[ u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k } ) - \pi ( s , b _ { \xi , \pi } ^ { k } ) \right] \geq \rho \sum _ { k \in \mathcal { K } } \lambda _ { k } \operatorname* { m a x } _ { a \in A } \sum _ { \theta \in \Theta } \xi _ { \theta } \left[ u _ { \theta } ^ { s } ( a ) + u _ { \theta } ^ { k } ( a ) - u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) \right] - 2 ^ { \Omega ( 1 / \rho ) } .
$$

Moreover, such a parameter $\beta$ **i**s equal to $1 - 2 ^ { - i } \mathit { f o r }$ some $i \in \{ 1 , \ldots , \lfloor \llcorner / \llcorner \rho \rfloor \}$

**Finally, we recall a useful result that establishes a connection between agent’s best responses and** approximate **best responses in principal-agent problems. Intuitively, such a result states that, given a contract under which the agent is allowed to play an ǫ-best response (for some** $\epsilon \geq 0 )$ **, it is always possible to recover a new contract in which the agent must play an (exact) best response, by only incurring in a small loss in the principal’s expected utility. Formally, given** $\epsilon \geq 0$ and a contract π $\cdot : \mathcal { A } \to \mathbb { R } _ { + }$ , for every $k \in { \mathcal { K } } .$ , we let $\mathcal { B } _ { \pi } ^ { k , \epsilon } \subseteq \mathcal { A }$ **be the set of ǫ**-best-response **actions for an agent** of type k. Such a set is made by all the actions $a \in \mathcal { A }$ such that $\begin{array} { r } { \pi ( a ) - c _ { a } ^ { k } \geq \operatorname* { m a x } _ { a ^ { \prime } \in \mathcal { A } } \left\{ \pi ( a ^ { \prime } ) - c _ { a ^ { \prime } } ^ { k } \right\} - \epsilon } \end{array}$ **. We denote** by $b _ { \pi } ^ { k , \epsilon } \in \mathcal { B } _ { \pi } ^ { k , \epsilon }$ an ǫ-best-response action that is actually played by an agent of type $k ,$  	 **assuming that ties are broken in favor of the principal, as usual. Then:**

**Theorem 5 (Essentially Proposition A.4 by Dutting et al. (2021)).** Given $\epsilon   \geq   0 ,$ , an instance of observable-action principal-agent problem and, and a contract $\pi : \mathcal { A } \to \mathbb { R } _ { + }$ , there exists a contract $\pi ^ { \prime } : \mathcal { A } \rightarrow \mathbb { R } _ { + } ^ { \cdot }$ such that $\pi ^ { \prime } ( a ) =$ $\widetilde { ( 1 - \sqrt { \epsilon } ) }   \pi \widetilde { ( a ) } + \sqrt { \epsilon }   r _ { a }$ for every $a \in { \mathcal { A } } ,$ and the following holds:

$$
\sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ r _ { b _ { \pi ^ { \prime } } ^ { k } } - \pi ^ { \prime } ( b _ { \pi ^ { \prime } } ^ { k } ) \right] \geq \sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ r _ { b _ { \pi } ^ { k , \epsilon } } - \pi ( b _ { \pi } ^ { k , \epsilon } ) \right] - 2 \sqrt { \epsilon } .
$$

**Theorem 5 can be easily cast to our setting by means of Lemma 5. Formally:**

**Corollary 3.** Given $\epsilon \geq 0 ,$ a posterior $\xi \in \Delta _ { \Theta } ,$ , and a payment a function **π** $: \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ , there exists a payment function $\dot { \pi ^ { \prime } } : \Delta _ { \Theta } \times \mathcal { A } \rightarrow \mathbb { R } _ { + } ^ { \top }$ such that $\begin{array} { r } { \pi ^ { \prime } ( \xi , a ) = \widehat { ( 1 - \sqrt { \epsilon } ) }   \pi ( \dot { \xi } , a ) + \sqrt { \epsilon }   \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { s } ( a )   , } \end{array}$ for every $a \in { \mathcal { A } } ,$ , and the following holds:

$$
\sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \xi , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( \xi , b _ { \xi , \pi ^ { \prime } } ^ { k } ) \right] \geq \sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k , \epsilon } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k , \epsilon } ) \right] - 2 \sqrt { \epsilon } .
$$

**Corollary 3 will be crucial to provide our results in the following sections.**

## 5 Computing a Seller-optimal Protocol without Menus: The Case of a Buyer with Limited Liability

**In this section, we study the problem of computing a seller-optimal protocol without menus when the buyer has limited liability,** i.e.**, each buyer’s types** $k \in \mathcal { K }$ **has budget** $b _ { k } = 0 .$ **As remarked in Section 2.2, such a setting is of interest on its own, since it is a generalization of the one addressed by Dughmi et al. (2019). Moreover, the technical results derived in this section will be useful to deal with the general problem in which the buyer has** no **limited liability. We show how to circumvent the** APX**-hardness result that we established in Corollary 1, first, in Section 5.1, by fixing the number of buyer’s actions, and then, in Section 5.2, by fixing the number of states of nature.**

**In this section, since the buyer has limited liability, we can assume w.l.o.g. that** $p   =   0 ,$ **, so that we can compactly** denote a protocol with a pair $( \gamma , \pi )$ , rather than with $( \gamma , p , \pi )$

## 5.1 Fixing the Number of Buyer’s Actions

**First, we show that, whenever the buyer has limited liability and the number of buyer’s actions m is fixed, the problem of computing a seller-optimal protocol without menus admits a PTAS,** i.e.**, we can design a protocol whose seller’s expected utility is arbitrarily close to that of an optimal protocol in time polynomial in the instance size.**

**In order to design our PTAS, we start by observing that, since** $p = 0$ **, the IR constraints are satisfied by all the protocols** $( \gamma , \pi )$ **. This allows us to formulate the problem of computing a seller-optimal protocol without menus as the following optimization problem:**<strong><sup>10</sup></strong>

$$
\begin{aligned} { \operatorname* { m a x } _ { \substack { \gamma _ { \xi } \geq 0 \\ \pi ( \xi , a ) \geq 0 } } } & { { } \sum _ { k \in \mathcal { K } } \lambda _ { k } \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k } ) \right] \quad \operatorname { s . t . } } \\ { } & { { } \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \: \xi _ { \theta } = \mu _ { \theta } } \\ \end{aligned}\tag{5a}
$$

$$
\forall \theta \in \Theta .\tag{5b}
$$

**Notice that Problem (5) is defined over general distributions over posteriors γ, whose support supp(γ) may be** not **finite. Thus, as we show in the following, the crucial result that we need to design a PTAS is the possibility of restricting the attention to finite sets of posteriors.**

**We need to introduce a particular class of posteriors, which are called q**-uniform posteriors.

**Definition 4 (q-Uniform posterior).** A posterior $\xi \in \Delta _ { \Theta }$ is **q-uniform** if it can be obtained by averaging the elements of a multi-set defined by $q \in \mathbb { N } _ { \geq 0 }$ canonical basis vectors $\dot { \boldsymbol { o } f } \mathbb { R } ^ { d }$

**In the following, we denote by** $\Xi _ { q } \subseteq \Delta _ { \Theta }$ **(for a given** $q \in \mathbb { N } _ { > 0 } )$ **the finite set of all the q-uniform posteriors. As it is** easy to check, such a set satisfies $\overline { { | \Xi _ { q } | } } \leq \operatorname* { m i n } \{ d ^ { q } , q ^ { d } \}$

In order to derive our PTAS, as a first preliminary result we show that, given any posterior $\xi ^ { * } \in \Delta _ { \Theta }$ **, payment function** $\pi : \Delta _ { \Theta } \times \mathcal { A } \rightarrow \mathbb { R } _ { + }$ **, and** $\epsilon > 0$ **, there always exists a signaling scheme γ supported on** $\Xi _ { q }$ **which induces posterior** $\xi ^ { * }$ on average and guarantees a seller’s expected utility close to that provided by the posterior $\xi ^ { * }$ **(assuming the buyer plays an ǫ-best response). Formally:**

**Lemma 6.** Given any $\epsilon , \alpha > 0 ,$ a posterior $\xi ^ { * } \in \Delta _ { \Theta }$ , and a payment function $\pi : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ , there always exists a signaling scheme $\gamma \in \Delta _ { \Xi _ { q } }$ with $q = 2$ log $\dot { ( 2 m / \alpha ) } / \epsilon ^ { 2 }$ such that:

$$
\sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k , \epsilon } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k , \epsilon } ) \right] \geq \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } \: u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi } ^ { k } ) - \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ { k } ) - \alpha ,
$$

for every buyer’s type $k \in \mathcal { K } _ { i }$ , where we let $\pi : \Delta _ { \Theta } \times \mathcal { A } \rightarrow \mathbb { R } _ { + }$ be a payment function that is optimal in every posterior $\xi \in \Xi _ { q }$ when the buyer plays an ǫ-best response, i.e., π solves Problem **(4)** for every $\xi \in \Xi _ { q }$ with $b _ { \xi , \pi } ^ { k }$ replaced by $b _ { \xi , \pi } ^ { k , \epsilon }$ Furthermore, the signaling scheme γ satisfies:

$$
\sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi }   \xi _ { \theta } = \xi _ { \theta } ^ { * } \qquad \forall \theta \in \Theta .
$$

**Lemma 6 guarantees that, by decomposing each posterior** $\xi \in \Delta _ { \Theta }$ **as a convex combination of the elements of** $\Xi _ { q } ,$ **the seller’s expected utility decreases by at most α. This implies that, assuming the buyer plays an ǫ-best response, it is possible to work with signaling schemes (and thus payment functions) supported on** $\overline { { \Xi } } _ { q } ,$ **by only slightly degrading the seller’s expected utility.**

**Another component that we need for our PTAS is an algorithm that, given a q-uniform posterior, computes an optimal payment function in that posterior (**i.e.**, a payment function solving Problem (4) for such a posterior). By Theorem 2, it is easy to see that such an algorithm has to solve a problem that is equivalent to computing an optimal contract in observable-action principal-agent problems. Thus, by Theorem 3, such a problem is** APX**-hard in general. Next, we show that, whenever the number of buyer’s actions m is fixed, the** APX**-hardness result can be circumvented, and, thus, we can provide an algorithm that solves the desired task and runs in polynomial time. Formally:**

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">10<sub>Notice</sub> that, as it is the case for Problem (2) in Section 3, it is not immediately clear a priori whether the problem of computing a seller-optimal protocol without menus admits a maximum or not. Thus, in principle we should start by defining the problem with a sup rather than a max. However, in Section 6.2, we provide a (possibly exponential-time) algorithm which finds a seller-optimal protocol without menus in general settings, and this implies that a maximum always exists.</span></small>

**Lemma 7.** Restricted to instances where the buyer has limited liability and the number of buyer’s actions m is fixed, there exists a polynomial-time algorithm that, given a posterior $\xi \in \Delta _ { \Theta }$ as input, computes the payments $\pi ( \xi , a )   f _ {  } { o r }$ $a \in \mathcal { A }$ of a payment function $\pi : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ optimal in $\xi .$

**Notice that, in order to get a payment function** $\pi : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ **that is optimal in every posterior** $\xi   \in   \Xi _ { q } ,$ **it is sufficient to apply Lemma 7 for each** $\xi   \in   \Xi _ { q } ,$ **, then putting together all the computed payments** $\pi ( \xi , a )$ **in order to obtain the overall payment function π.**

**The final piece that we need to complete the design of our PTAS is a way of coming back to work with buyer’s best responses, rather than using ǫ-best responses. Indeed, this is possible thanks to Corollary 3, which allows us to modify the payment function in all the induced posteriors, so as to achieve the desired result by only losing a small amount** $2 \sqrt { \epsilon }$ **of the seller’s expected utility.**

**Now, we are ready to design our PTAS that works whenever the buyer has limited liability and the number of buyer’s actions m is fixed. By Lemma 6, we can focus on signaling schemes supported over q-uniform posteriors, for a suitably-defined** $q \in \mathbb { N } _ { > 0 }$ **. Moreover, thanks to Lemma 7, we can compute a payment function that is optimal in all** the q-uniform posteriors, by running the polynomial-time algorithm in Lemma 7 for each q-uniform posterior in $\Xi _ { q } .$ **By Corollary 3, such an optimal payment function achieves a seller’s expected utility that is close to that obtained by a payment function which is optimal in every q-uniform posterior when considering ǫ-best responses, thus allowing** for the application of the result in Lemma 6. In conclusion, our PTAS works by solving a modified version of $\mathbf { L P } \left( 5 \right) \mathbf { \bar { } }$ where we set $\mathtt { s u p p } ( \gamma ) : = \Xi _ { q }$ in Equation (5a), and we take as payment function the one returned by applying Lemma 7 in each posterior $\xi \in \Xi _ { q } .$ It is easy to see that the overall procedure requires time polynomial in the instance size when the number of actions m is fixed, since $| \Xi _ { q } | \leq d ^ { q }$ and $q = 2 \log ( 2 m / \alpha ) / \epsilon ^ { 2 }$ as prescribed by Lemma 6. However, the overall running time depends exponentially in $\alpha > 0 .$ **,** which the seller’s expected utility approximation provided by **the algorithm. This allows us to prove the following result:**

**Theorem 6.** Restricted to instances where the buyer has limited liability and the number of buyer’s actions m is fixed, the problem of computing a seller-optimal protocol without menus admits a PTAS.

**Finally, we show that a similar approach can be employed to derive a quasi-polynomial time algorithm providing a** bi-criteria **approximation of the seller’s expected utility in an optimal protocol, even when the number of buyer’s actions m is arbitrary. Indeed, in our PTAS, the computation of an optimal payment function in a given q-uniform posterior can be done in polynomial time only when the number of actions is fixed. While in general the problem is** APX**-hard, an approximately-optimal price function can be computed in polynomial time by applying Corollary 2.** Moreover, since $q \stackrel { \sim } { = } 2 \log ( 2 m / \alpha ) / \epsilon ^ { 2 }$ and $| \Xi _ { q } | \leq d ^ { q }$ **, the enumeration over the q-uniform posteriors can be performed in time quasi polynomial in th number of actions m. This gives the following result:**

**Theorem 7.** Restricted to instances in which the buyer has limited liability, there exists an algorithm that, given any $\alpha , \epsilon   >   0$ and $\rho   \in   ( 0 , 1 / 2 ]$ as input, returns a protocol without menus achieving a seller’s expected utility greater than or equal to $\rho   \mathrm { O P T } - 2 ^ { - \Omega ( 1 / \rho ) } - ( \alpha + 2 \sqrt { \epsilon } )$ **,** where OPT is the seller’s expected utility in an optimal protocol. Moreover, the algorithm runs in time polynomial in $\mathcal { I } ^ { \log m } .$ —where I is the size of the problem instance and m is the number of buyer’s actions—, and the seller’s expected utility in the returned protocol is greater than or equal to OPTLIN $- \stackrel { \cdot } { ( \alpha + 2 \sqrt { \epsilon } ) }$ , where **OPTLIN** is the best expected utility achieved by a protocol parametrized by $\beta$ as in Corollary 2.

**The second part of the statement will be useful in deriving our results for the problem of computing seller-optimal protocols without menus in the general case in which the buyer has** no **limited liability. Intuitively, it states that, even if our approximation algorithm only provides a** bi-criteria **approximation of a seller-optimal protocol, the returned protocol achieves a seller’s expected utility which is arbitrarily close to that achievable by using payment functions that define the payments as a given fraction of the seller’s expected utility.**

## 5.2 Fixing the Number of States of Nature

**Next, we study the case in which the buyer has limited liability and the number of states of nature d is fixed. We prove that, in such a setting, it is possible to compute a** bi-criteria **approximation of an optimal protocol without menus similar to that in Theorem 7, but in polynomial time. Notice that such a result circumvents the** APX**-hardness one provided in Corollary 1, as the latter is based on a reduction working with instances with only one state of nature.**

**Similarly to Section 5.1, we first show that it is possible to employ signaling schemes supported on the set** $\Xi _ { q }$ **of q-uniform posteriors (for a suitably-defined** $q \in \mathbb { N } _ { > 0 } )$ **, by only suffering an arbitrarily small, additive loss in terms of seller’s expected utility. While the following result is similar to the one obtained in Lemma 6, it is based on different techniques and, in particular, on the fact that the seller’s expected utility is Lipschitz continuous in the buyers’ posterior. Formally:**

**Lemma 8.** Given any $\alpha > 0 ,$ , a posterior $\xi ^ { * } \in \Delta _ { \Theta }$ , and a payment function $\pi : \Delta _ { \Theta } \times \mathcal { A } \rightarrow \mathbb { R } _ { + }$ that is optimal in every posterior $\xi \in \Xi _ { q }$ with $q = \lceil 9 d / \alpha ^ { 2 } \rceil$ , there exists a signaling scheme $\gamma \in \Delta _ { \Xi _ { q } } .$

$$
\sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k } ) \right] \geq \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi } ^ { k } ) - \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ { k } ) - \alpha ,
$$

for every receiver’s type $k \in { \mathcal { K } } ,$ . Furthermore, the signaling scheme γ satisfies:

$$
\sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi }   \xi _ { \theta } = \xi _ { \theta } ^ { * } \quad \forall \theta \in \Theta .
$$

**Similarly to the case of a fixed number of actions, we employ Lemma 8 to restrict the attention to signaling schemes (and thus payment functions) supported on** $\Xi _ { q } .$ **Moreover, in this case, we can apply Corollary 2 in each q-uniform posterior in order to compute in polynomial time a payment function that provides a** bi-criteria **approximation of the optimal seller’s expected utility in such a posterior. Finally, we design an algorithm that solves a modified version of LP (5), where we set** ${ \tt s u p p } ( \gamma ) : = \Xi _ { q }$ **in Equation (5a), and we take as payment function the one obtained by putting together those computed by means of Corollary 2 for each** $\xi \in \Xi _ { q } .$ **Finally, the overall procedure requires polynomial** time, since $| \Xi _ { q } |   \leq   q ^ { d }$ **and the number of states of nature d is fixed, and achieves a** bi-criteria **approximation of the seller’s expected utility in an optimal protocol. Formally:**

**Theorem 8.** Restricted to instances in which the buyer has limited liability and the number of states of nature d is fixed, there exists an algorithm that, given $\alpha > 0$ and $\rho \in ( 0 , 1 / 2 ]$ as input, returns in polynomial time a protocol without menus achieving a seller’s expected utility greater than or equal to $\rho   \mathrm { O P T } - 2 ^ { - \Omega ( 1 / \rho ) } - \alpha _ { i }$ **,** where OPT is the seller’s expected utility in an optimal protocol. Moreover, the seller’s expected utility in the returned protocol is greater than or equal to ρ OPTLIN $\stackrel { \cdot } { - } 2 ^ { - \Omega ( \hat { 1 } / \rho ) } - \alpha$ where **OPTLIN** is the best expected utility achieved by a protocol parametrized by β as in Corollary 2.

**Similarly to Theorem 7, the second part of the statement will be useful for deriving our results in the general case in which the buyer has** no **limited liability.**

## 6 Computing a Seller-optimal Protocol without Menus: The General Case

**We conclude our analysis by considering the problem of computing a seller-optimal protocol without menus in general instances in which the buyer has** no **limited liability. Thus, in such a setting, the seller also decides a price** $p \in \mathbb { R } _ { + }$ **for the signaling scheme proposed to the buyer.**

**First, we provide a negative result for general instances that is stronger than the one established in Corollary 1. In particular, the latter result states that the seller’s optimization problem is** APX**-hard even in the special case in which the buyer has limited liability and there is only one state of nature, relying on a reduction employing instances with an arbitrary number of actions m. Indeed, for the specific case in which the buyer has limited liability and the number of actions m is fixed, Theorem 6 provides a PTAS. Next, we show that, in general instances where the buyer may** not **have limited liability, the problem is** APX**-hard even when the number of buyer’s actions m is fixed. To prove such an hardness result, we employ a result by Guruswami and Raghavendra (2009) (see Theorem 9 below), which is about the following** promise problem **related to the satisfiability of a fraction of linear equations with rational coefficients and variables restricted to the hypercube.**<strong><sup>11</sup></strong>

**Definition** $\mathbf{5} \left(  LINEQ-MA  \left( 1 - \zeta, \delta \right) \right)$ **by Guruswami and Raghavendra (2009)).** For any two constants $\zeta , \delta \in \mathbb { R }$ satisfying $0 \leq \delta \leq 1 - \zeta \leq 1 ,$ , L $\dot{ INEQ-MA }(1 - \zeta, \delta)$ is the following promise problem: Given a set of linear equations $A x = c$ over variables $x \in \mathbb { Q } ^ { n _ { \mathrm { v a l } } }$ , with coefficients $A \in \mathbb { Q } ^ { \dot { n } _ { \mathrm { e q } } \times n _ { \mathrm { v a r } } }$ and $c \in \mathbb { Q } ^ { n _ { \mathrm { e q } } }$ , distinguish between the following two cases:

• there exists a vector $\hat { x } \in \{ 0 , 1 \}$ n<sup>var</sup> that satisfies at least a fractio**n** $1 - \zeta$ of the equations;

• every possible vector $x \in \mathbb { Q } ^ { n _ { \mathrm { v a r } } }$ satisfies less than a fraction δ of the equations.

**Theorem 9 (Guruswami and Raghavendra (2009)).** For all the constants $\zeta , \delta \in \mathbb { R }$ which satisfy $0 \leq \delta \leq 1 - \zeta \leq 1$ the problem **LINEQ-MA(1 − ζ, δ)** is NP-hard.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">$^ { 1 1 } \mathrm { I n }$ the definition in (Guruswami and Raghavendra, 2009), the vector xˆ can be non-binary. However, Guruswami and Raghavendra (2009) use a binary vector xˆ in their proof and, thus, their hardness result also holds for our definition.</span></small>

**Then, Theorem 5 allows us to prove the following hardness result:**

**Theorem 10.** The problem of computing a seller-optimal protocol without menus is APX-hard, even when the number of buyer’s actions m is fixed.

**In the following, we show how to circumvent the hardness result in Theorem 10, by providing, in Section** $6 . 1$ **, a quasi-polynomial-time** bi-criteria **approximation algorithm and, in Section 6.2, a polynomial-time (exact) algorithm working when the number of buyer’s types is fixed.**

## 6.1 A General Quasi-polynomial-time Bi-criteria Approximation Algorithm

**In order to circumvent the negative result presented in Theorem 10, we design a quasi-polynomial-time algorithm that computes a protocol without menus providing a** bi-criteria **approximation of the seller’s expected utility in an optimal protocol. Formally, our algorithm guarantees a multiplicative approximation** $\rho$ **of the optimal utility, by only suffering** an additional $2 ^ { - \tilde { \Omega ( 1 / \rho ) } } + \tilde { \alpha }$ **additive loss. Moreover, we show that our algorithm runs in polynomial time whenever either the number of buyer’s actions m or that of states of nature d is fixed.**

**In order to prove the approximation guarantees of our algorithm, we rely on Theorems 7 and 8, and we decompose the seller’s expected utility in an optimal protocol without menus into the sum of three different terms. Our algorithm works by computing three protocols without menus, each one approximating one of the three terms. Choosing the best protocol among the three provides the desired approximation guarantees. The following is an intuition of how each term composing the optimal seller’s expected utility is approximated by our algorithm:**

**• The** first term **is related to the seller’s expected utility collected from buyer’s types for which the IR constraints are** not **satisfied. Such a utility term can be trivially achieved by a protocol that charges no price, discloses no information, and never pays back the buyer.**

**• The** second term **is related to the best seller’s expected utility which can be extracted from a buyer’s action. This is related to the optimal seller’s expected utility in a setting with limited liability, since, in that case, the seller’s expected utility is determined by the buyer’s action only. Thus, the second utility term can be approximated by using either the algorithm provided in Theorem 7 or that given in Theorem 8.12**

**• The** third term **is related to the seller’s expected utility obtained by the transfers between the seller and the buyer, which include the charged price and the final payment. Such a utility term can be approximated by using a protocol that reveals all the information to the buyer while charging a carefully-chosen price for that.**

**Formally, we prove the following main result:**

Theorem 11. There exists an algorithm that, given any $\alpha > 0$ and $\rho \in ( 0 , 1 / 6 ]$ as input, computes a protocol without menus whose seller’s expected utility is greater than or equal to $\rho   \mathrm { O P T } - 2 ^ { - \Omega ( 1 / \rho ) } - \alpha ,$ **,** where **OPT** is the seller’s expected utility in an optimal protocol. Moreover, the algorithm runs in time polynomial in $\mathcal { I } ^ { \log m } -$ where I is the size of the problem instance—when it is implemented with the algorithm in Theorem $7$ as a subroutine, while it runs in time polynomial in $\mathcal { I } ^ { d }$ when it is implemented with the algorithm in Theorem 8 as a subroutine.

## 6.2 Fixing the Number of Buyer’s Types

**Next, we study the problem of computing a seller-optimal protocol without menus when the number of buyer’s types is fixed, showing that it is possible to design a polynomial-time algorithm. As a byproduct, the existence of such an algorithm shows that, for protocols without menus, the seller’s optimization problem always admits a maximum.**

**As a preliminary result, we show that it is always possible to focus on protocols without menus** $( \phi , p , \pi )$ **that employ** signals belonging to the set $\mathcal { A } ^ { n }$ , and define signaling schemes $\phi : \Theta \to \Delta _ { \mathcal { A } ^ { n } }$ and payment functions $\pi : { \dot { \mathcal { A } } } ^ { n } \times { \mathcal { A } } \to \mathbb { R } _ { + }$ **such that, for every signal** $\boldsymbol { a } \in \mathcal { A } ^ { n }$ and $k \in \mathcal { K }$ , it holds $a _ { k } \in \mathcal { B } _ { \xi ^ { a } , \pi } ^ { k } ,$ **where** $a _ { k } \in \mathcal { A }$ **denotes the action corresponding to type k in** $\boldsymbol { a } ,$ **Intuitively, in such protocols, a signal specifies an action recommendation for each buyer’s type, so that the buyer is always incentivized to follow such recommendations. With a slight abuse of notation, we say that protocols without menus** $( \phi , p , \pi )$ **as described above are** generalized-direct **and** generalized-persuasive**. Formally, we prove the following result:**

**Lemma 9.** Given a seller’s protocol without menus, there always exists another protocol without menus which is generalized-direct and generalized-persuasive, and achieves the same seller’s expected utility as the original protocol.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">12<sub>Notice</sub> that we cannot employ Theorem 6 in place of Theorem 7, since the latter guarantees to achieve a seller’s expected utility that is arbitrarily close to that of the best protocol employing payment functions parametrized by $\beta ,$ and this is needed in order to derive the guarantees of our algorithm. Such a guarantee is not provided by Theorem $^ { 6 , }$ which only predicates on the quality of the returned protocol with respect to an optimal protocol without menus.</span></small>

**In order to prove the lemma, we observe that, given a protocol, if two signals induce the same best response for every buyer’s type, it is always possible to merge the two signals, retaining the same expected utility for both the seller and** the buyer. Then, by iterating such a process, we recover **a s**ignaling scheme and a payment function employing $\mathcal { A } ^ { n }$ as **set of signals .**

**As a second crucial step, we show that we can focus on protocols without menus** $( \phi , p , \pi )$ **whose price p is equal to the budget** $b _ { k }$ **of one buyer’s type** $k \in \mathcal { K }$ **. Formally:**

**Lemma 10.** Given a protocol without menus, there always exists another protocol $( \phi , p , \pi )$ such that $p = b _ { k }$ for some $k \in \mathcal { K } _ { i }$ , while achieving the same seller’s expected utility as the original protocol.

**Finally, equipped with Lemma 9 and Lemma 10, we are ready to provide our polynomial-time algorithm. Intuitively,** since we can restrict the attention to protocols without menus $( \phi , p , \pi )$ that are generalized-direct and generalized**persuasive, and whose prices p belong to the set** $\{ b _ { k } \} _ { k \in \mathcal { K } }$ **, we can solve the seller’s problem by iterating over all the** possible price values $p \in \{ b _ { k } \} _ { k \in \mathcal { K } }$ and, for each of them, over all the possible subsets $\mathcal { R } \subseteq \check { \mathcal { K } } \cap \{ k \in \check { \mathcal { K } } : b _ { k } \geq p \}$ **of buyer’s types that satisfy the IR constraint. This can be done in polynomial time since the number of buyer’s types n is fixed. Then, for every price value** $p \in \{ b _ { k } \} _ { k \in \mathcal { K } }$ **and set** $\mathcal { R } \subseteq \widetilde { \mathcal { K } } \mathrel { \hat { \cap } } \{ k \in \mathcal { K } : b _ { k } \geq p \}$ **, it is sufficient to solve the following optimization problem:**

$$
\operatorname* { s u p } _ { \stackrel { \theta \geq 0 } { \pi \geq 0 } } \sum _ { k \in \mathcal { R } } \lambda _ { k } \sum _ { \substack { \boldsymbol { a } \in \mathcal { A } ^ { n } } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \boldsymbol { a } ) \left[ u _ { \theta } ^ { s } ( a _ { k } ) - \pi ( \boldsymbol { a } , a _ { k } ) \right] + \sum _ { k \notin \mathcal { R } } \lambda _ { k } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { s } ( b _ { \mu } ^ { k } ) \quad \mathrm { s . t . }\tag{6a}
$$

$$
\sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { \mathit { a } } ) \left[ u _ { \theta } ^ { k } ( a _ { k } ) + \pi ( \mathbf { \mathit { a } } , a _ { k } ) \right] \geq \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { \mathit { a } } ) \left[ u _ { \theta } ^ { k } ( a ^ { \prime } ) + \pi ( \mathbf { \mathit { a } } , a ^ { \prime } ) \right]
$$

$$
\forall k \in \mathcal { R } , \forall \pmb { a } \in \mathcal { A } ^ { n } , \forall a ^ { \prime } \neq a _ { k } \in \mathcal { A }\tag{6b}
$$

$$
\sum _ { \mathbf { a } \in \mathcal { A } ^ { n } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) \left[ u _ { \theta } ^ { k } ( a _ { k } ) + \pi ( \mathbf { a } , a _ { k } ) \right] - b _ { k } \geq \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \mu } ^ { k } )
$$

$$
\forall k \in \mathcal { R }\tag{6c}
$$

$$
\sum _ { \mathbf { a } \in \mathcal { A } ^ { n } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) \left[ u _ { \theta } ^ { k } ( a _ { k } ) + \pi ( \mathbf { a } , a _ { k } ) \right] - b _ { k } \leq \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \mu } ^ { k } )
$$

$$
\forall k \not \in \mathcal { R }\tag{6d}
$$

$$
\sum _ { \pmb { a } \in \mathcal { A } ^ { n } } \phi _ { \theta } ( \pmb { a } ) = 1
$$

$$
\forall \theta \in \Theta .\tag{6e}
$$

**By using techniques similar to those used in Section 3 for protocols with menus, we can show that Problem (6) is solvable in polynomial time by means of a suitable-defined LP. This allows us to state our last results:**

**Theorem 12.** Restricted to instances in which the number of buyer’s types n is fixed, the problem of computing a seller-optimal protocol without menus admits a polynomial-time algorithm.

**Corollary 4.** The problem of computing a seller-optimal protocol without menus always admits a maximum.

## References

Paola Alimonti and Viggo Kann. 2000. Some APX-completeness results for cubic graphs. Theoretical Computer Science 237 (04 2000), 123–134. [https://doi.org/10.1016/S0304-3975(98)00158-3](https://doi.org/10.1016/S0304-3975%2898%2900158-3)

Tal Alon, Paul Dütting, and Inbal Talgam-Cohen. 2021. Contracts with Private Cost per Unit-of-Effort. In Proceedings of the 22nd ACM Conference on Economics and Computation. 52–69.

Tal Alon, Paul Dütting, Yingkai Li, and Inbal Talgam-Cohen. 2022. Bayesian Analysis of Linear Contracts. arXiv:cs.GT/2211.06850

Moshe Babaioff, Robert Kleinberg, and Renato Paes Leme. 2012. Optimal mechanisms for selling information. In Proceedings of the 13th ACM Conference on Electronic Commerce. 92–109.

Dirk Bergemann, Alessandro Bonatti, and Alex Smolin. 2018. The Design and Price of Information. American Economic Review 108, 1 (January 2018), 1–48. [https://doi.org/10.1257/aer.20161079](https://doi.org/10.1257/aer.20161079)

Dirk Bergemann, Yang Cai, Grigoris Velegkas, and Mingfei Zhao. 2022. Is Selling Complete Information (Approximately) Optimal?. In Proceedings of the 23rd ACM Conference on Economics and Computation $(EC~^{\circ}22)$ . Association for Computing Machinery, New York, NY, USA, 608–663. [https://doi.org/10.1145/3490486.3538304](https://doi.org/10.1145/3490486.3538304)

Matteo Castiglioni, Alberto Marchesi, and Nicola Gatti. 2022a. Bayesian agency: Linear versus tractable contracts. Artificial Intelligence 307 (2022), 103684.

Matteo Castiglioni, Alberto Marchesi, and Nicola Gatti. 2022b. Designing Menus of Contracts Efficiently: The Power of Randomization. CoRR abs/2202.10966 (2022). [https://arxiv.org/abs/2202.10966](https://arxiv.org/abs/2202.10966)

Matteo Castiglioni, Alberto Marchesi, and Nicola Gatti. 2022c. Designing Menus of Contracts Efficiently: The Power of Randomization. In EC ’22: The 23rd ACM Conference on Economics and Computation. 705–735.

Yiling Chen, Haifeng Xu, and Shuran Zheng. 2020. Selling information through consulting. In Proceedings of the Fourteenth Annual ACM-SIAM Symposium on Discrete Algorithms. SIAM, 2412–2431.

Constantinos Daskalakis and Vasilis Syrgkanis. 2022. Learning in auctions: Regret is hard, envy is easy. Games and Economic Behavior (2022).

Shaddin Dughmi, Rad Niazadeh, Alexandros Psomas, and S Matthew Weinberg. 2019. Persuasion and incentives through the lens of duality. In International Conference on Web and Internet Economics. Springer, 142–155.

Shaddin Dughmi and Haifeng Xu. 2019. Algorithmic bayesian persuasion. SIAM J. Comput. 50, 3 (2019), STOC16–68.

Paul Dütting, Tim Roughgarden, and Inbal Talgam-Cohen. 2019. Simple versus optimal contracts. In Proceedings of the 2019 ACM Conference on Economics and Computation. 369–387.

Paul Dutting, Tim Roughgarden, and Inbal Talgam-Cohen. 2021. The complexity of contracts. SIAM J. Comput. 50, 1 (2021), 211–254.

Jiarui Gan, Minbiao Han, Jibang Wu, and Haifeng Xu. 2022. Optimal Coordination in Generalized Principal-Agent Problems: A Revisit and Extensions. arXiv preprint arXiv:2209.01146 (2022).

Guru Guruganesh, Jon Schneider, and Joshua R Wang. 2021. Contracts under moral hazard and adverse selection. In EC ’21: The 22nd ACM Conference on Economics and Computation. 563–582.

Venkatesan Guruswami and Prasad Raghavendra. 2009. Hardness of Learning Halfspaces with Noise. SIAM J. Comput. 39, 2 (2009), 742–765. [https://doi.org/10.1137/070685798](https://doi.org/10.1137/070685798)

Emir Kamenica and Matthew Gentzkow. 2011. Bayesian persuasion. American Economic Review 101, 6 (2011), 2590–2615.

Shuze Liu, Weiran Shen, and Haifeng Xu. 2021. Optimal Pricing of Information. Proceedings of the 22nd ACM Conference on Economics and Computation (2021).

Yoav Shoham and Kevin Leyton-Brown. 2008. Multiagent systems: Algorithmic, game-theoretic, and logical foundations. Cambridge University Press.

## A Proofs Omitted from Section 3

**Lemma 1.** Given any IC and IR seller’s protocol, it is always possible to recover an IC and IR seller’s protocol that is direct and persuasive, and it provides the seller with the same expected utility.

Proof. Let $\{ \left( \begin{matrix} { \phi ^ { k } , p _ { k } , \pi _ { k } } \\ \end{matrix} \right) \} _ { k \in \mathcal { K } }$ **be an IC and IR protocol such that there exist two signals** $s _ { 1 } , s _ { 2 } \in \mathcal { S }$ **inducing the same** best response ${ \bar { a } } \in A$ for a given receiver’s type $\bar { k } \in \mathcal { K } , i . e . , b _ { \xi ^ { s _ { 1 } } } ^ { \bar { k } } = b _ { \xi ^ { s _ { 2 } } } ^ { \bar { k } } = \bar { a }$

In the following, we show how to replace $\phi ^ { \bar { k } }$ and $\pi ^ { \bar { k } }$ with a new signaling scheme $\bar { \phi } ^ { \bar { k } }$ and a new payment function $\bar { \pi } ^ { \bar { k } }$ by merging $s _ { 1 } , s _ { 2 }$ into a single signal s¯. Formally we define: $\bar { \phi } _ { \theta } ^ { \bar { k } } ( \bar { s } ) = \phi _ { \theta } ^ { k } ( s _ { 1 } ) + \phi _ { \theta } ^ { k } ( s _ { 2 } )$ **for each** $\theta \in \Theta$ **. Similarly, we define:**

$$
\bar { \pi } ^ { \bar { k } } ( \bar { s } , \bar { a } ) = \frac { \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { \bar { k } } ( s _ { 1 } ) \pi _ { \bar { k } } ( s _ { 1 } , \bar { a } ) + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { \bar { k } } ( s _ { 2 } ) \pi _ { \bar { k } } ( s _ { 2 } , \bar { a } ) } { \sum _ { \theta \in \Theta } \mu _ { \theta } ( \phi _ { \theta } ^ { \bar { k } } ( s _ { 1 } ) + \phi _ { \theta } ^ { \bar { k } } ( s _ { 2 } ) ) } ,
$$

**Finally, we does not change all the other components of the protocol** $i . e .$ **, we leave these components of** $\{ \big ( \bar { \phi } ^ { k } , \tilde { \bar { p } } _ { k } , \bar { \pi } _ { k } \big ) \} _ { k \in \mathcal { K } }$ equal to the one in $\{ \big ( \phi ^ { k } , p _ { k } , \pi _ { k } \big ) \} _ { k \in \mathcal { K } }$ **To prove the lemma we show that the protocol** $\{ \left( \bar { \phi } ^ { k } , \bar { p } _ { k } , \bar { \pi } _ { k } \right) \} _ { k \in \mathcal { K } }$   achieves the same seller’s expected utility of $\{ \left( \phi ^ { k } , p _ { k } , \pi _ { k } \right) \} _ { k \in \mathcal { K } }$ **, while satisfying the IC and IR**   **constraints. As a first step, we observe that:**

$$
\begin{aligned} { } & { { } \sum _ { s \in \mathcal { S } \setminus \{ s _ { 1 } , s _ { 2 } \} } \sum _ { \theta \in \Theta } \mu _ { \theta } \bar { \phi } _ { \theta } ^ { \bar { k } } ( s ) \left[ u _ { \theta } ^ { \bar { k } } ( b _ { \xi ^ { s } , \bar { \pi } } ^ { \bar { k } } ) + \bar { \pi } _ { \bar { k } } ( s , b _ { \xi ^ { s } , \bar { \pi } } ^ { \bar { k } } ) \right] + \sum _ { \theta \in \Theta } \mu _ { \theta } \bar { \phi } _ { \theta } ^ { \bar { k } } ( \bar { s } ) [ u _ { \theta } ^ { \bar { k } } ( \bar { a } ) + \bar { \pi } _ { \bar { k } } ( \bar { s } , \bar { a } ) ] - \bar { p } _ { \bar { k } } = } \\ { } & { { } \sum _ { s \in \mathcal { S } \setminus \{ s _ { 1 } , s _ { 2 } \} } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { \bar { k } } ( s ) \left[ u _ { \theta } ^ { \bar { k } } ( b _ { \xi ^ { s } , \pi } ^ { \bar { k } } ) + \pi _ { \bar { k } } ( s , b _ { \xi ^ { s } , \pi } ^ { \bar { k } } ) \right] + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { \bar { k } } ( s _ { 1 } ) [ u _ { \theta } ^ { \bar { k } } ( \bar { a } ) + \pi _ { \bar { k } } ( s _ { 1 } , \bar { a } ) ] + } \\ { } & { { } \quad + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { \bar { k } } ( s _ { 2 } ) [ u _ { \theta } ^ { \bar { k } } ( \bar { a } ) + \pi _ { \bar { k } } ( s _ { 2 } , \bar { a } ) ] - p _ { \bar { k } } . } \\ \end{aligned}
$$

The latter equality holds by linearity and proves that the protocol $\{ ( \bar { \phi } ^ { k } , \bar { p } _ { k } , \bar { \pi } _ { k } ) \} _ { k \in \mathcal { K } }$ **preserves the left-hand sides of the IR and IC constraints. Moreover, thanks to the convexity of the max operator, we can show that:**

$$
\begin{aligned} { } & { { } \operatorname* { m a x } _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { \vec { k } } ( s _ { 1 } ) [ u _ { \theta } ^ { \vec { k } } ( a ) + \pi _ { \vec { k } } ( s _ { 1 } , a ) ] + \operatorname* { m a x } _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { \vec { k } } ( s _ { 2 } ) [ u _ { \theta } ^ { \vec { k } } ( a ) + \pi _ { \vec { k } } ( s _ { 2 } , a ) ] - p _ { \vec { k } } \geq } \\ { } & { { } \operatorname* { m a x } _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } \bar { \phi } _ { \theta } ^ { \vec { k } } ( \bar { s } ) [ u _ { \theta } ^ { \vec { k } } ( a ) + \bar { \pi } _ { \vec { k } } ( \bar { s } , a ) ] - p _ { \vec { k } } . } \\ \end{aligned}
$$

**Then, by summing over the set** $\quad ( {  } \mathcal { S } {  } \cup {  } \{ {  } \bar { s } {  } \} {  } ) {  } \backslash {  } \{ {  } s _ { {  } 1 } {  } , {  } s _ { {  } 2 } {  } \}$ **, we notice that the value of the right-hand side of the IC constraints** achieved by the protocol $\{ ( \bar { \phi } ^ { k } , \bar { p } _ { k } , \bar { \pi } _ { k } ) \} _ { k \in \mathcal { K } }$ is less or equal to the the value achieved by $\{ ( \phi ^ { k } , p _ { k } , \pi _ { k } ) \} _ { k \in \mathcal { K } }$ **Due to that, we can easily conclude that the new protocol preserves the IC and the IR constraints. Finally, by observing that the following equality holds:**

$$
\sum _ { \theta \in \Theta } \mu _ { \theta } \bar { \phi } _ { \theta } ^ { \bar { k } } ( \bar { s } ) [ u _ { \theta } ^ { \bar { k } } ( \bar { a } ) + \bar { \pi } _ { \bar { k } } ( \bar { s } , \bar { a } ) ] = \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { \bar { k } } ( s _ { 1 } ) [ u _ { \theta } ^ { \bar { k } } ( \bar { a } ) + \pi _ { \bar { k } } ( s _ { 1 } , \bar { a } ) ] + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { \bar { k } } ( s _ { 2 } ) [ u _ { \theta } ^ { \bar { k } } ( \bar { a } ) + \pi _ { \bar { k } } ( s _ { 2 } , \bar { a } ) ] ,
$$

**we can easily prove that the two protocols achieve the same seller’s expected utility. Then, by iterating this procedure for each buyer’s type and couple of signals until there are no two signals inducing the same best response for that type, we get a protocol that employs direct and persuasive signals.** □

**Lemma 2.** Given an IC and IR protocol $\{ ( \phi ^ { k } , p _ { k } , \pi _ { k } ) \} _ { k \in \mathcal { K } }$ that is direct and persuasive, it is always possible to recover an IC and IR protocol $\{ ( \phi ^ { k } , \tilde { p } _ { k } , \tilde { \pi } _ { k } ) \} _ { k \in \mathcal { K } }$ such that: it is direct and persuasive, it provides the same seller’s expected utility as the original protocol, and, for every buyers’ type $k \in \mathcal { K } ,$ , it satisfies $\tilde { p } _ { k } = b _ { k }$ **a**nd $\tilde { \pi } _ { k } ( a , a ^ { \prime } ) = 0   f _ { } { o r }$ all $a \neq a ^ { \prime } \in { \dot { \mathcal { A } } } .$

Proof. We first prove that by setting $\tilde { \pi } _ { k } ( a , a ^ { \prime } )   =   0$ **for each** $a   \neq   a ^ { \prime }   \in   A$ **a**nd $k   \in   { \mathcal { K } } .$ **, the seller’s expected utility** does not change and the IC and IR constraints are preserved. First, we show that by taking $\tilde { \pi } _ { k } ( a , a ^ { \prime } )   =   0$ **for each** $a \neq a ^ { \prime } \in \mathcal { A }$ **a**nd $k \in \mathcal { K }$ , the signaling schemes $\phi ^ { k }$ **remain persuasive. Indeed, we have that:**

$$
\begin{aligned} { \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ) u _ { \theta } ^ { k } ( a ) + \pi _ { k } ( a , a ) } & { { } \geq \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ^ { \prime } ) u _ { \theta } ^ { k } ( a ^ { \prime } ) + \pi _ { k } ( a , a ^ { \prime } ) } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ^ { \prime } ) u _ { \theta } ^ { k } ( a ^ { \prime } ) . } \\ \end{aligned}
$$

**Moreover, the left-hand side of all the equations defining the IR and IC constraints does not change since it depends** only from the payments $\tilde { \pi } _ { k } ( a , a ) \: = \: \tilde { \pi _ { k } ( a , a ) }$ for each $\overline { { a ^ { \prime } } } \in \mathcal { A }$ that remains unchanged. Furthermore, by setting $\tilde { \pi } _ { k } ( a , a ^ { \prime } )   =   0$ **for each a** $\neq a^{\prime} \in \mathcal{A}$ **a**nd $\dot { k } \in \mathcal { K }$ **, the right-hand sides of the IC constraints achieve smaller or equal values, since, intuitively, we are setting to zero non-negative values. Hence, the IC constraints are satisfied. Finally, by** observing that the left-hand sides of the IR constraints and the seller’s expected utility do not embed terms $\tilde { \pi } _ { k } ( \dot { a } , \dot { a ^ { \prime } } )$ with $a \neq \bar { a ^ { \prime } } \in \mathcal { A }$ **a**nd $k \in \mathcal { K }$ **, we conclude the first part of the proof.**

**In the second part of the proof we show that it is always possible to define a protocol in which the seller asks to each buyer’s type to deposit all their budget at the beginning of the interaction, achieving the same seller’s ex**pected utility and satisfying the constraints. Formally, we show that given a protocol $\{ \left( \phi ^ { k } , p _ { k } , \pi _ { k } \right) \} _ { k \in \mathcal { K } }$ **the protocol** $\{ \left( \phi ^ { k } , \tilde { p } _ { k } , \tilde { \pi } _ { k } \right) \} _ { k \in \mathcal { K } }$ **, with** $\tilde { p } _ { k }   =   b _ { k }$ **and** $\tilde { \pi } _ { k } ( a )   =   \pi _ { k } ( a , a )   +   b _ { k }   -   p _ { k }$ **for each** $k \in \mathcal { K }$  **and** $a \in { \mathcal { A } } ,$ **achieves the same**   **seller’s expected utility. Indeed by linearity we have:**

$$
\begin{aligned} { \sum _ { k \in \mathcal { K } } \lambda _ { k } \Big [ \sum _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ) u _ { \theta } ^ { s } ( a ) - \pi _ { k } ( a ) + p _ { k } \Big ] = } & { { } \sum _ { k \in \mathcal { K } } \lambda _ { k } \Big [ \sum _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( s ) u _ { \theta } ^ { s } ( a ) - \pi _ { k } ( a ) + b _ { k } - b _ { k } + p _ { k } \Big ] } \\ { = } & { { } \sum _ { k \in \mathcal { K } } \lambda _ { k } \Big [ \sum _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k } ( a ) u _ { \theta } ^ { s } ( a ) - \widetilde { \pi } _ { k } ( a ) + b _ { k } \Big ] . } \\ \end{aligned}
$$

With similar arguments it is easy to check that the protocol $\{ \left( \phi ^ { k } , \tilde { p } _ { k } , \tilde { \pi } _ { k } \right) \} _ { k \in \mathcal { K } }$ **satisfies the IC and IR constraints, concluding the lemma.** □

**Lemma 3.** The optimal value of $L P \left( 3 \right)$ is at least as large as the supremum in Problem **(2)**.

Proof. We show that for each protocol $\{ \left( \begin{matrix} { \phi ^ { k } , p _ { k } , \pi _ { k } } \\ \end{matrix} \right) \} _ { k \in \mathcal { K } }$ **that is feasible for Problem (2), we can derive a solution to**   **LP (3) with at least the same value. This is sufficient to prove the statement.**

By Lemma 1 and Lemma 2, we focus without loss of generality on protocols $\{ \left( \begin{matrix} { \phi ^ { k } , p _ { k } , \pi _ { k } } \\ \end{matrix} \right) \} _ { k \in \mathcal { K } }$ **that are direct and persuasive. Then, we can build a solution** $( \bar { \phi } , \bar { l } , \bar { y } )$ **to** $\mathrm { L P } \left( 3 \right)$ **letting**

$$
\bar { l } _ { k } ( a ) = \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( a ) \pi _ { k } ( a )
$$

**for each** $k \in \mathcal { K }$ **and** $a \in { \mathcal { A } } ,$ and

$$
\bar { y } _ { k , k ^ { \prime } , a } = \operatorname* { m a x } \left\{ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k ^ { \prime } } ( a ) \left( u _ { \theta } ^ { k } ( a ) + \pi _ { k ^ { \prime } } ( a , a ) \right) , \operatorname* { m a x } _ { a ^ { \prime } \neq a } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { k ^ { \prime } } ( a ^ { \prime } ) u _ { \theta } ^ { k } ( a ^ { \prime } ) \right\}
$$

**for each** $k , k ^ { \prime } \in \mathcal { K }$ **and** $a \in { \mathcal { A } } .$ **Moreover, we let** ${ \bar { \phi } } = \phi .$ **It is easy to verify that the solution** $( \bar { \phi } , \bar { l } , \bar { y } )$ **results feasible** for $\mathrm { L P } \left( 3 \right)$ □

**Lemma 4.** Given a feasible solution to $L P ( 3 ) ,$ , it is possible to recover in polynomial time an IC and IR protocol whose seller’s expected utility is greater than or equal to the value of the solution to $L P \left( 3 \right)$

Proof. **As a first step we show that from a feasible solution** $( \phi , l , y )$ **t**o $\mathrm { L P } \left( 3 \right)$ we can recover another solution with at least the same value in which if $\pi _ { k } ( a ) > 0$ then there exists a $\theta \in \Theta$ such that $\phi _ { \theta } ^ { k } ( a ) > 0 .$ Specifically, given a $k \in \mathcal { K }$ **a**nd an $a \in \mathcal { A }$ such that $\phi _ { \theta } ^ { k } ( a ) = 0$ for all $\theta \in \Theta$ and $l _ { k } ( a ) > 0$ , let $\bar { a } \in \mathcal { A }$ be $( \bar { a } , \bar { \theta } )$ be any couple of an action and a state such that $\phi _ { \bar { \theta } } ^ { k } ( \bar { a } ) > 0$ **. We now define a new feasible solution** $( \bar { \phi } , \bar { l } , \bar { y } )$ **as follows:**

$$
\begin{aligned} { } & { { } \bullet \bar { l } _ { k } ( a ) = 0 } \\ { } & { { } \bullet \bar { l } _ { k } ( \bar { a } ) = l _ { k } ( a ) + l _ { k } ( \bar { a } ) } \\ { } & { { } \bullet \bar { y } _ { k ^ { \prime } , k , a } = 0 \quad \forall k ^ { \prime } \in \mathcal { K } } \\ { } & { { } \bullet \bar { y } _ { k ^ { \prime } , k , \bar { a } } = y _ { k ^ { \prime } , k , \bar { a } } + l _ { k } ( a ) \quad \forall k ^ { \prime } \in \mathcal { K } , } \\ \end{aligned}
$$

**while we leave all the other terms variables equal to the ones in** $( \phi , l , y )$ **It is easy to check that the solution** $( \bar { \phi } , \bar { l } , \bar { y } )$ **ach**ieves the same seller’s expected utility while satisfying the constrains. Applying this procedure for each couple $( k , a )$ such that $\phi _ { \theta } ^ { k } ( a ) = 0$ for all $\theta \in \Theta$ and $l _ { k } ( a ) > 0$ , we obtain a new solution $( \tilde { \phi } , \tilde { l } , \tilde { y } )$ such that if ${ } ^ { \cdot } \tilde { l } _ { k } ( a ) > 0$ then there exists a $\theta \in \Theta$ such that $\tilde { \phi } _ { \theta } ^ { k } ( a ) > 0$

To recover a feasible protocol we just need to set payments as follows. For each couple $( k , a )$ , if there exists a $\theta \in \Theta$ such that $\tilde { \phi } _ { \theta } ^ { k } ( a )   >   0$ , we set $\tilde { \pi } _ { k } ( a ) { = } \tilde { l } _ { k } ( a ) / ( \textstyle \sum _ { \theta \in \Theta } \mu _ { \theta } \tilde { \phi } _ { \theta } ^ { k } ( a ) )$ . Otherwise, we set $\tilde { \pi } _ { k } ( a ) = 0$ . Notice that the ratio $\tilde { l } _ { k } ( a ) / ( \textstyle \sum _ { \theta \in \Theta } \mu _ { \theta } \tilde { \phi } _ { \theta } ^ { k } ( a ) )$ Pis always well defined. Moreover, it is easy to see that $\{ \tilde { \phi } ^ { k } , \tilde { p } _ { k } , \tilde { \pi } _ { k } \} _ { k \in \mathcal { K } } ,$ , with $\tilde { p } _ { k }   =   b _ { k }$ for each $k \in \mathcal { K }$ is a feasible solution to Problem (2) with at least the same value as $( \phi , l , y )$ **for** LP (3) . This concludes **the proof.** □

**Theorem 1.** There exists a polynomial-time algorithm that computes a protocol with menus that maximizes the seller’s expected utility.

Proof. **The algorithm solves LP 3. By Lemma 3, this solution has value greater or equal to the supremum of Program 2. Then, exploiting Lemma 4, we can recover in polynomial-time a protocol with at least the same utility,** i.e.**, an optimal one.** □

## B Proofs Omitted from Section 4

**Lemma 5.** Given a posterior $\xi   \in   \Delta _ { \Theta }$ , solving Problem **(4)** is equivalent to computing a contract maximizing the principal’s expected utility in an instance of observable-action principal-agent problem such that, for every agent’s type $k \in \mathcal { K }$ and action $a \in { \mathcal { A } } _ { \mathrm { t } }$ , the following holds:

$$
c _ { a } ^ { k } = \sum _ { \theta \in \Theta } \xi _ { \theta } \left[ u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) - u _ { \theta } ^ { k } ( a ) \right] \quad \mathit { a n d } \quad r _ { a } = \sum _ { \theta \in \Theta } \xi _ { \theta }   u _ { \theta } ^ { s } ( a ) .
$$

Moreover, finding an optimal contract in any instance of observable-action principal-agent problem can be reduced in polynomial time to computing a seller-optimal protocol without menus in a problem instance in which the buyer has limited liability and there is only one state of nature.

Proof. **We start proving the first part of the statement. Given an instance of Problem (4), we build an instance of the** observable-action principal-agent problem with $\begin{array} { r } { c _ { a } ^ { k } = \sum _ { \theta \in \Theta } \xi _ { \theta } \left[ u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) - u _ { \theta } ^ { k } ( a ) \right] } \end{array}$ and $\begin{array} { r } { r _ { a } = \sum _ { \theta \in \Theta } \xi _ { \theta }   u _ { \theta } ^ { s } ( a ) } \end{array}$ . To prove the equivalence between the two settings, we first show that the set of best-responses for the two problems coincides. Indeed, given a payment function π and a type $k \in \mathcal { K } ,$ , le**t** $a \in \mathcal { B } _ { \xi , \pi } ^ { k }$ **.** Then, for each $a ^ { \prime } \in \mathcal { A }$

$$
\begin{aligned} { \pi ( a ) - c _ { a } ^ { k } } & { { } = \pi ( a ) - \sum _ { \theta \in \Theta } \xi _ { \theta } \left[ u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) - u _ { \theta } ^ { k } ( a ) \right] } \\ { } & { { } = \pi ( a ) + \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a ) - \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) } \\ { } & { { } \geq \pi ( a ^ { \prime } ) + \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a ^ { \prime } ) - \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) } \\ { } & { { } = \pi ( a ^ { \prime } ) - c _ { a ^ { \prime } } ^ { k } , } \\ \end{aligned}
$$

showing that $a \in \mathcal { B } _ { \pi } ^ { k }$ . Similarly, we can prove that if $a \in \mathcal { B } _ { \pi } ^ { k }$ , then $a \in \mathcal { B } _ { \xi , \pi } ^ { k }$ This implies that the set of best responses are equivalent for each payment function π, i.e., $\mathcal { B } _ { \pi } ^ { k } = \mathcal { B } _ { \xi , \pi } ^ { k }$ **. Hence,**

$$
\begin{aligned} { \operatorname * { a r g m a x } _ { \pi } \sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ r _ { b _ { \pi } ^ { k } } - \pi ( b _ { \pi } ^ { k } ) \right] } & { { } = \operatorname * { a r g m a x } _ { \pi } \sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \pi } ^ { k } ) - \sum _ { \theta \in \Theta } \xi _ { \theta } \left[ u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \pi } ^ { k } ) \right] \right] } \\ { } & { { } = \operatorname * { a r g m a x } _ { \pi } \sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \pi } ^ { k } ) + \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( b _ { \pi } ^ { k } ) \right] } \\ { } & { { } = \operatorname * { a r g m a x } _ { \pi } \sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k } ) + \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( b _ { \xi , \pi } ^ { k } ) \right] , } \\ \end{aligned}
$$

**showing the equivalence between the two problems. This proves the first part of the statement.**

**We now show that from an instance of the observable-action principal-agent problem we can always build an instance of the selling-information problem without menus and with only a single state of nature θ. In particular, we set** $u _ { \theta } ^ { s } ( a ) = r _ { a }$ for each $a \in { \mathcal { A } } ,$ and $u _ { \theta } ^ { k } ( a ) = 1 - c _ { a } ^ { k }$ for each $a \in \mathcal { A }$ **and** $k \in \mathcal { K }$ **. Following a analysis similar to the first part of the proof, we can show that the two problems are equivalent. This concludes the proof.** □

**Theorem 3.** In observable-action principal-agent problems, the problem of computing a contract maximizing the principal’s expected utility is APX-hard.

Proof. **We reduce from vertex cover in cubic graphs. Formally, it is** NP**-hard to approximate the size of the minimum vertex cover in cubic graphs with an approximation** $( 1 + \varepsilon )$ **, for a given constant** $\varepsilon > 0$ **Alimonti and Kann (2000). Let** $\eta = \varepsilon / 7$ **. We show that an** $(1 - \eta) -approximation$ **to the principal-agent problem with observable actions can be used to provide a** $( 1 + \varepsilon )$ **approximation to vertex cover, concluding the proof.**

**Consider an instance of vertex cover** $( V , E )$ **with nodes** $V$ **and edges** $E .$ **Let** $\rho = | V |$ **and** $\ell = | E |$ **. Given a vertex** $v \in V$ **,** we let $E ( v )$ be the set of edges e such that v is one of the extreme of the edge e. Similarly, given an edge $e \in E$ let $V ( e )$ **be the set of vertexes v such that e is an edge with extreme** $v ,$ **We build an instance of the principal-agent problem with observable actions as follows. For each vertex** $v \in V$ **, there exists an agent’s type** $k _ { v }$ **, while for each** $e \in E$ **, there exists a type** $k _ { e }$ **. For each vertex** $v \in V$ **, there exists an action** $a _ { v }$ **and an additional action** $a _ { - }$ **. The cost** of a type $k _ { e } , e \in E , \mathrm { i s } \; \dot { c } _ { a _ { - } } ^ { k _ { e } } = 0 , c _ { a _ { v } } ^ { k _ { e } } = { \textstyle { \frac { 1 } { 2 } } } \; \mathrm { i f } \; e \in E ( v )$ and 1 otherwise. The cost of a type $k _ { v } ,   v \in V$ , is $c _ { a _ { v } } ^ { k _ { v } } = 0$ **, and 1 otherwise. Finally, the principal’s utility is equal to 1 if the action is in** $\{ a _ { v } \} _ { v \in V } ,$ , while is equal to 0 otherwise, $i . e .$ $u _ { a _ { v } } ^ { s } = 1$ for each $v \in V$ and $u _ { a _ { - } } ^ { s } = 0$ **.** All the types are equally probable, $\begin{array} { r } { \widehat { i . e . , \lambda _ { k } } = \frac { 1 } { \rho + \ell } } \end{array}$ for each $k \in \mathcal { K }$

First, we show that if there exists a vertex cover $V ^ { \star }$ of size $\nu ,$ the value of the problem is at least $\frac { \scriptstyle { \left( \rho - \nu \right) } + \frac { \nu } { 2 } + \frac { \ell } { 2 } } { \rho + \ell }$ **. Consider** the payment function such that $\pi ( a _ { v } ) = { \textstyle { \frac { 1 } { 2 } } } \operatorname { i f } v \in V ^ { \star }$ **and** 0 otherwise. A type $k _ { v }$ with v $\notin V ^ { \star }$ plays the action $a _ { v }$ **an**d receives a payment of 0. A type $k _ { v }$ with $v \in V ^ { \star }$ plays the action $a _ { v }$ and receives a payment of $\frac { 1 } { 2 }$ . A type $k _ { e }$ plays an action $a _ { v }$ such that $e \in E ( v )$ (this action exists by construction) and receives a payment of $\frac { 1 } { 2 }$ **. It is easy to see that the** expected seller’s utility is $\frac { \scriptstyle ( \rho - \nu ) + \frac { \nu } { 2 } + \frac { \ell } { 2 } } { \rho + \ell }$

**Suppose that there exists an algorithm that provides a** $1 - \eta$ **a**pproximation. This implies that the algorithm returns a **solution,** i.e., a payment function π, with value at least $\begin{array} { r } { ( 1 - \eta ) \frac { \rho - \frac { k } { 2 } + \frac { \ell } { 2 } } { \rho + \ell } } \end{array}$ **. We show how to exploit the payment function** $\pi$ **to build a vertex cover of size at most** $( 1 + \varepsilon ) \nu$ **in polynomial time. In particular, given π we recover a vertex cover** $\bar { V }$ **of the desired size as follows. First, it is easy to see that we can set the payment** $\pi ( a _ { - } ) = 0$ **and payments** $\pi ( a _ { v } ) \in \{ 0 , { \textstyle { \frac { 1 } { 2 } } } \}$ for each $v \in V$ without decreasing the utility. Intuitively, payments are useful only to change the best response of a type $k _ { e } ,   e \in E$ **,** from $a _ { - } \mathbin { \mathsf { t o } } a _ { v } ,   v \in V$ . To do $\mathbf { S 0 } ,$ it is sufficient a payment of $\frac { 1 } { 2 }$ . Then, let $\bar { E }$ be the set of edges $e \in E$ such that the best response of $k _ { e }$ is $a _ { - } ,   i . e . ,   \bar { E } = \{ e \in E : b _ { \pi } ^ { k _ { e } } = a _ { - } \}$ . Consider a edge $e \in \bar { E }$ and a vertex $v \in V ( e )$ . Since $e \in \bar { E }$ **t**he payment $\pi ( a _ { v } ) = 0$ and no type $k _ { e }$ plays action $a _ { v } .$ . Hence, if we modify the payments by letting $\pi ( a _ { v } ) = { \textstyle { \frac { 1 } { 2 } } }$ on the action $a _ { v }$ we have three effects: i) the type $k _ { e }$ changes the best response to $a _ { v } , \mathbf { \dot { u } } )$ some other types $e ^ { \prime } \in E$ could change from action $a _ { - }$ **t**o ${ a _ { v } , } ^ { 1 3 }$ iii) the payment of type $k _ { v }$ increases by $\frac { 1 } { 2 }$ . Overall the principal’s total utility increases by $\textstyle { \frac { 1 } { 2 } } \lambda _ { k _ { \ell } }$ since $k _ { e }$ changes from action $a _ { - }$ with payment 0 to action $a _ { v }$ with payment $\frac { 1 } { 2 }$ , and it decreases by $- { \textstyle \frac { 1 } { 2 } } \lambda _ { k _ { 1 } }$ as the payment to type $k _ { v }$ increases by $\frac { 1 } { 2 }$ . Moreover, if other types $k _ { e ^ { \prime } } ,   e ^ { \prime } \neq e$ change from a− with payment 0 to action $a _ { v }$ with payment $\frac { 1 } { 2 }$ **the** principal’s utility increases. This implies that the principal’s utility does not decrease with this procedure. Hence, repeating this procedure we can build a payment function π with the same utility such that all the agent’s type plays actions $a _ { v } ,   v \in V$ . Then, let V¯ be the set of vertexes with at least one agent of type $k _ { e } , e \in E$ that plays this action, i.e., $, \bar { V } = \{ v \in V : b _ { \pi } ^ { k _ { e } } = a _ { v } , e \in E \}$ . We show that $\bar { V }$ is an vertex cover of size at most $( 1 + \epsilon ) \nu$ **,** concluding the proof. Notice that we can set payment $\pi ( a _ { v } ) = 0$ for each $v \in V \setminus \bar { V }$ without decreasing the seller’s utility. Removing the payment does not change any best response since the only type playing the action $a _ { v }$ is the type $k _ { v } ,$ **the** utility $\stackrel { \sim } { u } \stackrel { \sim } { \vphantom { u } ^ { k _ { v } } ( a _ { v } ) }   =   1$ **, and the utility of playing any other action** $a \neq a _ { v }$ **is** $\textstyle u ^ { k _ { v } } ( a ) + \pi ( a ) \leq { \frac { 1 } { 2 } }$ Then, the principal’s utility is

$$
\frac { ( \rho - | \bar { V } | ) - \frac { 1 } { 2 } | \bar { V } | + \frac { 1 } { 2 } \ell } { \rho + \ell } = \frac { \rho - \frac { 1 } { 2 } | \bar { V } | + \frac { 1 } { 2 } \ell } { \rho + \ell } ,
$$

since $\rho - | \bar { V } |$ types $k _ { v } ,   v \in V$ **,** play $a _ { v }$ and receive payment $0 , | \bar { V } |$ types $k _ { v } , v \in V ,$ , play $a _ { v }$ and receive payment $\frac { 1 } { 2 }$ , and all the types $k _ { e } ,   e \in E ,$ play an action $a _ { v } ,   v \in V$ and receive payment $\frac { 1 } { 2 }$ **. Then, since the principal’s utility is by** assumption $\begin{array} { r } { \frac { \rho - \frac { 1 } { 2 } | \bar { V } | + \frac { 1 } { 2 } \ell } { \rho + \ell } \geq ( 1 - \eta ) \frac { \rho - \frac { \nu } { 2 } + \frac { \ell } { 2 } } { \rho + \ell } } \end{array}$ **, it holds**

$$
| \bar { V } | \leq \eta ( 2 \rho + \ell ) + \nu \leq ( 1 + 7 \eta ) \nu = ( 1 + 7 \eta ) \nu = ( 1 + \varepsilon ) \nu ,
$$

where the second inequality comes from $\rho = { \textstyle { \frac { 2 } { 3 } } } \ell$ **and** $\ell \leq 3 \nu .$ **.** This concludes the proof.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">13Notice that there could be other actions $a _ { v } ^ { \prime }$ with $\pi ( a _ { v ^ { \prime } } ) = { \textstyle { \frac { 1 } { 2 } } }$ that provides the same utility of $a _ { v }$ for both the principal and the agent.</span></small>

**Corollary 2.** Given a posterior $\xi \in \Delta _ { \Theta }$ **,** for any $\rho   \in   ( 0 , 1 / 2 ]$ there exists a payment function π : $\Delta _ { \Theta } \times \mathcal { A } \rightarrow \mathbb { R } _ { + }$ such that $\pi ( \xi , a )   =   \beta   \textstyle \sum _ { \theta \in \Theta } \xi _ { \theta }   \stackrel { \cdot } { u } _ { \theta } ^ { s } ( a )   \mathit { f o r \quad }$ every $a \in { \mathcal { A } } ,$ where $\beta \in [ 0 , 1 ]$ is an (action-independent) parameter, and, Padditionally, the following holds:

$$
\sum _ { k \in \mathcal { K } } \lambda _ { k } \sum _ { \theta \in \Theta } \xi _ { \theta } \left[ u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k } ) - \pi ( s , b _ { \xi , \pi } ^ { k } ) \right] \geq \rho \sum _ { k \in \mathcal { K } } \lambda _ { k } \operatorname* { m a x } _ { a \in A } \sum _ { \theta \in \Theta } \xi _ { \theta } \left[ u _ { \theta } ^ { s } ( a ) + u _ { \theta } ^ { k } ( a ) - u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) \right] - 2 ^ { \Omega ( 1 / \rho ) } .
$$

Moreover, such a parameter β is equal to $1 - 2 ^ { - i }$ for some $i \in \{ 1 , \ldots , \lfloor \llcorner / \llcorner \rho \rfloor \}$

Proof. **As a first step, we notice that even if Castiglioni et al. (2022a) show that linear contracts provide the desired approximation with respect to optimal contracts, their proof can be extended to show that linear contracts provide the same approximation with respect to the optimal social welfare,** $\begin{array} { r } { i . e . , \sum _ { k \in \mathcal { K } } \lambda _ { k } \operatorname* { m a x } _ { a \in \mathcal { A } } [ r _ { a }   -   c _ { a } ^ { k } ] } \end{array}$ . To prove this result, it Pis sufficient to follow all the steps of Theorem 3 of (Castiglioni et al., 2022a) except for the one in which Observation 1 **is employed to upperboud the value of the optimal contract with the social welfare. Finally, we can modify this result to hold in our setting exploiting Lemma 5.** □

## C Proofs Omitted from Section 5

**Lemma 6.** Given any $\epsilon , \alpha > 0 ,$ , a posterior $\xi ^ { * } \in \Delta _ { \Theta }$ , and a payment function $\pi : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ , there always exists a signaling scheme $\gamma \in \Delta _ { \Xi _ { a } }$ with $\dot { [ } q = 2 \log ( 2 m / \alpha ) / \epsilon ^ { 2 }$ such that:

$$
\sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k , \epsilon } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k , \epsilon } ) \right] \geq \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } \: u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi } ^ { k } ) - \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ { k } ) - \alpha ,
$$

for every buyer’s type $k \in \mathcal { K } _ { i }$ , where we let $\pi : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ be a payment function that is optimal in every posterior $\xi \in \Xi _ { q }$ when the buyer plays an ǫ-best response, i.e., π solves Problem **(4)** for every $\xi \in \Xi _ { q }$ with $b _ { \xi , \pi } ^ { k }$ replaced by $b _ { \xi , \pi } ^ { k , \epsilon } .$ Furthermore, the signaling scheme γ satisfies:

$$
\sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi }   \xi _ { \theta } = \xi _ { \theta } ^ { * } \qquad \forall \theta \in \Theta .
$$

Proof. Let $\tilde { \xi } \; \in \; \Xi _ { q }$ be the empirical mean of $q i . i . d .$ samples drawn according to $\xi ^ { * }   \in   \Delta _ { \Theta }$ , where each $\theta \in \Theta$ **h**as probability $\xi _ { \theta } ^ { * }$ of being sampled. Therefore, $\tilde { \xi } \in \Xi _ { q }$ is a random vector supported on q-uniform posteriors with expectation $\xi ^ { * } \in \Delta _ { \Theta }$ . Moreover, let $\gamma \in \Delta _ { \Xi _ { c } }$ be a probability distribution such as, for each $\xi \in \Xi _ { q } ,$ it holds $\gamma _ { \xi } =$ $\operatorname* { P r } ( \tilde { \xi } = \xi )$ . We build a new payment function π˜ such that for each $\xi \in \Delta _ { \Theta }$ and $a \in { \mathcal { A } } .$ , we have $\tilde { \pi } ( \xi , a )   =   \pi ( \xi ^ { * } , a )$ Moreover, we let $\Xi _ { q , \cdot }$ **ǫ be the set of posteriors such that** $\xi \in \Xi _ { q , \mathfrak { e } }$ **ǫ if and only if for each** $a \in \mathcal { A }$ **it holds:**

$$
\left| \sum _ { \theta \in \Theta } \left( \xi _ { \theta } u _ { \theta } ^ { k } ( a ) - \xi _ { \theta } ^ { * } u _ { \theta } ^ { k } ( a ) \right) \right| \leq \frac { \epsilon } { 2 } .\tag{7}
$$

Then, for each $\xi \in \Xi _ { q , \epsilon }$ , we have that $\mathcal { B } _ { \xi ^ { * } , \pi } ^ { k } \subseteq \mathcal { B } _ { \xi , \pi } ^ { k , \epsilon }$ . In particular, for any $a ^ { * } \in \mathcal { B } _ { \xi ^ { * } , \pi } ^ { k } , \xi \in \Xi _ { q , \epsilon }$ **a**nd $a \in { \mathcal { A } } { : }$

$$
\begin{aligned} { \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a ^ { * } ) + \tilde { \pi } ( \xi , a ^ { * } ) } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } u _ { \theta } ^ { k } ( a ^ { * } ) + \tilde { \pi } ( \xi ^ { * } , a ^ { * } ) - \frac { \epsilon } { 2 } \quad } & { \operatorname { ( B y \; E q . \; ( 7 ) \; a n d \; t h e \; d e f i n i i o n \; o f \; \mathcal { B } _ { \xi ^ { * } , \pi } ^ { k } ) } } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } u _ { \theta } ^ { k } ( a ) + \tilde { \pi } ( \xi ^ { * } , a ) - \frac { \epsilon } { 2 } \quad } & { } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a ) + \tilde { \pi } ( \xi , a ) - \epsilon \quad } & { \operatorname { ( B y \; E q u a i o n \; ( 7 ) ) } } \\ \end{aligned}
$$

which is precisely the definition of $\mathcal { B } _ { \xi ^ { * } , \pi } ^ { k , \epsilon }$

For each $a \in { \mathcal { A } } ,$ let $\begin{array} { r } { \tilde { t } _ { a } ^ { k } : = \sum _ { \theta \in \Theta } \tilde { \xi } _ { \theta } u _ { \theta } ^ { k } ( a )   +   \tilde { \pi } ( \tilde { \xi } , a )   \mathrm { a n d }   t _ { a } ^ { k } : = \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } u _ { \theta } ^ { k } ( a )   +   \tilde { \pi } ( \xi ^ { * } , a ) } \end{array}$ **. By the Hoeffding’s inequality** we have that, for each a $\iota \in { \mathcal { A } } ,$

$$
\operatorname* { P r } ( | \tilde { t } _ { a } ^ { k } - \mathbb { E } [ \tilde { t } _ { a } ^ { k } ] | \geq \frac { \epsilon } { 2 } ) \leq 2 e ^ { - 2 q ( \epsilon / 2 ) ^ { 2 } } = 2 e ^ { - \operatorname { l o g } ( 2 m / \alpha ) } \leq \frac { \alpha } { m } .\tag{8}
$$

**Moreover, Equation (7) and the union bound yield the following:**

$$
\begin{aligned}\sum_{\xi \in \Xi_{q,\epsilon}} \gamma_{\xi} &= \Pr(\tilde{\xi} \in \Xi_{q,\epsilon}) \\&= \Pr(\bigcap_{a \in \mathcal{A}} \left| \tilde{t}_a^k - t_a^k \right| \leq \frac{\epsilon}{2}) \\&\geq 1 - \sum_{a \in \mathcal{A}} \Pr(\left| \tilde{t}_a^k - t_a^k \right| \geq \frac{\epsilon}{2}) \\&\geq 1 - \alpha.\end{aligned}
$$

**(By Equation (8))**

Let $\bar { \xi }$ be a d-dimensional vector defined as $\bar { \alpha } _ { \theta } : = \textstyle \sum _ { \xi \in \Xi _ { q } \setminus \Xi _ { q , \epsilon } } \gamma _ { \xi } \xi _ { \theta }$ **. By definition and for the previous result we have:** $\begin{array} { r } { \sum _ { \theta \in \Theta } \bar { \xi } _ { \theta } \leq \alpha } \end{array}$ **. Finally, we can show:**

$$
\begin{aligned} { \sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } } & { { } \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { * } ( b _ { \xi , \pi ^ { \prime } } ^ { k , \epsilon } ) - \pi ^ { \prime } ( \xi , b _ { \xi , \pi ^ { \prime } } ^ { k , \epsilon } ) } \\ { } & { { } \geq \sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \sum _ { \theta \in \xi } \xi _ { \theta } u _ { \theta } ^ { * } ( b _ { \xi , \pi } ^ { k , \epsilon } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k , \epsilon } ) } \\ { } & { { } \geq \sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \sum _ { \theta \in \xi } \xi _ { \theta } u _ { \theta } ^ { * } ( b _ { \xi , \pi } ^ { k , \epsilon } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k , \epsilon } ) } \\ { } & { { } \geq \sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \sum _ { \xi \in \xi } \xi _ { \theta } u _ { \theta } ^ { * } ( b _ { \xi ^ { * } , \pi } ^ { k , \epsilon } ) - \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ { k , \epsilon } ) } & { ( \mathcal { B } _ { \xi ^ { * } , \pi } ^ { k } \subseteq \mathcal { B } _ { \xi , \pi } ^ { k , \epsilon } \operatorname { f o r } \operatorname { e a c h } \xi \in \Xi _ { q , \epsilon } ) } \\ { } & { { } = \sum _ { \theta \in \Theta } ( u _ { \theta } ^ { * } ( b _ { \xi ^ { * } , \pi } ^ { k , \epsilon } ) - \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ { k , \epsilon } ) ) ( \sum _ { \xi \in \Xi _ { q , \pi } } \gamma _ { \xi } \xi _ { \theta } ) } \\ { } & { { } = \sum _ { \theta \in \Theta } ( u _ { \theta } ^ { * } ( b _ { \xi ^ { * } , \pi } ^ { k , \epsilon } ) - \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ { k , \epsilon } ) ) ( \sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \xi _ { \theta } - \bar { \xi } _ { \theta } ) } & { ( \operatorname { B y d e f i n i o n } \operatorname { o f } \bar { \alpha } ) } \\ { } & { { } = \sum _ { \theta \in \Theta } ( \xi _ { \theta } u _ { \theta } ^ { * } ( b _ { \xi ^ { * } , \pi } ^ { k , \epsilon } ) - \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ \end{aligned}
$$

Finally, by definition of $\left( \gamma , \right.$ we have that, for each $\theta \in \Theta$

$$
\sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \xi _ { \theta } = \xi _ { \theta } ^ { * } .
$$

**This concludes the proof.**

□

**Lemma 7.** Restricted to instances where the buyer has limited liability and the number of buyer’s actions m is fixed, there exists a polynomial-time algorithm that, given a posterior $\xi \in \Delta _ { \Theta }$ as input, computes the payments $\pi ( \xi , a )   f _ {  } { o r }$ $a \in \mathcal { A }$ of a payment function $\pi : \Delta _ { \Theta } \times \mathcal { A } \rightarrow \mathbb { R } _ { + }$ optimal in $\xi .$

Proof. Given a posterior $\xi   \in   \Delta _ { \Theta }$ and a tuple $a   \in   \mathcal { A } ^ { | \mathcal { K } | }$ we let $\Pi _ { a }   \subseteq   \mathbb { R } _ { + } ^ { m }$ **be the set of payment functions π such** that for each $k \in \mathcal { K }$ it holds $a _ { k } \in \mathcal { B } _ { \xi , \pi } ^ { k } .$ **. Given an** $a \in \mathcal { A } ^ { | \mathcal { K } | }$ **, the problem of computing an optimal payment function restricted to payment functions in** $\Pi _ { a } ^ { \phantom { a } ^ { \dagger } }$ **can be formulated as follows:**

$$
\begin{aligned} { \operatorname* { m i n } _ { \pi } } & { { } \sum _ { k \in \mathcal { K } } \lambda _ { k } \pi ( \xi , a _ { k } ) \quad \operatorname { s . t . } } \\ { } & { { } \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a _ { k } ) + \pi ( \xi , a _ { k } ) \geq \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a ^ { \prime } ) + \pi ( \xi , a ^ { \prime } ) \quad \forall a ^ { \prime } \in \mathcal { A } , k \in \mathcal { K } } \\ { } & { { } \pi ( \xi , a ^ { \prime } ) \geq 0 \quad \forall a ^ { \prime } \in \mathcal { A } \thinspace . } \\ \end{aligned}
$$

We observe that, for each tuple $a \in \mathcal { A } ^ { | \mathcal { K } | }$ , the vertexes of the regions $\Pi _ { a } \subseteq \mathbb { R } _ { + } ^ { m }$ **are identified by m of the common** $O ( n m ^ { 2 } + m )$ **constraints:**

$$
\begin{aligned} { } & { { } \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a ^ { \prime } ) + \pi ( \xi , a ^ { \prime } ) \geq \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a ^ { \prime \prime } ) + \pi ( \xi , a ^ { \prime \prime } )  \forall a ^ { \prime } \neq a ^ { \prime \prime } \in \mathcal { A } ,  \forall k \in \mathcal { K } } \\ { } & { { }  \pi (  , \xi , a ^ { \prime } ) \geq 0 \quad \forall a ^ { \prime } \in \mathcal { A } . } \\ \end{aligned}
$$

Hence, the total number of vertexes defining all the regions $\Pi _ { a } ,   a \in \mathcal { A } ^ { | \mathcal { K } | }$ , is at most ${ \binom { n m ^ { 2 } + m } { m } } = O ( ( n m ^ { 2 } + m ) ^ { m } )$ Finally, since the objective function is linear in $\Pi _ { a }$ for each tuple $a \in \mathcal { A } ^ { | \mathcal { K } | }$ , given the optimal tuple of induced actions $a ^ { * } \in \dot { \mathcal { A } } ^ { | \mathcal { K } | }$ the optimum is attained in one of the vertexes of $\Pi _ { a ^ { * } }$ **.** Moreover, there are overall $\textstyle \big | \bigcup _ { a \in \mathcal { A } ^ { | \mathcal { K } | } } V ( \Pi _ { a } ) \big | =$ $O ( ( k m ^ { 2 } + m ) ^ { m } )$ **vertexes, where** $V ( \cdot )$ **denotes the set of vertexes of the polytope. Hence, when m is fixed, it is** possible to enumerate in polynomial time over all the vertexes in $\textstyle \bigcup _ { a \in \mathcal { A } ^ { | \mathcal { K } | } } \vec { V } ( \vec { \Pi } _ { a } )$ **and compute the optimal payment function.** □

**Theorem 6.** Restricted to instances where the buyer has limited liability and the number of buyer’s actions m is fixed, the problem of computing a seller-optimal protocol without menus admits a PTAS.

Proof. Given two arbitrary constants $\alpha , \epsilon > 0$ we let $( \gamma , \pi )$ be an optimal protocol. We show that an $( \alpha   +   2 \sqrt { \epsilon } )$ **-optimal** protocol $( \gamma ^ { * } , \pi ^ { * } )$ can be computed in polynomial time. As a first step we define a signaling scheme $\gamma ^ { * }$ **supported in** $\dot { \Xi } _ { q }$ **as follows:**

$$
\gamma _ { \tilde { \xi } } ^ { * } = \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \gamma _ { \tilde { \xi } } ^ { \xi } \quad \forall \tilde { \xi } \in \Xi _ { q } ,
$$

where $\gamma ^ { \xi } \in \Delta _ { \Xi _ { q } }$ is the signaling scheme satisfying Lemma 6 with $\begin{array} { r } { q = \frac { 2 \log ( 2 m / \alpha ) } { \epsilon ^ { 2 } } } \end{array}$ . First we observe that $\gamma ^ { * } \in \Delta _ { \Xi _ { q } }$ **satisfies the consistency constraints, indeed we have:**

$$
\sum _ { \tilde { \xi } \in \Xi _ { q } } \gamma _ { \tilde { \xi } } ^ { * } \tilde { \xi } _ { \theta } = \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \sum _ { \tilde { \xi } \in \Xi _ { q } } \gamma _ { \tilde { \xi } } ^ { \xi } \tilde { \xi } _ { \theta } = \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \xi _ { \theta } = \mu _ { \theta } \forall \theta \in \Theta .
$$

Moreover, let $\pi ^ { * } : \Delta _ { \Theta } \times \mathcal { A }   \to   \mathbb { R } _ { + }$ **be the optimal payment function in each** $\tilde { \xi }   \in   \Xi _ { q } .$ **. We show that the protocol** $( \gamma ^ { * } , \pi ^ { * } , 0 )$ is $( \alpha + 2 \sqrt { \epsilon } )$ -optimal. Let $\pi ^ { \prime \prime } : \widetilde { \Delta _ { \Theta } \times \mathcal { A } } \to \widetilde { \mathbb { R } _ { + } }$ **be the optimal payment function in each** $\xi \in \Xi _ { q }$ **when the buyer is playing an ǫ-best response,** $i . e .$

$$
\pi ^ { \prime \prime } ( \xi , \cdot ) \in \operatorname { a r g } \operatorname* { m a x } _ { \tilde { \pi } ( \xi , \cdot ) } \sum _ { k \in \mathcal { K } } \lambda _ { k } [ \sum _ { \theta } \xi _ { \theta } u _ { \theta } ^ { s } ( b _ { \xi , \tilde { \pi } } ^ { k , \epsilon } ) - \tilde { \pi } ( \xi ) ] .
$$

Moreover, let $\pi ^ { \prime } : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ be the payment function such that $\begin{array} { r } { \pi ^ { \prime } ( \xi , a ) = ( 1 - \sqrt { \epsilon } ) \pi ^ { \prime \prime } ( \xi , a )   +   \sqrt { \epsilon } \sum _ { \theta \in \theta } \xi _ { \theta } u _ { \theta } ^ { s } ( a ) } \end{array}$ **for each ξ and A. Then, we have:**

$$
\begin{aligned} { } & { { } \sum _ { \xi \in \Xi _ { \eta } } \gamma _ { \xi } ^ { * } \Big ( \sum _ { \theta \in \Theta } \tilde { \xi } \eta u _ { \theta } ^ { \xi } ( b _ { \xi , \pi ^ { * } } ^ { k } ) - \pi ^ { * } ( \tilde { \xi } , b _ { \xi , \pi ^ { * } } ^ { k } ) \Big ) } \\ { } & { { } \quad \geq \sum _ { \xi \in \Xi _ { \eta } } \gamma _ { \xi } ^ { * } \Big ( \sum _ { \theta \in \Theta } \tilde { \xi } \theta u _ { \theta } ^ { \xi } ( b _ { \xi , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( \tilde { \xi } , b _ { \xi , \pi ^ { \prime } } ^ { k } ) \Big ) } & { } & { { } \quad { ( \operatorname { O p i m a l i t y } o f ~ \pi ^ * ) } } \\ { } & { { } \quad \geq \sum _ { \xi \in \Xi _ { \eta } } \gamma _ { \xi } ^ { * } \Big ( \sum _ { \theta \in \Theta } \tilde { \xi } \eta u _ { \theta } ^ { \xi } ( b _ { \xi , \pi ^ { \prime \prime } } ^ { k , \epsilon } ) - \pi ^ { \prime \prime } ( \tilde { \xi } , b _ { \xi , \pi ^ { \prime \prime } } ^ { k , \epsilon } ) \Big ) - 2 \sqrt { \epsilon } } & { } & { { } \quad { ( \operatorname { B y } \operatorname { P o o p o s i o n } 3 ) } } \\ { } & { { } \quad \geq \sum _ { \xi \in \operatorname { s u p p } ( \gamma ) } \gamma _ { \xi } \Big ( \sum _ { \xi \in \Xi _ { \eta } } \gamma _ { \xi } ^ { * } \Big ( \sum _ { \theta \in \Theta } \xi \eta u _ { \theta } ^ { \xi } ( b _ { \xi , \pi ^ { \prime \prime } } ^ { k , \epsilon } ) - \pi ^ { \prime \prime } ( \tilde { \xi } , b _ { \xi , \pi ^ { \prime \prime } } ^ { k , \epsilon } ) \Big ) \Big ) - 2 \sqrt { \epsilon } } & { } & { { } \quad { ( \operatorname { B y } \operatorname { d e f i n i o n } o f ~ \gamma ^ * ) } } \\ { } & { { } \quad \geq \sum _ { \xi \in \operatorname { s u p p } ( \gamma ) } \gamma _ { \xi } \Big ( \sum _ { \theta \in \Theta } \xi \theta u _ { \theta } ^ { \xi } ( b _ { \xi , \pi } ^ { k } ) - \pi ( \xi , b _ { \xi , \pi ^ { \prime } } ^ { k , \epsilon } ) \Big ) - \alpha - 2 \sqrt { \epsilon } } & { } & { { } \quad { ( \operatorname { B y } \operatorname { L e m m a } 6 ) } . } \\ \end{aligned}
$$

Notice that the optimal payment $\pi ^ { * } : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ **in each** $\xi \in \Xi _ { q }$ **can be computed in polynomial time employing** Lemma 7. Hence, to compute the optimal signaling scheme $\gamma ^ { * } \in \dot { \Delta _ { \Xi _ { q } } }$ **we can solve the following LP:**

$$
\sum _ { k \in \mathcal { K } } \lambda _ { k } \sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { s } ( b _ { \xi , \pi ^ { * } } ^ { k } ) - \pi ^ { * } ( \xi , b _ { \xi , \pi ^ { * } } ^ { k } ) \quad \operatorname { s . t . }
$$

$$
\sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \xi _ { \theta } = \mu _ { \theta } \quad \forall \theta \in \Theta .
$$

Note that since $| \Xi _ { q } | = O ( d ^ { q } )$ , all the payment function $\pi ^ { * } : \Xi _ { q } \times \mathcal { A } \to \mathbb { R } _ { + }$ **can be precomputed in polynomial time. Moreover, the LP has polynomially many variables and constraints and can be solved efficiently. Finally, the solution** returned by the LP is $\alpha + 2 \sqrt { \epsilon }$ **-optimal. This concludes the proof.** □

**Theorem 7.** Restricted to instances in which the buyer has limited liability, there exists an algorithm that, given any $\alpha , \epsilon   >   0$ and $\rho   \in   ( 0 , 1 / 2 ]$ as input, returns a protocol without menus achieving a seller’s expected utility greater than or equal to $\rho   \mathrm { O P T } = 2 ^ { - \Omega ( 1 / \rho ) } - ( \alpha + 2 \sqrt { \epsilon } )$ **,** where OPT is the seller’s expected utility in an optimal protocol. Moreover, the algorithm runs in time polynomial in $\mathcal { I } ^ { \log m }$ —where I is the size of the problem instance and m is the number of buyer’s actions—, and the seller’s expected utility in the returned protocol is greater than or equal to $\scriptstyle \mathrm { O P T L I N } \; - \; \left( \alpha \; + \; 2 { \sqrt { \epsilon } } \right)$ , where **OPTLIN** is the best expected utility achieved by a protocol parametrized by $\beta$ as in Corollary 2.

Proof. **The proof follows the same steps of Theorem 6. However, it relies on Theorem 4 instead of Lemma** $7$ **to compute an approximate payment function for all q-uniform posteriors.** □

**Lemma 8.** Given any $\alpha > 0 ,$ , a posterior $\xi ^ { * } \in \Delta _ { \Theta }$ , and a payment function $\pi : \Delta _ { \Theta } \times \mathcal { A } \rightarrow \mathbb { R } _ { + }$ that is optimal in every posterior $\xi \in \Xi _ { q }$ with $q = \lceil 9 d / \alpha ^ { 2 } \rceil$ , there exists a signaling scheme $\gamma \in \Delta _ { \Xi _ { q } }$

$$
\sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \left[ \sum _ { \theta \in \Theta } \xi _ { \theta } \: u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k } ) \right] \geq \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi } ^ { k } ) - \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ { k } ) - \alpha ,
$$

for every receiver’s type $k \in \mathcal { K } .$ . Furthermore, the signaling scheme $\gamma$ satisfies:

$$
\sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi }   \xi _ { \theta } = \xi _ { \theta } ^ { * } \quad \forall \theta \in \Theta .
$$

Proof. We define a payment function $\pi ^ { \prime } : \Delta _ { \Theta } \mathop { \times } \mathcal { A } \to \mathbb { R } _ { + }$ as follows: $\pi ^ { \prime } ( \xi , a ) = \pi ( \xi ^ { * } , a )$ for each $a \in \mathcal { A }$ and $\xi \in \Delta _ { \Theta }$ **Furthermore, we define:**

$$
I _ { \alpha } ( \xi ^ { * } ) = \left\{ \xi \in \Delta _ { \Theta } : \| \xi - \xi ^ { * } \| _ { \infty } \leq \frac { \alpha ^ { 2 } } { 1 8 d } \right\} ,
$$

as the neighborhood of the given posterior $\xi ^ { * } \in \Delta _ { \Theta }$ and $\Xi ( \xi ^ { * } ) = I _ { \epsilon } ( \xi ^ { * } ) \cap \Xi _ { q }$ **its intersection with the set** $\Xi _ { q }$ **. Notice** that if $\begin{array} { r } { q \geq \frac { 1 8 d } { \alpha ^ { 2 } } } \end{array}$ , it holds $\xi ^ { * } \in \mathsf { c o } ( \Xi ( \xi ^ { * } ) )$ **).** 14

We show that for each $\xi \in I _ { \alpha } ( \xi ^ { * } )$ , it holds $b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } \in \mathcal { B } _ { \xi , \pi ^ { \prime } } ^ { k , \epsilon }$ , where $\epsilon : = \alpha ^ { 2 } / 9$ **. As a first step, by Hölder’s inequality we have that**

$$
\sum _ { \theta \in \Theta } | ( \xi _ { \theta } - \xi _ { \theta } ^ { * } ) u _ { \theta } ^ { s } ( a ) | \leq d | | \xi - \xi ^ { * } | | _ { \infty } = \epsilon / 2 \quad \forall a \in \mathcal { A } ,
$$

**Moreover, by the definition of best response and the previous inequality, we have that:**

$$
\begin{aligned} { \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) + \pi ^ { \prime } ( \xi , b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } u _ { \theta } ^ { k } ( b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) + \pi ^ { \prime } ( \xi ^ { * } , b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - \epsilon / 2 } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } u _ { \theta } ^ { k } ( b _ { \xi , \pi ^ { \prime } } ^ { k } ) + \pi ^ { \prime } ( \xi ^ { * } , b _ { \xi , \pi ^ { \prime } } ^ { k } ) - \epsilon / 2 } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( b _ { \xi , \pi ^ { \prime } } ^ { k } ) + \pi ^ { \prime } ( \xi , b _ { \xi , \pi ^ { \prime } } ^ { k } ) - \epsilon } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k } ( a ^ { \prime } ) + \pi ^ { \prime } ( \xi , a ^ { \prime } ) - \epsilon , } \\ \end{aligned}
$$

for each $a ^ { \prime } \in { \mathcal { A } } .$ This shows that $b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } \in \mathcal { B } _ { \xi , \pi ^ { \prime } } ^ { k , \epsilon }$

Let $\pi ^ { * } : \Delta _ { \Theta } \times \mathcal { A } \to \mathbb { R } _ { + }$ **be the payment function prescribed by Proposition 3. Then, we have that:**

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">14<sub>Given</sub> a finite set A we denote with $\operatorname { c o } ( A )$ the set containing all the convex combination of elements in A.</span></small>

$$
\begin{aligned} { \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k } ) } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { s } ( b _ { \xi , \pi ^ { * } } ^ { k } ) - \pi ^ { * } ( \xi , b _ { \xi , \pi ^ { * } } ^ { k } ) } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { s } ( b _ { \xi , \pi ^ { \prime } } ^ { k , \epsilon } ) - \pi ^ { \prime } ( \xi , b _ { \xi , \pi ^ { \prime } } ^ { k , \epsilon } ) - 2 \sqrt { \epsilon } } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( \xi , b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - 2 \sqrt { \epsilon } } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s } u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( \xi ^ { * } , b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - 2 \sqrt { \epsilon } - \epsilon } \\ { } & { { } = \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s } u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( \xi ^ { * } , b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - 3 \sqrt { \epsilon } } \\ { } & { { } = \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s } u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi } ^ { k } ) - \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ { k } ) - 3 \sqrt { \epsilon } . } \\ \end{aligned}\tag{Optimality of π′}
$$

**(Optimality of π′**)

**(By Proposition 3)**

This shows that the expected seller’s utility decreases of at most $3 \sqrt { \epsilon }$ **when we consider sufficiently close posteriors.** Hence, by Caratheodory’s theorem we can decompose $\xi ^ { * }$ **as follows:**

$$
\sum _ { \xi ^ { \prime } \in \Xi ( \xi ) } \gamma _ { \xi ^ { \prime } } ^ { \xi ^ { * } } \xi _ { \theta } ^ { \prime } = \xi _ { \theta } ^ { * } \quad \forall \theta \in \Theta .
$$

with $\gamma ^ { \xi ^ { * } }   \in   \Delta _ { \Xi ( \xi ^ { * } ) }$ , where we recall that $\xi ^ { * }   \in   \mathrm { c o } ( \Xi ( \xi ^ { * } ) )$ **. We show now that such a decomposition decreases the expected seller’s utility only by the desired amount. Formally, we have that:**

$$
\begin{aligned} { \sum _ { \xi ^ { \prime } \in \Xi ( \xi ) } \gamma _ { \xi ^ { \prime } } ^ { \xi ^ { * } } \Big ( \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { \prime } u _ { \theta } ^ { s } ( b _ { \xi ^ { \prime } , \pi } ^ { k } ) + \pi ( \xi ^ { \prime } , b _ { \xi ^ { \prime } , \pi } ^ { k } ) \Big ) } & { { } \geq \sum _ { \xi ^ { \prime } \in \Xi ( \xi ) } \gamma _ { \xi ^ { \prime } } ^ { \xi ^ { * } } \Big ( \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi } ^ { k } ) + \pi ( \xi , b _ { \xi ^ { * } , \pi } ^ { k } ) - 3 \sqrt { \epsilon } \Big ) } \\ { } & { { } = \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { * } u _ { \theta } ^ { s } ( b _ { \xi ^ { * } , \pi } ^ { k } ) + \pi ( \xi ^ { * } , b _ { \xi ^ { * } , \pi } ^ { k } ) - 3 \sqrt { \epsilon } . } \\ \end{aligned}
$$

Since $3 { \sqrt { \epsilon } } \leq \alpha ,$ **this concludes the proof.**

**Theorem 8.** Restricted to instances in which the buyer has limited liability and the number of states of nature d is fixed, there exists an algorithm that, given $\alpha > 0$ and $\rho \in ( 0 , 1 / 2 ]$ as input, returns in polynomial time a protocol without menus achieving a seller’s expected utility greater than or equal to $\rho   \mathrm { O P T } - 2 ^ { - \Omega ( 1 / \rho ) } - \alpha ,$ **,** where OPT is the seller’s expected utility in an optimal protocol. Moreover, the seller’s expected utility in the returned protocol is greater than or equal to ρ OPTLIN $\stackrel { \tau } { - } 2 ^ { - \Omega ( \stackrel { \star } { 1 } / \rho ) } - \alpha$ where **OPTLIN** is the best expected utility achieved by a protocol parametrized by $\beta$ as in Corollary 2.

Proof. **Given a constant** $\alpha > 0$ **we let** $( \gamma , \pi )$ **be an optimal protocol. As a first step, we show that there exists a protocol** $( \gamma ^ { * } , \pi ^ { * } )$ achieving a seller’s expected utility of at least $\mathsf { A P X } \geq \rho \mathsf { O P T }   -   2 ^ { - \Omega ( 1 / \rho ) }   -   \alpha ,$ **, where** OPT **is the utility achieved** with $( \dot { \gamma } , \pi )$ . Moreover, the payment function $\pi ^ { * }$ is a linear function with parameter $\beta \in \{ 1 - 2 ^ { - i } \} _ { i \in \{ i , \ldots , \lfloor \rho / 2 \rfloor \} }$ **. We** define a signaling scheme $\gamma ^ { * }$ supported in $\Xi _ { q }$ **as follows:**

$$
\gamma _ { \tilde { \xi } } ^ { * } = \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \gamma _ { \tilde { \xi } } ^ { \xi } \quad \forall \tilde { \xi } \in \Xi _ { q } ,
$$

where $\gamma ^ { \xi } \in \Delta _ { \Xi _ { q } }$ is the signaling scheme satisfying Lemma 6 with $\begin{array} { r } { q = \frac { 1 8 d } { \alpha ^ { 2 } } } \end{array}$ . First we observe that $\gamma ^ { * } \in \Delta _ { \Xi _ { q } }$ **satisfies the consistency constraints, indeed we have:**

$$
\sum _ { \tilde { \xi } \in \Xi _ { q } } \gamma _ { \tilde { \xi } } ^ { * } \tilde { \xi } _ { \theta } = \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \sum _ { \tilde { \xi } \in \Xi _ { q } } \gamma _ { \tilde { \xi } } ^ { \xi } \tilde { \xi } _ { \theta } = \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \xi _ { \theta } = \mu _ { \theta } \forall \theta \in \Theta .
$$

Moreover, we can define as $\pi ^ { * }   :   \Delta _ { \Theta }   \times   \mathcal { A }   \to   \mathbb { R } _ { + }$ **as the payment function computed (in polynomial time) with Corollary 2 in each q-uniform posterior.**

Let $\pi ^ { \prime }$ be the optimal payment function. We show that the protocol $( \gamma ^ { * } , \pi ^ { * } )$ **achieves the desired approximation. Formally:**

$$
\sum _ { \tilde { \xi } \in \Xi _ { q } } \gamma _ { \tilde { \xi } } ^ { * } \Big ( \sum _ { \theta \in \Theta } \tilde { \xi } _ { \theta } u _ { \theta } ^ { s } ( b _ { \tilde { \xi } , \pi ^ { * } } ^ { k } ) - \pi ^ { * } ( \tilde { \xi } , b _ { \tilde { \xi } , \pi ^ { * } } ^ { k } ) \Big )
$$

$$
\begin{aligned} { } & { { } \geq \rho \left( \sum _ { \tilde { \xi } \in \Xi _ { q } } \gamma _ { \tilde { \xi } } ^ { * } \Big ( \sum _ { \theta \in \Theta } \tilde { \xi } _ { \theta } u _ { \theta } ^ { s } ( b _ { \tilde { \xi } , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( \tilde { \xi } , b _ { \tilde { \xi } , \pi ^ { \prime } } ^ { k } ) \Big ) \right) - 2 ^ { \Omega ( 1 / \rho ) } } & { \operatorname { ( C o r o l l a r y ~ 2 ) } } \\ { } & { { } = \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \Big ( \sum _ { \tilde { \xi } \in \Xi _ { q } } \gamma _ { \tilde { \xi } } ^ { \xi } \Big ( \sum _ { \theta \in \Theta } \tilde { \xi } _ { \theta } u _ { \theta } ^ { s } ( b _ { \tilde { \xi } , \pi } ^ { k , \epsilon } ) - \pi ( \tilde { \xi } , b _ { \tilde { \xi } , \pi } ^ { k , \epsilon } ) \Big ) \Big ) } & { \operatorname { ( B y ~ d e f i n i o n ~ o f ~ \gamma ^ * ) } } \\ { } & { { } \geq \sum _ { \xi \in \mathsf { s u p p } ( \gamma ) } \gamma _ { \xi } \Big ( \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { s } ( b _ { \xi , \pi } ^ { k } ) - \pi ( \xi , b _ { \xi , \pi } ^ { k } ) \Big ) - \alpha } & { \operatorname { ( B y ~ L e m m a ~ 8 ) } . } \\ \end{aligned}
$$

This implies that since $( \gamma ^ { * } , \pi ^ { * } )$ is feasible for the following LP, it has value at least $\rho \mathrm { O P T } - 2 ^ { \Omega ( 1 / \rho ) } - \alpha .$

$$
\begin{aligned} { \operatorname* { m a x } _ { \gamma \geq 0 } } & { { } \sum _ { k \in \mathcal { K } } \lambda _ { k } \sum _ { \xi \in \Xi _ { q } } \gamma _ { \xi } \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { s } ( b _ { \xi , \pi ^ { * } } ^ { k } ) - \pi ^ { * } ( \xi , b _ { \xi , \pi ^ { * } } ^ { k } ) \quad \operatorname { s . t . } } \\ { } & { { } \sum _ { \xi \in \operatorname { s u p p } ( \gamma ) } \gamma _ { \xi } \xi _ { \theta } = \mu _ { \theta } \quad \forall \theta \in \Theta . } \\ \end{aligned}
$$

Hence, to find the desired approximation it is sufficient to compute $\pi ^ { * }$ **in each q-uniform posterior and solve the LP.** Note that since $| \Xi _ { q } | = O ( q ^ { \hat { d } } )$ , the computation of the payment function $\pi ^ { * } : \widetilde { \Delta _ { \Theta } \times \mathcal { A } } \to \widetilde { \mathbb { R } _ { + } }$ **and the computation of** the previous LP require polynomial time for each fixed α $\iota > 0$

Finally, to prove the second part of the statement it is sufficient to notice that $\pi ^ { * }$ **is optimal with respect to the desired set of linear payment functions.** □

## D Proofs Omitted from Section 6

**Theorem 10.** The problem of computing a seller-optimal protocol without menus is APX-hard, even when the number of buyer’s actions m is fixed.

Proof. **We introduce a reduction from LINEQ-** $\mathbf { \cdot M A } ( 1 - \zeta , \delta )$ **to the design of the optimal protocol, showing that for ζ and δ small enough, the following holds:**

• Completeness**: If an instance of** $\mathrm{LINEQ-MA}(1-\zeta,\delta)$ **admits a** $1 - \zeta$ **fraction of satisfiable equations when** variables are restricted to lie in the hypercube $\{ \hat { 0 } , 1 \} ^ { n _ { \mathrm { v a r } } }$ **, then there exists a protocol that provides to the seller’s expected utility at least of η, where η will be defined in the following;**

• Soundness**: If at most a δ fraction of the equations can be satisfied, then every protocol provides to the seller’s expected utility at most** $\eta - c ,$ **where c is a** constant **defined in the following.**

In the rest of the proof, given a vector of variables $\mathbf { x } \in \mathbb { Q } ^ { n _ { \mathrm { v a r } } }$ , for $i \in [ n _ { \mathrm { v a r } } ]$ , we denote with $x _ { i }$ the component corresponding to the i-th variable. Similarly, for $j   \in   [ n _ { \mathrm { e q } } ] ,   c _ { j }$ **i**s the j-th component of the vector c, whereas, for $i \in \bar { [ n _ { \mathrm { v a r } } ] }$ and $j \in [ n _ { \mathrm { e q } } ]$ , the (j, i)-entry of A is denoted by $A _ { j i }$

**Reduction** As a preliminary step, we normalize the coefficients by letting $\begin{array} { r } { \bar { \mathbf { A } } : = \frac { 1 } { \tau } \mathbf { A } } \end{array}$ and $\begin{array} { r } { \bar { \bf c } : = \frac { 1 } { \tau ^ { 2 } } { \bf c } } \end{array}$ **, where we let** $\tau : = 2 M \operatorname* { m a x } \left\{ \operatorname { m a x } _ { i \in [ n _ { \mathsf { v a r } } ] , j \in [ n _ { \mathsf { v q } } ] } \; A _ { j i } , \operatorname { m a x } _ { j \in [ n _ { \mathsf { v q } } ] } \; c _ { j } , n _ { \mathsf { v a r } } ^ { 2 } \right\}$ and M will be defined in the following. It is easy to see  	that the normalization preserves the number of satisfiable equations. Formally, the number of satisfied equations of $\mathbf { A } \mathbf { x } = \mathbf { c }$ is equal to the number of satisfied equations of $\bar { \mathbf { A } } \bar { \mathbf { x } } = \bar { \mathbf { c } }$ , where $\begin{array} { r } { \bar { \bf x } = \frac { 1 } { \tau } { \bf x } } \end{array}$ . For every **var**iable $i   \in   [ n _ { \mathrm { v a r } } ]$ , we define a state of nature $\theta _ { i } \in \Theta$ . Moreover, we introduce three additional states $\acute { \theta } _ { 0 } , \theta _ { 1 } , \theta _ { 2 } \in \acute { \Theta }$ The prior distribution $\mu   \in   \mathrm { i n t } ( \Delta _ { \Theta } )$ is defined in such a way **that** $\begin{array} { r } { \mu _ { \theta _ { i } } \; = \; \frac { 1 } { 2 n _ { \mathrm { v a r } } ^ { 2 } } } \end{array}$ **f**or every $i \; \in \; [ n _ { \mathrm { v a r } } ]$ , while $\begin{array} { r } { \mu _ { \theta _ { 0 } } \; = \; \frac { n _ { \mathrm { v a r } } - \bar { 1 } } { 2 n _ { \mathrm { v a r } } } , \; \mu _ { \theta _ { 1 } } \; = \; \frac { 1 } { 4 } } \end{array}$ **, and** $\mu _ { \theta _ { 2 } }   =   \textstyle { \frac { 1 } { 4 } }$ (notice that $\textstyle \sum _ { \theta \in \Theta } \mu _ { \theta }   =   1 )$ . We define four buyer’s types $k _ { j } ^ { 1 } , k _ { j } ^ { 2 } , k _ { j } ^ { 3 } , k _ { j } ^ { 4 }   \in   \mathcal { K }$ for each equation $j   \in   [ n _ { \mathrm { e q } } ] ,$ **P**where the probability of observing each buyer’s type is $\frac { 1 } { 8 n _ { \tt e q } }$ . Moreover, we define an additional type $k ^ { \star }$ . All the types $k \in \mathcal { K }$ have budget $b _ { k }   =   \nu / 2 ,$ **,** where ν will be defined in the following. The buyer has 9 actions available, namely $\mathcal { A } { : = } \{ a _ { 0 } , a _ { 1 } , a _ { 2 } , a _ { 3 } , a _ { 4 } , a _ { 5 } , a _ { 6 } , a _ { 7 } , a _ { 8 } \}$ **Then, we define the utilities of the players, where the utility is 0 when not** specified. For each $k _ { j } ^ { 1 } , j \in [ n _ { \mathrm { e q } } ]$ **, the utilities are:**

$$
\bullet \; u _ { \theta _ { i } } ^ { k _ { j } ^ { 1 } } ( a _ { 0 } ) = { \textstyle \frac { 1 } { 2 } } \; \mathsf { f o r \: e a c h } \; i \in [ n _ { \operatorname { v a r } } ] ,
$$

$$
\begin{aligned} { \bullet u _ { \theta _ { i } } ^ { k _ { j } ^ { 1 } } ( a _ { 1 } ) } & { { } = \textstyle \frac { 1 } { 2 } - \bar { A } _ { j i } + \bar { c } _ { j } \; \mathsf { f o r \: e a c h } \; i \in [ n _ { \mathsf { v a r } } ] , } \\ { \bullet u _ { \theta _ { i } } ^ { k _ { j } ^ { 1 } } ( a _ { 2 } ) } & { { } = \textstyle \frac { 1 } { 2 } + \bar { A } _ { j i } - \bar { c } _ { j } \; \mathsf { f o r \: e a c h } \; i \in [ n _ { \mathsf { v a r } } ] , } \\ { \bullet u _ { \theta _ { 0 } } ^ { k _ { j } ^ { 1 } } ( a _ { 0 } ) } & { { } = \textstyle \frac { 1 } { 2 } , } \\ { \bullet u _ { \theta _ { 0 } } ^ { k _ { j } ^ { 1 } } ( a _ { 1 } ) } & { { } = \textstyle \frac { 1 } { 2 } + \bar { c } _ { j } , } \\ { \bullet u _ { \theta _ { 0 } } ^ { k _ { j } ^ { 1 } } ( a _ { 2 } ) } & { { } = \textstyle \frac { 1 } { 2 } - \bar { c } _ { j } . } \\ { \bullet u _ { \theta _ { 1 } } ^ { k _ { j } ^ { 1 } } ( a _ { 2 } ) } & { { } = \textstyle \frac { 1 } { 2 } - \bar { c } _ { j } . } \\ { \bullet u _ { \theta _ { 1 } } ^ { k _ { j } ^ { 1 } } ( a _ { 3 } ) } & { { } = \textstyle \frac { 1 } { 2 } + 2 \nu , } \\ \end{aligned}
$$

For each $k _ { j } ^ { 2 } , j \in [ n _ { \mathrm { e q } } ]$ **, the utilities are:**

$$
\begin{aligned} { \bullet \; u _ { \theta _ { i } } ^ { k _ { j } ^ { 2 } } ( a _ { 0 } ) } & { { } = \textstyle \frac { 1 } { 2 } - \bar { A } _ { j i } + \bar { c } _ { j } \; \mathsf { f o r \: e a c h } \; i \in [ n _ { \operatorname { v a r } } ] , } \\ { \bullet \; u _ { \theta _ { i } } ^ { k _ { j } ^ { 2 } } ( a _ { 7 } ) } & { { } = \textstyle \frac { 1 } { 2 } \; \mathsf { f o r \: e a c h } \; i \in [ n _ { \operatorname { v a r } } ] } \\ { \bullet \; u _ { \theta _ { 0 } } ^ { k _ { j } ^ { 2 } } ( a _ { 0 } ) } & { { } = \textstyle \frac { 1 } { 2 } + \bar { c } _ { j } , } \\ { \bullet \; u _ { \theta _ { 1 } } ^ { k _ { j } ^ { 2 } } ( a _ { 3 } ) } & { { } = \textstyle \frac { 1 } { 2 } + 2 \nu , } \\ \end{aligned}
$$

For each type $k _ { j } ^ { 3 } , j \in [ n _ { \mathrm { e q } } ]$ **the utilities are:**

$$
\begin{aligned} { \bullet u _ { \theta _ { i } } ^ { k _ { j } ^ { 3 } } ( a _ { 0 } ) } & { { } = \textstyle \frac { 1 } { 2 } + \bar { A } _ { j i } - \bar { c } _ { j } \; \mathsf { f o r \: e a c h } \; i \in [ n _ { \operatorname { v a r } } ] , } \\ { \bullet u _ { \theta _ { i } } ^ { k _ { j } ^ { 3 } } ( a _ { 7 } ) } & { { } = \textstyle \frac { 1 } { 2 } \; \mathsf { f o r \: e a c h } \; i \in [ n _ { \operatorname { v a r } } ] } \\ { \bullet u _ { \theta _ { 0 } } ^ { k _ { j } ^ { 3 } } ( a _ { 1 } ) } & { { } = \textstyle \frac { 1 } { 2 } - \bar { c } _ { j } , } \\ { \bullet u _ { \theta _ { 1 } } ^ { k _ { j } ^ { 3 } } ( a _ { 3 } ) } & { { } = \textstyle \frac { 1 } { 2 } + 2 \nu , } \\ \end{aligned}
$$

For each type $k _ { j } ^ { 4 } , j \in [ n _ { \mathrm { e q } } ]$ the utilities are equivalent to the one of type $k _ { j } ^ { 1 }$ **but with the following differences:**

$$
\begin{array} { r } { \bullet \quad u _ { \theta } ^ { k _ { j } } ( a _ { 5 } ) = \frac { 1 } { 2 } \quad \mathrm { f o r \quad e a c h } \quad \theta \in \Theta , } \end{array}
$$

$$
\begin{array} { r } { \bullet \; u _ { \theta _ { i } } ^ { k _ { j } } ( a _ { 7 } ) = \frac { 1 } { 2 } \; \mathrm { f o r \; e a c h } \; i \in [ n _ { \mathrm { v a r } } ] , } \end{array}
$$

Finally, the utilities of type $k ^ { \star }$ **are:**

$$
\begin{aligned} &\bullet \; u_{\theta_{1}}^{k^{\star}}(a_{6}) = 1, \quad\\ &\bullet \; u_{\theta}^{k^{\star}}(a_{1}) = 1 \;  for each  \; \theta \in \Theta.\\ \end{aligned}
$$

Moreover, we let $\begin{array} { r } { u _ { \theta } ^ { k } ( a _ { 8 } ) = \frac { 1 } { 2 } } \end{array}$ for every $k \in K$ **and** $\theta \in \Theta$ **. Finally, the utility of the seller is:**

${ \begin{array} { r } { \bullet \quad u _ { \theta } ^ { \mathsf { s } } ( a _ { 6 } ) = { \frac { 1 } { 4 } } \quad { \mathrm { f o r } } \quad { \mathsf { e a c h } } \quad \theta \in \Theta , } \end{array} }$

$\bullet \; u _ { \theta } ^ { \mathsf { s } } ( a _ { 5 } ) = 4 \nu \; \mathsf { f o r \: e a c h } \; \theta \in \Theta ,$

$\bullet \;   u _ { \theta } ^ { \mathsf { s } } ( a _ { 0 } ) = \nu   \mathrm { f o r \: e a c h } \; \theta \in \Theta ,$

$$
\bullet \; u _ { \theta } ^ { \mathsf { s } } ( a _ { 7 } ) = 2 \nu \; \mathsf { f o r \: e a c h } \; \theta \in \Theta .
$$

**We recall that the utility is 0 when not defined explicitly.**

**Completeness.** Suppose that there exists a vector $\mathbf { \hat { x } } \in \{ 0 , 1 \} ^ { n _ { \mathrm { v a l } } }$ **such that at least a fraction** $1 - \zeta$ **of the equations in** $\mathbf { A } \hat { \mathbf { x } } = \mathbf { c }$ are satisfied. Let $X ^ { 1 } \subseteq [ n _ { \mathrm { v a r } } ]$ be the set of variables $\left[ i \in [ n _ { \mathrm { v a r } } \right]$ with $\hat { x } _ { i } = 1$ , while $X ^ { 0 } : = [ n _ { \mathrm { v a r } } ] \setminus \dot { X } ^ { 1 }$ **Given** the definition of Ā and ¯c, there exists a vector $\bar { \mathbf { x } }   \in   \{ 0 , \textstyle \frac { 1 } { \tau } \} ^ { n _ { \mathrm { v a r } } }$ such that at least a fraction $1 - \zeta$ of the equations in $\mathbf { \bar { A } } \mathbf { \bar { x } } = \mathbf { \bar { c } }$ are satisfied, and, additionally, $\begin{array} { r } { \bar { x } _ { i } = \frac { 1 } { \tau } } \end{array}$ for all the variables in $i \in X ^ { 1 }$ **,** while $\bar { x } _ { i } = 0$ whenever $i \in X ^ { 0 }$ **. Let us** consider an (indirect) signaling scheme $\phi : \Theta \rightarrow \Delta _ { \mathcal { S } }$ where the set of signals is $\mathcal { S } : = \{ s _ { 1 } , s _ { 2 } , s _ { 3 } \}$ . Let $\begin{array} { r } { q : = \frac { n _ { \mathrm { v a r } } ( n _ { \mathrm { v a r } } - 1 ) } { \tau - | X ^ { 1 } | } } \end{array}$ For each $i   \in   [ n _ { \mathrm { v a r } } ]$ **, let** $\phi _ { \theta _ { i } } ( s _ { 1 } )   =   q$ and $\phi _ { \theta _ { i } } ( s _ { 2 } ) = 1 - q { \mathrm { ~ i f ~ } } i \in X ^ { 1 }$ , while $\phi _ { \theta _ { i } } ( s _ { 2 } )   =   1$ otherwise. Moreover, let $\phi _ { \theta _ { 0 } } ( s _ { 1 } ) = 1 , \: \dot { \phi } _ { \theta _ { 1 } } ( \dot { s } _ { 3 } ) = 1$ and $\phi _ { \theta _ { 2 } } ( s _ { 2 } ) = 1$ **. Then, all the other probabilities** $\phi _ { \theta } ( s )$ **are set to 0. It is easy to see that the signaling scheme is feasible. Moreover, we set the price** $p = \nu / 2$ **. Finally, we set** $\pi ( s _ { 3 } , a _ { 6 } ) = 2 \nu$ **and all the other** payments $\pi \bar { ( } s , a ) = 0$

**Now, we compute the expected seller’s utility due of each type of buyer.**

• The buyer of type $k ^ { \star }$ in the posterior $\xi ^ { s _ { 3 } }$ plays the action $a _ { 6 }$ and gets utility $\textstyle \sum _ { \theta \in \theta } \xi _ { \theta } ^ { s _ { 3 } } u _ { \theta } ^ { k ^ { \star } } ( a _ { 6 } ) + \pi ( s _ { 3 } , a _ { 6 } ) =$ $1   +   2 \nu .$ Moreover, in the other posteriors $\xi ^ { s _ { 1 } }$ and $\xi ^ { s _ { 2 } }$ Pthe seller’s utility is at least 0. Finally, the protocol is IR for the buyer since the expected utility declining the protocol is 1 while accepting it is $\begin{array} { r } { \stackrel { \cdot } { - } \pi / 2 + 1 \cdot \frac { 3 } { 4 } + ( 1 + 2 \nu ) \stackrel { \cdot } { \frac { 1 } { 4 } } = 1 } \end{array}$ **.** Hence, the expected principal utility when the buyer’s type is $k ^ { \star }$ **is** at least $\begin{array} { r } { \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \theta } \xi _ { \theta } ^ { s } u _ { \theta } ^ { k ^ { \star } } ( b _ { \xi ^ { s } , \pi } ^ { k ^ { \star } } ) = \frac { 1 } { 1 6 } } \end{array}$

• Consider a buyer $k _ { j } ^ { 1 } ,   j   \in   [ n _ { \mathrm { e q } } ]$ , such that the j-th equality is satisfied by the vector $\hat { \bf x } .$ **Now, let us take** the buyer’s posterior $\xi ^ { s _ { 1 } }   \in   \Delta _ { \Theta }$ induced by the signal $s _ { 1 }$ . Let $\begin{array} { r } { h   : =   \frac { \frac { q } { n _ { \mathrm { v a r } } ^ { 2 } } } { \sum _ { i \in X ^ { 1 } } \frac { q } { n _ { \mathrm { v a r } } ^ { 2 } } + \frac { n _ { \mathrm { v a r } } - 1 } { n _ { \mathrm { v a r } } } } } \end{array}$ **. Then, using the** definition of $\xi ^ { s _ { 1 } }$ , it is easy to check that $\xi _ { \theta _ { i } } ^ { 1 } = h$ for every $i \in X ^ { s _ { 1 } } , \xi _ { \theta _ { i } } ^ { s _ { 1 } } = 0$ for every $i \in X ^ { 0 }$ , while $\xi _ { \theta _ { 0 } } ^ { s _ { 1 } } =$ $\begin{array} { r } { \frac { \frac { n _ { \mathrm { v a r } } - 1 } { n _ { \mathrm { v a r } } } } { \sum _ { i \in X ^ { 1 } } \frac { q } { n _ { \mathrm { v a r } } ^ { 2 } } + \frac { n _ { \mathrm { v a r } } - 1 } { n _ { \mathrm { v a r } } } } = 1 - h \left| X ^ { 1 } \right| } \end{array}$ . The buyer of type $k _ { j } \in \mathcal { K }$ experiences a utility of $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s _ { 1 } } u _ { \theta } ^ { k _ { j } } ( a _ { 0 } ) = \frac { 1 } { 2 }$ by playing action $a _ { 0 }$ . Instead, the utility she gets by playing $a _ { 1 }$ **i**s defined as follows:

$$
\begin{aligned} { \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s _ { 1 } } u _ { \theta } ^ { k _ { j } } ( a _ { 1 } ) } & { { } = \sum _ { i \in X ^ { 1 } } h \left( \frac { 1 } { 2 } - \bar { A } _ { j i } + \bar { c } _ { j } \right) + \xi _ { \theta _ { 0 } } ^ { 1 } \left( \frac { 1 } { 2 } + \bar { c } _ { j } \right) = } \\ { } & { { } = h \left| X ^ { 1 } \right| \left( \frac { 1 } { 2 } + \bar { c } _ { j } \right) - h \sum _ { i \in X ^ { 1 } } \bar { A } _ { j i } + \left( 1 - h \left| X ^ { 1 } \right| \right) \left( \frac { 1 } { 2 } + \bar { c } _ { j } \right) = } \\ { } & { { } = \frac { 1 } { 2 } + \bar { c } _ { j } - h \sum _ { i \in X ^ { 1 } } \bar { A } _ { j i } = \frac { 1 } { 2 } + \bar { c } _ { j } - \frac { 1 } { \tau } \sum _ { i \in X ^ { 1 } } \bar { A } _ { j i } = \frac { 1 } { 2 } , } \\ \end{aligned}
$$

where the second to last equality holds since $\begin{array} { r } { h = \frac { 1 } { \tau } } \end{array}$ (by definition of h and $q ) ,$ **while the last equality follows** from the fact that the j-th equation is satisfied, and, thus, $\begin{array} { r } { \frac { 1 } { \tau } \sum _ { i \in X ^ { 1 } } \bar { A } _ { j i }   =   \bar { c } _ { j } } \end{array}$ (recall that $\begin{array} { r } { \bar { x } _ { i }   =   \frac { 1 } { \tau } } \end{array}$ for all $i \in X ^ { 1 } )$ . Using similar arguments, we can write $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s _ { 1 } } u _ { \theta } ^ { k _ { j } } ( a _ { 2 } ) = \frac { 1 } { 2 }$ . Moreover, all the other actions have utility 0. Hence, the buyer plays $a _ { 0 }$ Pin the posterior $\widetilde { \xi ^ { s _ { 1 } } }$ . In posterior $\tilde { \xi } ^ { s _ { 2 } }$ induced by signal $s _ { 2 }$ **, the utility of** each action different from $a _ { 8 }$ is strictly smaller than $\frac { \overset { \circ } { 1 } } { 2 }$ . Hence, the buyer will play $a _ { 8 }$ , while in posterior $\xi ^ { s _ { 3 } }$ induced by signal $s _ { 3 }$ , the utility of action $a _ { 3 } \mathrm {  ~ i s ~ } { \textstyle \frac { 1 } { 2 } } + 2 \bar { \nu }$ **and the buyer will play** $a _ { 3 }$ **. Hence the expected utility** of the buyer is $\begin{array} { r } { \frac { 3 } { 4 } \frac { 1 } { 2 } + \frac { 1 } { 4 } ( \frac { 1 } { 2 } + 2 \nu ) - p = \frac { 1 } { 2 } } \end{array}$ **. Moreover, the protocol is IR for the buyer since if she declines the** protocol the utility is $\frac { 1 } { 2 }$ while if she accepts the protocol the utility is $\frac { 1 } { 2 }$ **.** Hence, when the buyer’s type is $k _ { j } ^ { 1 }$ the expected seller’s utility is $\nu \mu _ { \theta _ { 0 } } + \nu / 2$

• Consider a buyer $k _ { j } ^ { 2 }$ or $k _ { j } ^ { 3 } \mathrm { ~ , ~ } j   \in   { n _ { \mathrm { e q } } }$ such that the j-th equality is satisfied. A similar argument as before shows that in posterior $\xi ^ { s _ { 1 } ^ { \prime } }$ the buyer’s optimal action is $a _ { 7 } ,$ , while in posterior $\xi ^ { s _ { 2 } }$ , the optimal action is $a _ { 8 }$ In posterior $\xi ^ { s _ { 3 } }$ , the optimal action is $a _ { 3 }$ **.** Hence, the expected buyer’s utility is $\begin{array} { r } { \frac { 3 } { 4 } \frac { 1 } { 2 } + \frac { 1 } { 4 } \dot { \left( \frac { 1 } { 2 } + 2 \nu \right) } - p = \frac { \dot { 1 } } { 2 } } \end{array}$ Hence, the protocol is IR for the buyer and provides expected seller’s utility at least $\widehat { [ 2 \nu \mu _ { \theta _ { 0 } } + \nu / 2 . }$

• Consider a buyer $k _ { j } ^ { 4 } ,   j   \in   [ n _ { \mathrm { e q } } ]$ such that the j-th equality is satisfied. The buyer has an utility similar to $k _ { j } ^ { 1 }$ **and plays the same best responses. Hence, it is indifferent in participating or not participating to the protocol.**

**We assume that they brake ties in favor of the seller and does not accept. She plays action** $a _ { 5 }$ **and the expected** seller’s utility is $2 \nu .$

**Since all the other buyer’s types provide positive utility —it never happens that the expected payment from the seller to the buyer exceeds the payment from the buyer to the seller—, the expected seller’s utility is at least**

$$
\eta = \frac { 1 } { 3 2 } + ( 1 - \zeta ) \frac { 1 } { 8 } ( \mu _ { \theta _ { 0 } } \nu + \nu / 2 ) + ( 1 - \zeta ) \frac { 1 } { 4 } ( \mu _ { \theta _ { 0 } } 2 \nu + \nu / 2 ) + ( 1 - \zeta ) \frac { 1 } { 8 } 2 \nu .
$$

**Soundness As a first step, we upperbound the expected seller’s utility from each type. It is easy to see that the** maximum expected utility that the seller can extract from the buyer’s type $k ^ { \star }$ is at most $\frac { 1 } { 3 2 }$ **. Moreover, the maximum** expected utility that the seller can extract from a buyer of type $k _ { j } ^ { 1 } , j \in [ n _ { \mathrm { e q } } ]$ , is at most $\frac { 1 } { 8 } \overset { \infty } { ( \nu ) }$ **. The maximum expected** utility that the seller can extract from a buyer of type $k _ { j } ^ { 2 }$ or $k _ { j } ^ { 3 } ,   j   \in   [ n _ { \mathrm { e q } } ]$ is at most $\left[ { \frac { 1 } { 4 } } { \frac { 3 } { 2 } } \nu . \right.$ **Finally, the maximum** expected utility that the seller can extract from a buyer of type $\begin{array} { r } { \dot { k _ { j } ^ { 4 } } , j \in [ n _ { \mathsf { e q } } ] , \mathrm { i s } \; \frac { 1 } { 8 } 2 \nu . } \end{array}$

**Using the previous upperbounds, we can bound the component of the utility due to each set of types. For each constant** $t < 1 .$ **, there exist constants** $c = c ( t ) , \zeta = \zeta ( t )$ **such that if the expected utility is greater than** $\eta - c$ **then the expected** utility from types $k _ { j } ^ { 1 } , j \in [ n _ { \mathrm { e q } } ]$ **, is at** least $t { \frac { 1 } { 8 } } { \bigl ( } \nu { \bigr ) }$ , the expected utility from types $\tilde { k } _ { j } ^ { 2 } , j \in [ n _ { \mathrm { e q } } ]$ , and $k _ { j } ^ { 3 } , j \in [ n _ { \mathrm { e q } } ]$ , is at least $\begin{array} { r } { t \frac { 1 } { 4 } \frac { 3 } { 2 } \nu , } \end{array}$ and the expected utility from types $k _ { j } ^ { 4 } ,   j   \in   [ n _ { \mathrm { e q } } ]$ , is at least $t { \frac { 1 } { 8 } } 2 \nu$ **. To see that, consider for instance the** types $k _ { j } ^ { 1 } , j \in [ n _ { \mathrm { e q } } ]$ **. It must hold:**

$$
\frac { 1 } { 3 2 } + \bar { t } \frac { 1 } { 8 } \nu + \frac { 1 } { 4 } \frac { 3 } { 2 } \nu + \frac { 1 } { 8 } 2 \nu \geq \frac { 1 } { 3 2 } + ( 1 - \zeta ) \frac { 1 } { 8 } ( \mu _ { \theta _ { 0 } } \nu + \nu / 2 ) + ( 1 - \zeta ) \frac { 1 } { 4 } ( \mu _ { \theta _ { 0 } } 2 \nu + \nu / 2 ) + ( 1 - \zeta ) \frac { 1 } { 8 } 2 \nu
$$

Since for $n _ { \mathrm { v a r } }$ large enough $\mu _ { \theta _ { 0 } }$ is close to ${ \frac { 1 } { 2 } } .$ , for $c ( t ) , \zeta ( t )$ **small enough constant the equation is satisfied for** ${ \bar { t } } \geq t .$ **A** similar result holds for every other set of types $k _ { j } ^ { 2 }$ with $j \in [ n _ { \mathrm { e q } } ] , k _ { j } ^ { 3 }$ with $j \in [ n _ { \mathrm { e q } } ]$ , and $k _ { j } ^ { 4 }$ with $j \in [ n _ { \mathrm { e q } } ]$

The next step is to show the existence of a posterior in which a t fraction of agent of types $k _ { j } ^ { 1 } , j \in [ n _ { \mathrm { e q } } ]$ **, play** $a _ { 0 }$ **and the** the same holds for each other set of types $k _ { j } ^ { 2 } ,   k _ { j } ^ { 3 }$ **with action** $a _ { 7 }$ **. Suppose by contradiction that there is no posterior in** which a t fraction of $k _ { j } ^ { 1 } , j \in [ n _ { \mathrm { e q } } ]$ , plays $a _ { 0 }$ . First, notice that the maximum payment is at most $p = \nu / 2   +   \frac { 1 } { M }$ **, otherwise** all the buyer’s types $\bar { k } _ { i } ^ { 1 }$ **are not IR. Moreover, the seller’s utility minus payment is greater than 0 in a posterior only if the agent plays** $a _ { 0 }$ **. Finally, it is easy to see that it is sufficient to consider signaling schemes that induce posteriors** such that if $\xi _ { \theta _ { i } }   >   0$ , then $\xi _ { \theta _ { 1 } }   =   0$ and $\xi _ { \theta _ { 2 } }   =   0$ **s**ince states $\xi _ { \theta _ { 1 } }$ and $\xi _ { \theta _ { 2 } }$ disincentivize the actions with high seller’s utility. Hence, the maximal utility from agents of types $k _ { j } ^ { 1 }$ **is at most**

$$
\frac { 1 } { 8 } \left[ \nu / 2 + \frac { 1 } { M } + ( t - 1 / n _ { \sf e q } ) \frac { 1 } { 2 } \nu \right] < t \frac { 1 } { 8 } \nu ,
$$

**for M large enough, reaching a contradiction. A similar argument holds for the other types. This implies that there** exists a set $Q   \subseteq   [ n _ { \mathrm { e q } } ]$ and a posterior ξ such that for each $j \in Q$ all the buyers $k _ { j } ^ { 1 } ,   k _ { j } ^ { 2 }$ , and $k _ { j } ^ { 3 }$ **in the posterior play** $a _ { 0 } { , } a _ { 7 }$ , and $a _ { 7 } ,$ , respectively. Notice that $| Q | \geq 1 - 3 ( 1 - t )$ and for t large enough $\dot { | Q | } \dot { > } \delta$

Suppose that there exists a signal inducing a posterior $\xi \in \Delta _ { \Theta }$ in which all the buyer’s types $k _ { j } ^ { 1 } , j \in Q$ **best respond by** playing action $a _ { 0 }$ . We show that there exists at least one $j \in Q$ such that it holds $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } ^ { 1 } } ( a _ { 1 } ) > \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } ^ { 1 } } ( a _ { 0 } )$ or $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } ^ { 1 } } ( a _ { 2 } ) > \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } ^ { 1 } } ( a _ { 0 } )$ . For every buyer’s type $k _ { j } ^ { 1 } \in \mathcal { K } ,$ , it holds $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } } ( a _ { 0 } ) = \frac { 1 } { 2 }$ . Moreover, it P**is the case that:**

$$
\sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } ^ { 1 } } ( a _ { 1 } ) = \sum _ { i \in [ n _ { \mathsf { v e r } } ] } \xi _ { \theta _ { i } } \left( \frac { 1 } { 2 } - \bar { A } _ { j i } + \bar { c } _ { j } \right) + \xi _ { \theta _ { 0 } } \left( \frac { 1 } { 2 } + \bar { c } _ { j } \right) = \frac { 1 } { 2 } + \bar { c } _ { j } - \sum _ { i \in [ n _ { \mathsf { v e r } } ] } \xi _ { \theta _ { i } } \bar { A } _ { j i } .
$$

**Similarly, it holds:**

$$
\sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } ^ { 1 } } ( a _ { 2 } ) = \frac { 1 } { 2 } - \bar { c } _ { j } + \sum _ { i \in [ n _ { \mathsf { v a r } } ] } \xi _ { \theta _ { i } } \bar { A } _ { j i } .
$$

Suppose by contradiction that for every type $k _ { j } ^ { 1 } ,   j   \in   Q$ , it is the case that $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } ^ { 1 } } ( a _ { 0 } ) \: \geq \: \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } ^ { 1 } } ( a _ { 1 } )$ which implies that $\bar { c } _ { j } \: - \: \textstyle \sum _ { i \in [ n _ { \operatorname { v a r } } ] } \xi _ { \theta _ { i } } \bar { A } _ { j i } \; \leq \; 0$ , whereas it holds $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } ^ { 1 } } ( a _ { 0 } ) \; \geq \; \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j } } ( a _ { 2 } )$ , implying $- \bar { c } _ { j }   +   \textstyle \sum _ { i \in [ n _ { \mathrm { v a r } } ] } \xi _ { \theta _ { i } } \bar { A } _ { j i } ~ \leq ~ 0$ . Thus, $\textstyle \sum _ { i \in [ n _ { \operatorname { v a r } } ] } \xi _ { \theta _ { i } } \bar { A } _ { j i } = \bar { c } _ { j }$ Pfor every $j \in Q$ and the vector $\hat { \textbf { x } } \in \mathbb { Q } ^ { n _ { \mathrm { v a l } } }$ with $\hat { x } _ { i } \; = \; \xi _ { \theta _ { i } }$ for all $i \in [ n _ { \mathrm { v a r } } ]$ Psatisfies at least a fraction δ of the equations, reaching a contradiction. Since we have that t types $k _ { j } ^ { 1 }$ play $a _ { 0 }$ , this implies that $\pi ( \xi , a _ { 0 } ) \; > \; 0$ However, at the same time we have that the buyers of type $k _ { j } ^ { 2 }$ and $k _ { j } ^ { 3 }$ plays action $a _ { 7 }$ . Consider a $j ^ { * } \in Q$ such that $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 1 } } ( a _ { 1 } ) > \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 1 } } ( a _ { 0 } )$ or $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 1 } } ( a _ { 2 } ) > \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 1 } } ( a _ { 0 } )$ Recall that this buyer must play $a _ { 7 }$ . If the first inequality holds then it must hold $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 2 } } ( a _ { 7 } ) + \pi ( \xi , a _ { 7 } ) \geq \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 2 } } ( a _ { 0 } ) + \pi ( \xi , a _ { 0 } )$ . Moreover, $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 2 } } ( a _ { 7 } ) \: =$ $\textstyle \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 1 } } ( a _ { 0 } ) \: < \: \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 1 } } ( a _ { 1 } ) \: = \: \sum _ { \theta \in \Theta } \xi _ { \theta } u _ { \theta } ^ { k _ { j ^ { * } } ^ { 2 } } ( a _ { 0 } )$ , implying $\pi ( \xi , a _ { 7 } )   >   \pi ( \xi , a _ { 0 } )$ . A similar argument Pholds for the buyer $k _ { j ^ { \ast } } ^ { 3 }$ P P∗ if the second inequality is satisfied. This implies that type $k _ { j ^ { * } } ^ { 4 }$ **∗** can play the same best responses of player $k _ { j } ^ { 1 }$ in any posterior different from ξ and play action $a _ { 7 }$ in $\xi .$ Hence, the expected utility of buyer $k _ { j ^ { \ast } } ^ { 4 }$ **∗** is strictly greater than the one of $k _ { j ^ { \ast } } ^ { 1 }$ **∗** (that is IR), and hence it is strictly IR.

**We conclude the proof showing that the utility of this buyer’s type is too small, reaching a contradiction. First,** notice that the seller must induce a posterior with $\begin{array} { r } { \xi _ { \theta _ { 1 } } \; \geq \; \frac { 3 } { 4 } } \end{array}$ with probability at least ${ \frac { 1 } { 8 } } .$ **In all the other posteriors** the seller’s utility from type $k ^ { * }$ is 0. However, it must hold that the utility from type $k ^ { \star }$ is at least $\frac { 1 } { 6 4 }$ for $\nu$ small enough. Hence, playing posteriors with $\begin{array} { r } { \xi _ { \theta _ { 1 } } \geq \frac { 3 } { 4 } } \end{array}$ with probability smaller than $\frac { 1 } { 8 }$ the seller’s utility form type $k ^ { * }$ is at most $\textstyle { \frac { 1 } { 2 } } { \frac { 1 } { 4 } } { \frac { 1 } { 8 } } < { \frac { 1 } { 6 4 } }$ . Now consider the type $k _ { j ^ { \ast } } ^ { 4 }$ **∗** that is IR. In a posterior $\xi$ with $\begin{array} { r } { \xi _ { \theta _ { 1 } } \geq \frac { 3 } { 4 } } \end{array}$ **, the seller’s utility** when the type is $k _ { j ^ { * } } ^ { 4 }$ is at most 0. Hence, the total utility from this type is at most $\textstyle p + { \frac { 7 } { 8 } } 4 \nu   \leq   \nu + 1 / M ,$ **, where** the last inequality follows by the fact that the payment is at most $\textstyle { \frac { \nu } { 2 } } + 1 / M$ **. For |Q| large enough, we have that a** $| Q | / n _ { \mathrm { e q } } - \delta$ fraction of types $k _ { j } ^ { 4 }$ provide seller’s utility at most $\nu + 1 / M$ . Hence, the total utility from type $k _ { j } ^ { 4 }$ **is at** most $\textstyle \frac { 1 } { 8 } [ ( | Q | / n _ { \mathsf { e q } } - \delta ) ( \nu + 1 / \dot { M ) } + ( 1 - ( | Q | / n _ { \mathsf { e q } } - \delta ) ) 2 \nu ] \leq t \frac { 1 } { 8 } 2 \nu .$ **Thus, we reach a contradiction.** □

**Theorem 11.** There exists an algorithm that, given any $\alpha > 0$ and $\rho \in ( 0 , 1 / 6 ]$ as input, computes a protocol without menus whose seller’s expected utility is greater than or equal to $\rho   \mathrm { O P T } - 2 ^ { - \Omega ( 1 / \rho ) } - \alpha ,$ where **OPT** is the seller’s expected utility in an optimal protocol. Moreover, the algorithm runs in time polynomial in $\mathcal { I } ^ { \log m }$ —where $\mathcal { I }$ is the size of the problem instance—when it is implemented with the algorithm in Theorem 7 as a subroutine, while it runs in time polynomial in $\mathcal { I } ^ { d }$ when it is implemented with the algorithm in Theorem 8 as a subroutine.

Proof. **Let** $( \phi , p , \pi )$ **be an optimal protocol. Then, the seller’s expected utility is given by:**

$$
\sum _ { k \notin \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { s } ( b _ { \mu } ^ { k } ) + \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \left[ \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left( u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) \right) + p \right] ,
$$

where we recall that $\mathcal { R } _ { \phi , p , \pi }$ is the set of buyer’s types for which the IR constraint is satisfied under protocol $( \phi , p , \pi )$ Given a signal $s   \in   \mathcal { S }$ and a type $k   \in   { \mathcal { K } } ,$ let $\begin{array} { l } { b _ { \xi ^ { s } } ^ { k } \: \in \: \operatorname { a r g } \operatorname* { m a x } _ { a \in \mathcal { A } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) u _ { \theta } ^ { k } ( a ) } \\ \end{array}$ Intuitively, $b _ { \xi ^ { s } } ^ { k }$ **is an opti-**P**mal action for the buyer without considering the payment function. Then, the seller’s utility can be spitted in three components:**

**(i) The utility from the buyer’s types that are not IR**

$$
U _ { 1 } : = \sum _ { k \notin \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { s } ( b _ { \mu } ^ { k } ) ;
$$

**(ii) The maximum seller’s utility deriving from the buyer’s action**

$$
U _ { 2 } : = \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \left[ \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left( u _ { \theta } ^ { s } ( b _ { \xi ^ { s } } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) \right) \right] ,
$$

where we use the fact that to incentivize action $b _ { \xi ^ { s } , \pi } ^ { k }$ over $b _ { \xi ^ { s } } ^ { k }$ **t**he payment must be at least $\textstyle \frac { \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left( u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) \right) } { \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) }$ ;

**(iii) The utility related to the overall payment that the seller’s can extract from the buyer given the price function** π

$$
U _ { 3 } : = \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \left[ p - \sum _ { s } \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ \pi ( s , b _ { s , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { s , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) \right] \right] .
$$

**Notice that the term** $U _ { 2 } + U _ { 3 }$ **is the utility deriving from buyer’s types for which the IR constraint is satisfied, where we add, respectively subtract, the term**

$$
\sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \left[ \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left( u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) \right) \right]
$$

**to** $U _ { 2 } ,$ **, respectively** $U _ { 3 }$ **.**

In the following, we design three protocols $( \phi ^ { 1 } , p ^ { 1 } , \pi ^ { 1 } ) ,   ( \phi ^ { 2 } , p ^ { 2 } , \pi ^ { 2 } )$ , and $( \phi ^ { 3 } , p ^ { 3 } , \pi ^ { 3 } )$ **, each with seller’s utility that approximates the corresponding utility terms** $U _ { 1 } ,   U _ { 2 }$ **, and** $U _ { 3 } . \mathrm { \bf ~ W e }$ **will show that this will implies that at least one protocol provides a good approximation of the overall seller’s utility,** i.e., of $U _ { 1 } + U _ { 2 } + U _ { 3 }$

Approximate $U _ { 1 }$ . The protocol $( \phi ^ { 1 } , p ^ { 1 } , \pi ^ { 1 } )$ **that provides no information, charges no price, and does not provides any payment has seller’s utility**

$$
\sum _ { k \in \mathcal { K } } \sum _ { \theta } \mu _ { \theta } u _ { \theta } ^ { s } ( b _ { \mu } ^ { k } ) \geq \sum _ { k \notin \mathcal { R } _ { \phi , p , \pi } } \sum _ { \theta } \mu _ { \theta } u _ { \theta } ^ { s } ( b _ { \mu } ^ { k } ) = U _ { 1 }
$$

**Approximate** $U _ { 2 } .$ **.** By Corollary 2, we know that for each signal $s \in S$ (inducing a posterior $\xi ^ { s } )$ and $\rho \in ( 0 , 1 / 2 ]$ there exists a linear contract $\pi ^ { \prime } ( s , \cdot )$ **s**uch that $\begin{array} { r } { \pi ^ { \prime } ( s , a ) = \tilde { \beta } \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s } \dot { u _ { \theta } ^ { s } } ( a ) } \end{array}$ with parameter $\beta \; = \; 1   -   2 ^ { - i } , \; i \; \in$ $\textstyle \{ 1 , \ldots , \lfloor { \frac { 1 } { 2 \rho } } \rfloor \}$ **that guarantees:**

$$
\sum _ { k \in \mathcal { K } } \lambda _ { k } \Big [ \sum _ { \theta \in \Theta } \xi _ { \theta } ^ { s } \left( u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( \xi ^ { s } , b _ { \xi ^ { s } , \pi ^ { \prime } } ^ { k } ) \right) \Big ]\tag{11a}
$$

$$
\geq \rho \sum _ { k \in \mathcal { K } } \lambda _ { k } \left[ \sum _ { \theta } \xi _ { \theta } ^ { s } \left( u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) \right) \right] - 2 ^ { - \Omega ( 1 / \rho ) }\tag{11b}
$$

$$
\geq \rho \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \left[ \sum _ { \theta } \xi _ { \theta } ^ { s } \left( u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) \right) \right] - 2 ^ { - \Omega ( 1 / \rho ) }\tag{11c}
$$

**where the first inequality comes from Corollary** $^ { 2 , }$ **and the last one since we restrict the elements in the first summation.** Now, we need a protocol $( \phi ^ { 2 } , p ^ { 2 } , \pi ^ { 2 } )$ **that approximate the utility obtained by the optimal protocol that uses only linear payment functions. When the number of states is fixed, we can approximate the optimal protocol that uses linear payment functions using Theorem 8 with an additive loss α. Otherwise, we can use Theorem** $\hat { 7 }$ **that is polynomial time when the number of actions is fixed, while it runs in quasi-polynomial time and provides a loss α when instantiated** with sufficiently small parameters. Hence, protocol $\tilde { ( \phi ^ { 2 } , p ^ { 2 } , \pi ^ { 2 } ) }$ can be computed in time $\begin{aligned} { \mathsf { p o l y } ( \operatorname* { m i n } \{ \mathcal { I } ^ { d } , \mathcal { I } ^ { { l o g } ( m ) } \} ) } \\ \end{aligned}$ Notice that both the algorithms returns a protocol such that $p   =   0$ and hence $p ^ { 2 }   =   0$ **.** Then, we can show that the protocol $( \phi ^ { 2 } , p ^ { 2 } , \pi ^ { 2 } )$ **has seller’s utility**

$$
\begin{aligned} { \sum _ { k \in \mathcal { K } } } & { { } \lambda _ { k } [ \sum _ { s \in S } \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) ( u _ { \theta } ^ { * } ( b _ { \xi ^ { * } , \pi ^ { 2 } } ^ { k } ) - \pi ^ { 2 } ( s , b _ { \xi ^ { * } , \pi ^ { 2 } } ^ { k } ) ) ] } \\ { } & { { } \geq \sum _ { k \in \mathcal { K } } \lambda _ { k } [ \sum _ { s \in S } \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) ( u _ { \theta } ^ { * } ( b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( s , b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) ) - \alpha  } \\ { } & { { } = \sum _ { k \in \mathcal { K } } \lambda _ { k } [ \sum _ { s \in S } ( \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) ) \sum _ { \theta } \xi _ { \theta } ^ { s } ( u _ { \theta } ^ { * } ( b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( s , b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) ) - \alpha  } \\ { } & { { } = \sum _ { s \in S } ( \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) ) \sum _ { k \in \mathcal { K } } \lambda _ { k } [ \sum _ { \theta } \xi _ { \theta } ^ { s } ( u _ { \theta } ^ { * } ( b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) - \pi ^ { \prime } ( s , b _ { \xi ^ { * } , \pi ^ { \prime } } ^ { k } ) ) - \alpha  } \\ { } & { { } \geq \sum _ { s \in S } ( \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) ) [ \rho \sum _ { k \in \mathcal { R } } \lambda _ { k } \sum _ { \theta } \xi _ { \theta } ^ { s } ( u _ { \theta } ^ { * } ( b _ { \xi ^ { * } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { * } , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { * } } ^ { k } ) ) - 2 ^ { - \Omega ( 1 / \rho ) } ] - \alpha } \\ { } & { { } = \sum _ { s \in S } ( \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) ) [ \rho \sum _ { k \in \mathcal { R } _ { \phi , \varphi , \pi } } \lambda _  \end{aligned}
$$

$$
\begin{aligned} { } & { { } = \rho \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \sum _ { s \in \mathcal { S } } \left( \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) \right) \left[ \sum _ { \theta } \xi _ { \theta } ^ { s } \left( u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) \right) \right] - 2 ^ { - \Omega ( 1 / \rho ) } - \alpha } \\ { } & { { } = \rho \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \sum _ { s \in \mathcal { S } } \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left( u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) \right) - 2 ^ { - \Omega ( 1 / \rho ) } - \alpha , } \\ \end{aligned}
$$

where the first inequality holds since $\pi ^ { \prime }$ employs linear payments functions and $( \phi ^ { 2 } , p ^ { 2 } , \pi ^ { 2 } )$ **has an additive loss α w.r.t. any protocol that employs linear payments functions, while the second inequality comes from Equation (11).**

**Approximate** $U _ { 3 } .$ **.** Let $\begin{array} { r } { \delta _ { k } : = \sum _ { \theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \theta } ^ { k } ) - \sum _ { \theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \mu } ^ { k } ) } \end{array}$ for each $k \in \mathcal { K }$ , where $b _ { \theta } ^ { k }$ is the best response of agent of type $k \in \mathcal { K }$ P Pwhen the state of nature is θ. For each $k \in \mathcal { R } _ { \phi , p , \pi } ,$ **, by the definition of IR it holds**

$$
\sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) [ \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) ] - p \geq \sum _ { \theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \mu } ^ { k } ) ,\tag{12}
$$

**Hence,**

$$
\begin{aligned} { p - \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } } & { { } \phi _ { \theta } ( s ) \left[ \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) \right] } \\ { } & { { } = p - \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) \right] + \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) u _ { \theta } ^ { k } ( b _ { \xi } ^ { k } ) , } \\ { } & { { } \leq p - \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) \right] + \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) u _ { \theta } ^ { k } ( b _ { \theta } ^ { k } ) } \\ { } & { { } = p - \sum _ { s \in \mathcal { S } } \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) \right] + \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \theta } ^ { k } ) } \\ { } & { { } \leq - \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \theta } ^ { k } ) + \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \theta } ^ { k } ) } \\ { } & { { } \leq \delta _ { k } , } \\ \end{aligned}
$$

where the first inequality follows by the optimality of action $b _ { \theta } ^ { k }$ in state $\theta ,$ **and the second one by Equation (12).**

Next, we show that for each $\zeta \in [ 0 , 1 ]$ we can design a protocol with seller’s utility of at least $\textstyle \frac { \zeta } { 2 } \sum _ { k \in \mathcal { K } } \delta _ { k } - 2 ^ { - 1 / \zeta }$ Let $P _ { \zeta } : = \{ 2 ^ { - i } \} _ { i \in \{ 1 , \dots , \lfloor 1 / \zeta \rfloor \} } \cup \{ 0 \}$ , and for each $k \in \mathcal { K } \operatorname { l e t } p ^ { k }$ be the greatest $p \in P _ { \zeta }$ such that $p \leq \delta _ { k }$ **.** Then,

$$
\sum _ { k \in \mathcal { K } } \lambda _ { k } p ^ { k } \geq \sum _ { k \in \mathcal { K } } \lambda _ { k } \left( \delta _ { k } / 2 - 2 ^ { - \lfloor 1 / \zeta \rfloor } \right) = \sum _ { k \in \mathcal { K } } \lambda _ { k } \delta _ { k } / 2 - 2 ^ { - \lfloor 1 / \zeta \rfloor } ,
$$

where the inequality holds since either $p ^ { k } \geq \delta _ { k } / 2 \; \mathrm { o r } \; p ^ { k } \leq 2 ^ { - \lfloor 1 / \zeta \rfloor }$

Hence, $\textstyle \sum _ { p \in P _ { \zeta } } p \sum _ { k \in \mathcal { K } : p ^ { k } = p } \lambda _ { k } \geq \sum _ { k \in K } \lambda _ { k } \delta _ { k } / 2 - 2 ^ { - \lfloor 1 / \zeta \rfloor }$ , implying

$$
\operatorname* { m a x } _ { p \in P _ { \zeta } } p \sum _ { k \in \mathcal { K } : p ^ { k } = p } \lambda _ { k } \geq \frac { 1 } { 2 | P _ { \zeta } | } \sum _ { k \in \mathcal { K } } \lambda _ { k } \delta _ { k } - 2 ^ { - \lfloor 1 / \zeta \rfloor } \geq \frac { \zeta } { 2 } \sum _ { k \in \mathcal { K } } \lambda _ { k } \delta _ { k } - 2 ^ { - \lfloor 1 / \zeta \rfloor } .
$$

Let $\textstyle p ^ { * } = \operatorname { a r g m a x } _ { p \in P _ { \zeta } } p \sum _ { k \in K : p ^ { k } = p } \lambda _ { k }$ . Consider the protocol $( \phi ^ { 3 } , p ^ { 3 } , \pi ^ { 3 } )$ that charges payment $p ^ { 3 } = p ^ { * }$ **, reveals all** information with $\phi ^ { 3 }$ and set payment $\pi ^ { 3 } ( s , a ) = 0$ **for each** $s \in S$ **and** $a \in \mathcal { A }$ **. We show that this protocol satisfies the** IR constraint for all the players such that $p ^ { k } = p ^ { * }$ **. Indeed, for all these types it holds**

$$
\begin{aligned} { \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \theta } ^ { k } ) - p ^ { * } } & { { } \geq \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \theta } ^ { k } ) - \delta _ { k } } \\ { } & { { } = \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \theta } ^ { k } ) - \left( \sum _ { \theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \theta } ^ { k } ) - \sum _ { \theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \mu } ^ { k } ) \right) \geq 0 . } \\ \end{aligned}\tag{14}
$$

Then, the utility of the protocol is at least the payment obtained by the buyers’ type in $\mathcal { R } _ { \phi ^ { 3 } , p ^ { 3 } , \pi ^ { 3 } } \supseteq \{ k \in \mathcal { K } : p ^ { k } = p ^ { * } \}$ **In particular, it is at least**

$$
p ^ { * } \sum _ { k \in \mathcal { K } : p ^ { k } = p ^ { * } } \lambda _ { k } \geq \frac { \zeta } { 2 } \sum _ { k \in \mathcal { K } } \lambda _ { k } \delta _ { k } - 2 ^ { - \lfloor 1 / \zeta \rfloor }
$$

$$
\begin{aligned} { } & { { } \geq \frac { \zeta } { 2 } \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \delta _ { k } - 2 ^ { - \lfloor 1 / \zeta \rfloor } } \\ { } & { { } \geq \frac { \zeta } { 2 } \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \left[ p - \sum _ { s \in \mathcal { S } } \sum _ { \theta } \mu _ { \theta } \phi _ { \theta } ( s ) [ \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) + u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - u _ { \theta } ^ { k } ( b _ { \xi ^ { s } } ^ { k } ) ] \right] - 2 ^ { - \lfloor 1 / \zeta \rfloor } } \\ { } & { { } = \frac { \zeta } { 2 } U _ { 3 } - 2 ^ { - \lfloor 1 / \zeta \rfloor } , } \\ \end{aligned}
$$

**where in the the first inequality we use Equation (14), and in the third inequality we use Equation (??). Equivalently,** setting $\rho = \zeta / 2$ , we obtain that for each $\bar { \rho \in [ 0 , 1 / 2 ] }$ **t**here exists a protocol $( \phi ^ { 3 } , \dot { p } ^ { 3 } , \pi ^ { 3 } )$ that has seller’s utility at least $\rho U _ { 3 } - 2 ^ { - \Omega ( 1 / \rho ) }$

**Wrapping up. Let** $i = \operatorname { a r g } \operatorname { m a x } _ { j \in \{ 1 , 2 , 3 \} } U _ { j }$ **and OPT be the seller’s utility with the optimal protocol** $( \phi , p , \pi )$ **. Then,** since $U _ { 1 }   +   U _ { 2 }   +   U _ { 3 } = \mathrm { O P T }$ , we have that $\begin{array} { r } { \dot { U } _ { i } \geq \frac { 1 } { 3 } \mathrm { O P T } } \end{array}$ **. Moreover, since for each** $\rho \in [ 0 , 1 / 2 ]$ **we can approximate each** utility $U _ { i } , i \in \{ 1 , 2 , 3 \}$ with a protocol with utility at least $\rho U _ { i }   -   2 ^ { - \Omega ( 1 / \rho ) }   -   \alpha$ **, the seller’s utility of our approximation** algorithm is at least $\rho U _ { i } - 2 ^ { - \Omega ( 1 / \rho ) } - \alpha \geq \rho \mathrm { O P T } / 3 - 2 ^ { - \Omega ( 1 / \rho ) } - \alpha$ . Finally, setting $\rho ^ { \prime } = \rho / 3 ,$ **, we obtain that for** each $\rho ^ { \prime } \in [ 0 , 1 / 6 ]$ the utility of the designed protocol is at least $\mathrm { O P T } - 2 ^ { - \Omega ( 1 / \rho ) } - \alpha$ **.** This concludes the proof.

**Lemma 9.** Given a seller’s protocol without menus, there always exists another protocol without menus which is generalized-direct and generalized-persuasive, and achieves the same seller’s expected utility as the original protocol.

Proof. Let $( \phi , \pi , p )$ **b**e a protocol and let be $s _ { 1 } , s _ { 2 } \in \mathcal { S }$ be two signals such that $b _ { \xi ^ { s _ { 1 } } } ^ { k } = b _ { \xi ^ { s _ { 2 } } } ^ { k }$ **for each receiver’s type** $k \in \mathcal { K }$ . We show that it is always possible to define a new protocol $( \phi ^ { * } , \pi ^ { * } , p )$ that employs a single signal $s ^ { * }$ **instead of** $s _ { 1 }$ **and** $s _ { 2 }$ **achieving the same seller’s expected utility while satisfying the constraints. Formally, we define a new** signaling scheme $\phi ^ { * }$ **as follows:**

$$
\begin{cases} { \phi _ { \theta } ^ { * } ( s ^ { * } ) = \phi _ { \theta } ( s _ { 1 } ) + \phi _ { \theta } ( s _ { 2 } ) \quad \forall \theta \in \Theta } \\ { \phi _ { \theta } ^ { * } ( s ) = \phi _ { \theta } ( s ) \quad \forall \theta \in \Theta , \quad \forall s \in \mathcal { S } \setminus \{ s _ { 1 } , s _ { 2 } \} } \\ \end{cases}
$$

and a new payment function $\pi ^ { * }$ **as follows:**

$$
\begin{cases} { \pi ^ { * } ( s ^ { * } , a ) = z \pi ( s _ { 1 } , a ) + ( 1 - z ) \pi ( s _ { 2 } , a ) \quad \forall a \in \mathcal { A } } \\ { \pi ^ { * } ( s , a ) = \pi ( s , a ) \quad \forall a \in \mathcal { A } , \quad \forall s \in \mathcal { S } \setminus \{ s _ { 1 } , s _ { 2 } \} } \\ \end{cases}
$$

with $\textstyle z = \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( s _ { 1 } ) / ( \sum _ { \theta \in \Theta } \mu _ { \theta } ( \phi _ { \theta } ( s _ { 1 } ) + \phi _ { \theta } ( s _ { 2 } ) )$ **. As a first step, we observe that for each** $k \in \mathcal { K }$ **it holds:**

$$
\sum _ { \theta \in \Theta } \mu _ { \theta } \Big [ \phi _ { \theta } ( s _ { 1 } ) \left[ u _ { \theta } ^ { s } ( b _ { \xi ^ { s _ { 1 } } , \pi } ^ { k } ) - \pi ( s _ { 1 } , b _ { \xi ^ { s _ { 1 } } , \pi } ^ { k } ) \right] + \phi _ { \theta } ( s _ { 2 } ) \left[ u _ { \theta } ^ { s } ( b _ { \xi ^ { s _ { 2 } } , \pi } ^ { k } ) - \pi ( s _ { 2 } , b _ { \xi ^ { s _ { 2 } } , \pi } ^ { k } ) \right] \Big ] =
$$

$$
\sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { * } ( s ^ { * } ) \left[ u _ { \theta } ^ { s } ( b _ { \xi ^ { s ^ { * } } , \pi ^ { * } } ^ { k } ) - \pi ^ { * } ( s ^ { * } , b _ { \xi ^ { s ^ { * } } , \pi ^ { * } } ^ { k } ) \right] .
$$

**Moreover, for each** $k \in \mathcal { K }$ **it holds:**

$$
\sum _ { \theta \in \Theta } \mu _ { \theta } \Big [ \phi _ { \theta } ( s _ { 1 } ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s _ { 1 } } , \pi } ^ { k } ) + \pi ( s _ { 1 } , b _ { \xi ^ { s _ { 1 } } , \pi } ^ { k } ) \right] + \phi _ { \theta } ( s _ { 2 } ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s _ { 2 } } , \pi } ^ { k } ) + \pi ( s _ { 2 } , b _ { \xi ^ { s _ { 2 } } , \pi } ^ { k } ) \right] \Big ] =
$$

$$
\sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ^ { * } ( s ^ { * } ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s ^ { * } } , \pi ^ { * } } ^ { k } ) + \pi ^ { * } ( s ^ { * } , b _ { \xi ^ { s ^ { * } } , \pi ^ { * } } ^ { k } ) \right] .
$$

**Hence, noticing that for each signal** $s \in \mathcal { S } \setminus \{ s _ { 1 } , s _ { 2 } \}$ **the seller’s utility and the buyer’s utility does not change from** $( \phi , \pi , p )$ to $( \phi ^ { * } , \pi ^ { * } , p )$ **, the** set $\bar { \mathcal { R } }$ of buyer’s type for which the IR is satisfied does not change. As a consequence, the **two protocols achieve the same seller’s expected utility.**

**Applying this procedure to all the couples of signals that induces the same vector of best responses, we obtain a generalized-direct and generalized-persuasive protocol providing the same seller’s expected utility.** □

**Lemma 10.** Given a protocol without menus, there always exists another protocol $( \phi , p , \pi )$ such that $p = b _ { k }$ for some $k \in { \mathcal { K } } ,$ while achieving the same seller’s expected utility as the original protocol.

Proof. **Let** $( \phi , \pi , p )$ **be a protocol. We show that there exists a** $\hat { k } \in \mathcal { K }$ **and a payment function πˆ such that the protocol** $( \phi , \hat { \pi } , b _ { \hat { k } } )$ **provides the same seller’s expected utility. Let**

$$
\hat { k } \in \operatorname { a r g } \operatorname* { m i n } _ { k \in \mathcal { R } _ { \phi , \pi , p } : b _ { k } \geq p } \{ b _ { k } \} .
$$

We observe that all the buyer’s types $k   \in   \mathcal { R } _ { \phi , \pi , p }$ have enough budget to participate in the protocol,i.e., $b _ { k }   \geq   b _ { \hat { k } }$ Furthermore, we define $\hat { \pi } ( s , a ) = \pi ( s , a ) + b _ { \hat { k } } \hat { - p }$ for each $s \in { \mathcal { S } }$ and $a \in \mathcal { A }$

**Then, we show that the set of types** $\mathcal { R } _ { \phi , \pi , p } = \mathcal { R } _ { \phi , \hat { \pi } , \hat { p } }$ **. Indeed, for each type** $k \in \mathcal { R } _ { \phi , \hat { \pi } , \hat { p } }$ **it holds**

$$
\begin{aligned} { \sum _ { \theta \in \Theta } \sum _ { s \in \mathcal { S } } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \hat { \pi } } ^ { k } ) + \hat { \pi } ( s , } & { { } b _ { \xi ^ { s } , \hat { \pi } } ^ { k } ) \right] - b _ { \hat { k } } } \\ { } & { { } = \sum _ { \theta \in \Theta } \sum _ { s \in \mathcal { S } } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \hat { \pi } } ^ { k } ) + \pi ( s , b _ { \xi ^ { s } , \hat { \pi } } ^ { k } ) + b _ { \hat { k } } - p \right] - b _ { \hat { k } } } \\ { } & { { } = \sum _ { \theta \in \Theta } \sum _ { s \in \mathcal { S } } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ u _ { \theta } ^ { k } ( b _ { \xi ^ { s } , \pi } ^ { k } ) + \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) \right] - p , } \\ \end{aligned}
$$

**and hence** $k   \in   \mathcal { R } _ { \phi , \pi , p } .$ **Similarly, we can prove that each buyer’s type** $k   \notin   \mathcal { R } _ { \phi , \hat { \pi } , \hat { p } }$ **does not belong to** $\mathcal { R } _ { \phi , \pi , p } .$ **. It** follows that $\mathcal { R } _ { \phi , \pi , p } = \mathcal { R } _ { \phi , \hat { \pi } , \hat { p } }$

**Finally, we can show that the seller’s utility results equal to the one in** $( \phi , \pi , p )$ **. Indeed, we have:**

$$
\begin{aligned} { } & { { } \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \Big [ \sum _ { \theta \in \Theta } \sum _ { s \in \mathcal { S } } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \pi } ^ { k } ) - \pi ( s , b _ { \xi ^ { s } , \pi } ^ { k } ) \right] + p \Big ] + \sum _ { k \notin \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { s } ( b _ { \mu } ^ { k } ) } \\ { } & { { } \quad = \sum _ { k \in \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \Big [ \sum _ { \theta \in \Theta } \sum _ { s \in \mathcal { S } } \mu _ { \theta } \phi _ { \theta } ( s ) \left[ u _ { \theta } ^ { s } ( b _ { \xi ^ { s } , \hat { \pi } } ^ { k } ) - \hat { \pi } ( s , b _ { \xi ^ { s } , \hat { \pi } } ^ { k } ) \right] + b _ { k } \Big ] + \sum _ { k \notin \mathcal { R } _ { \phi , p , \pi } } \lambda _ { k } \Big [ \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { s } ( b _ { \mu } ^ { k } ) \Big ] } \\ \end{aligned}
$$

**This concludes the proof.**

**Theorem 12.** Restricted to instances in which the number of buyer’s types n is fixed, the problem of computing a seller-optimal protocol without menus admits a polynomial-time algorithm.

Proof. **In the following, we present an algorithm to compute an optimal protocol that works in polynomial time when the number of buyer’s types is fixed. As a first step, we observe that, thanks to Lemma 10, the initial payment required by the seller coincides with** $b _ { k }$ **for some** $k \in \mathcal { K }$ **. Furthermore, we can focus on direct protocols by Lemma 9. Then, given a price** $p   \in   \{ b _ { k } \} _ { k \in \mathcal { K } }$ **and a set of buyer’s types** $\mathcal { R } { \subseteq } \mathcal { K } \cap \{ k { \in } \mathcal { K } { : } b _ { k } { \geq } p \}$ **for which the IR constraint is satisfied, the the problem of computing the optimal protocol can be formulated as Problem (6). Similarly to Section 3,** we can provide a linear relaxation of Problem (6) introducing a variable $l ( \boldsymbol { a } , \boldsymbol { a } ^ { \prime } )$ that replaces $\textstyle \sum _ { \theta \in \Theta } \dot { \mu _ { \theta } \phi _ { \theta } } ( \boldsymbol { a } ) \pi ( \boldsymbol { a } , \boldsymbol { a } ^ { \prime } )$ **for each** $\boldsymbol { a } \in \mathcal { A } ^ { n }$ **a**nd $a ^ { \prime } \in \mathcal { A }$ **.** Then, we obtain the following LP.

$$
\operatorname* { m a x } _ { \phi \geq 0 , l \geq 0 } \sum _ { k \in \mathcal { R } } \lambda _ { k } \sum _ { \mathbf { a } \in \mathcal { A } ^ { n } } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { s } ( a _ { k } ) - l ( \mathbf { a } , a _ { k } ) \right] + \sum _ { k \notin \mathcal { R } } \lambda _ { k } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { s } ( b _ { \mu } ^ { k } )\tag{15a}
$$

$$
\sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { \mathit { a } } ) u _ { \theta } ^ { k } ( a _ { k } ) + l ( \mathbf { \mathit { a } } , a _ { k } ) \geq \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { \mathit { a } } ) u _ { \theta } ^ { k } ( a ^ { \prime } ) + l ( \mathbf { \mathit { a } } , a ^ { \prime } )
$$

$$
\forall k \in \mathcal { R } , \forall \pmb { a } \in \mathcal { A } ^ { n } , \forall a ^ { \prime } \neq a _ { k } \in \mathcal { A } .\tag{15b}
$$

$$
\sum _ { \mathbf { a } \in \mathcal { A } ^ { n } } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { k } ( a _ { k } ) + l ( \mathbf { a } , a _ { k } ) \right] - b _ { k } \geq \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \mu } ^ { k } )
$$

$$
\forall k \in \mathcal { R }\tag{15c}
$$

$$
\sum _ { \mathbf { a } \in \mathcal { A } ^ { n } } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { k } ( a _ { k } ) + l ( \mathbf { a } , a _ { k } ) \right] - b _ { k } \leq \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \mu } ^ { k } )
$$

$$
\forall k \not \in \mathcal { R }\tag{15d}
$$

$$
\sum _ { \pmb { a } \in \mathcal { A } ^ { n } } \phi _ { \theta } ( \pmb { a } ) = 1
$$

$$
\forall \theta \in \Theta .\tag{15e}
$$

**Hence, once we fix** $b _ { k }$ **and R, LP (15) returns a solution that has the same value of the optimal protocol.**

**To compute the optimal protocol we can iterate over all the possible prices** $p \in \{ b _ { k } \} _ { k \in \mathcal { K } }$ **and all the possible subsets** $\mathcal { R }   \subseteq   \dot { \mathcal { K } } \cap \{ k   \in   \dot { \mathcal { K } }   :   b _ { k }   \dot { \geq }   p \}$ **of receivers types for which the IR constraint is satisfied. Notice that, given a price p, the IR constraint can be satisfied only the buyer’s type** $k \in \mathcal { K }$ **with** $b _ { k } \geq p$ **Then, we solve LP (15). Finally, we return the solution with highest value. As we show in the first part of the proof, this solution has the same value of the** optimal protocol. Moreover, it is easy to check that the overall procedure requires to solve $O ( n 2 ^ { n } )$ **LPs, showing that the algorithm runs in polynomial time.**

**To conclude the proof, we need to show how to modify the solution of LP 15 to obtain a protocol,** $i . e . ,   \mathbf { a }$ **solution to Problem (6), with at least the same value. To do so, we exploit a similar approach to the one presented in Section 3.** Let $( \phi , l )$ be the solution to LP (15) returned by the algorithm. Suppose that there exists a couple $( \bar { a } , \bar { k } )$ **such that** $l ( \bar { a } , a _ { \bar { k } } ) > 0$ and $\begin{array} { r } { \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \bar { \boldsymbol { a } } ) = 0 } \end{array}$ **. We show how to obtain a solution such that** $l ( \bar { \boldsymbol { a } } , \boldsymbol { a } ) = 0$ **for each** $a \in \mathcal { A }$ **. Notice** P**that by Constraint (15b), it holds** $l ( \bar { \boldsymbol { a } } , \bar { \boldsymbol { a } } _ { k } ) \geq l ( \bar { \boldsymbol { a } } , \boldsymbol { a } )$ **for** each $k \in \mathcal { K } , a \in \mathcal { A }$ . This implies that $l ( \bar { a } , \bar { a } _ { k } ) = l ( \bar { a } , \bar { a } _ { k ^ { \prime } } )$ for each $\dot { k } \neq k ^ { \prime }$ . We denote this value with $l ( \bar { \pmb { a } } )$ . Let $\left[ { \hat { \pmb { a } } } \in { \mathcal { A } } ^ { n } \right.$ be any signal such that $\begin{array} { r } { \sum _ { \theta \in \Theta } \mu _ { \theta } \widehat { \phi _ { \theta } ( \hat { \boldsymbol { a } } ) > 0 } } \end{array}$ **Consider a** assignment $( \phi , l ^ { \prime } )$ **t**o the variables such that

$l ^ { \prime } ( \bar { \boldsymbol { a } } , \boldsymbol { a } ) = 0$ for each $a \in { \mathcal { A } } ;$

$l ^ { \prime } ( \hat { \boldsymbol { a } } , \boldsymbol { a } ) = l ( \hat { \boldsymbol { a } } , \boldsymbol { a } ) + l ( \bar { \boldsymbol { a } } )$ for each $a \in { \mathcal { A } } ;$

$l ^ { \prime } ( { \pmb a } ) = l ( { \pmb a } )$ for each a $\notin \{ \bar { a } , \hat { a } \}$

**We show that this solution is feasible to LP (15) and has the same objective value of** $( \phi , l )$ **. Indeed, it holds**

$$
\begin{aligned} { \sum _ { k \in \mathcal { R } } \lambda _ { k } \sum _ { \mathbf { a } \in \mathcal { A } ^ { \alpha } } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { * } ( a _ { k } ) - l ^ { \prime } ( a , a _ { k } ) \right] + } & { { } \sum _ { k \notin \mathcal { R } } \lambda _ { k } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { * } ( b _ { \mu } ^ { k } ) } \\ { = } & { { } \sum _ { k \in \mathcal { R } } \lambda _ { k } \Bigg [ \sum _ { \mathbf { a } \in \mathcal { A } ^ { \alpha } \setminus \{ \bar { \mathbf { a } } , \bar { \mathbf { a } } \} } \left( \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { * } ( a _ { k } ) - l ^ { \prime } ( a , a _ { k } ) \right) + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \bar { \mathbf { a } } ) u _ { \theta } ^ { * } ( \bar { a } _ { k } ) } \\ { } & { { } + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \bar { \mathbf { a } } ) u _ { \theta } ^ { * } ( \bar { a } _ { k } ) - l ( \hat { \mathbf { a } } , \hat { a } _ { k } ) - l ( \bar { \mathbf { a } } ) \Bigg ] + \sum _ { k \notin \mathcal { R } } \lambda _ { k } \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { * } ( b _ { \mu } ^ { k } ) } \\ { = } & { { } \sum _ { k \in \mathcal { R } } \lambda _ { k } \Bigg [ \sum _ { \mathbf { a } \in \mathcal { A } ^ { \alpha } \setminus \{ \bar { \mathbf { a } } , \bar { \mathbf { a } } \} } \left( \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { * } ( a _ { k } ) - l ( \mathbf { a } , a _ { k } ) \right) + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \bar { \mathbf { a } } ) u _ { \theta } ^ { * } ( \bar { a } _ { k } ) - l ( \bar { \mathbf { a } } , \bar { a } _ { k } ) \Bigg ] } \\ { } & { { } + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \bar { \mathbf { a } } ) u _ { \theta } ^ { * } ( \hat { a } _ { k } ) - l ( \hat { \mathbf { a } } , \hat { a } _ { k } ) \Bigg ] + \sum _ { k \notin \mathcal { R } } \lambda _ { k } \sum _ {  \end{aligned}
$$

**showing that the seller’s utility does not change. Moreover, Constraints (15b) relative to** ā are satisfied since have the form $0 \stackrel { - } { \geq } 0 .$ . The Constraints (15b) relative to â continue to be satisfied since we add a term $l ( \bar { \pmb { a } } )$ **on both sides of the inequality. Finally, all the other Constraint (15b) are unchanged. Consider Constraint (15c) relative to a buyer’s type** $k \in { \mathcal { K } } .$ **It holds**

$$
\begin{aligned} { \sum _ { \mathbf { a } \in \mathcal { A } ^ { n } } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { k } ( a _ { k } ) + l ^ { \prime } ( \mathbf { a } , a _ { k } ) \right] - b _ { k } } \\ { = \sum _ { \mathbf { a } \in \mathcal { A } ^ { n } \setminus \{ \hat { \mathbf { a } } , \hat { \mathbf { a } } \} } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { k } ( a _ { k } ) + l ( \mathbf { a } , a _ { k } ) \right] + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \hat { \mathbf { a } } ) u _ { \theta } ^ { k } ( \hat { a } _ { k } ) } \\ { + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \hat { \mathbf { a } } ) u _ { \theta } ^ { k } ( \hat { a } _ { k } ) + l ( \hat { \mathbf { a } } , \hat { a } _ { k } ) + l ( \hat { \mathbf { a } } ) - b _ { k } } \\ { = \sum _ { \mathbf { a } \in \mathcal { A } ^ { n } \setminus \{ \hat { \mathbf { a } } , \hat { \mathbf { a } } \} } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { k } ( a _ { k } ) + l ( \mathbf { a } , a _ { k } ) \right] + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \hat { \mathbf { a } } ) u _ { \theta } ^ { k } ( \hat { a } _ { k } ) } \\ { + l ( \hat { \mathbf { a } } , \hat { a } _ { k } ) + \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \hat { \mathbf { a } } ) u _ { \theta } ^ { k } ( \hat { a } _ { k } ) + l ( \hat { \mathbf { a } } , \hat { a } _ { k } ) - b _ { k } . } \\ \end{aligned}
$$

$$
\begin{aligned} { } & { { } = \sum _ { \mathbf { a } \in \mathcal { A } ^ { n } } \left[ \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \mathbf { a } ) u _ { \theta } ^ { k } ( a _ { k } ) + l ^ { \prime } ( \mathbf { a } , a _ { k } ) \right] - b _ { k } } \\ { } & { { } \geq \sum _ { \theta \in \Theta } \mu _ { \theta } u _ { \theta } ^ { k } ( b _ { \mu } ^ { k } ) } \\ \end{aligned}
$$

**Similarly, we can show that Constraints (15d) continue to hold. Hence, iteratively applying this procedure we obtain a solution with the same value of the optimal protocol an**d such that for each tuple $( a , k )$ if $l ( \boldsymbol { a } , \boldsymbol { a } _ { k } )   >   0$ and $\textstyle \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( { \pmb a } )   >   0$ . We can convert this solution into an optimal protocol, i.e., an optimal solution to Problem (6) setting $\pi(\boldsymbol{a}, \boldsymbol{a}_{k}) = \frac{l(\boldsymbol{a}, \boldsymbol{a}_{k})}{\sum_{\theta \in \Theta} \mu_{\theta} \phi_{\theta}(\boldsymbol{a})}$ for each $\boldsymbol { a } \in \mathcal { A } ^ { n }$ **such that** $\begin{array} { r } { \sum _ { \theta \in \Theta } \mu _ { \theta } \phi _ { \theta } ( \pmb { a } )   =   0 } \end{array}$ **and** $k \in \mathcal { K }$ **. Moreover, we set all the other payments to 0. It is easy to see that the obtained protocol is a feasible optimal solution to Problem (6). This concludes the proof.** □