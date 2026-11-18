# Dynamic, Time-Dependent, Stochastic and Multi-Path Routing Heuristics

Scope note: built from about 10 searches. These notes rely on bibliographic records and abstracts/excerpts, not full-text reads. Items marked "unverified" were not confirmed by a source in this session.

## Q1. Time-dependent shortest paths (FIFO, complexity, TD-CH, dynamic updates)

### Takeaway
Time-dependent shortest paths (TDSP) are polynomially solvable when waiting is allowed or FIFO holds (Orda & Rom 1990). Computing full departure-time profiles is a different matter: even with linear edge functions, the arrival-time function can have n^Θ(log n) breakpoints (Foschini, Hershberger & Suri). Speed-up techniques for road networks (TD contraction hierarchies) are exact, but they need a lot of memory, and that cost is what drives the move to approximation. For networks whose edges change while a path is being followed, incremental replanning (D* Lite) is the standard heuristic search approach.

### Cited Findings
- Orda & Rom, "Shortest-Path and Minimum-Delay Algorithms in Networks with Time-Dependent Edge-Length", J. ACM 37(3):607–625, 1990. When waiting at the source is allowed, a simple shortest path exists whose delay equals that of the unrestricted path. Under stricter waiting limits, the minimum delay can be finite while the path that achieves it is infinite. An earlier version appeared at INFOCOM 1988. — [dblp](https://dblp.org/rec/journals/jacm/OrdaR90); [PDF](https://sites.cs.ucsb.edu/~suri/cs231/Rlist/ordaRom.pdf)
- A third-party summary reports an O(|V|^2)-operation algorithm for the minimum delay. This needs checking against the paper itself. — [summary](https://www.bohrium.com/paper-details/shortest-path-and-minimum-delay-algorithms-in-networks-with-time-dependent-edge-length/814629439110381569-2464)
- Foschini, Hershberger & Suri, "On the Complexity of Time-Dependent Shortest Paths", Algorithmica 68(4):1075–1097, 2014, DOI 10.1007/s00453-012-9714-7 (SODA 2011 version). With piecewise-linear (even linear) edge cost functions, the shortest path between two vertices can change n^Θ(log n) times as departure time varies, so exact profile queries can be superpolynomial. — [dblp](https://dblp.org/rec/journals/algorithmica/FoschiniHS14.html); follow-up for bounded treewidth: [arXiv 1706.01508](https://ar5iv.arxiv.org/html/1706.01508)
- Time-Dependent Contraction Hierarchies: Batz, Delling, Sanders & Vetter, ALENEX 2009 (SIAM). The arXiv note by Batz, Geisberger & Sanders (2008) sets out the basic algorithmic ideas. — [KIT](https://ae.iti.kit.edu/english/1222.php); [arXiv 0804.3947](https://arxiv.org/pdf/0804.3947.pdf)
- Batz, Geisberger, Neubauer & Sanders, "Time-Dependent Contraction Hierarchies and Approximation": exact TCH "needs lots of space", and the paper reduces this with approximation. Venue not confirmed in this session. — [KIT](https://ae.iti.kit.edu/1793.php)
- Koenig & Likhachev, "Fast Replanning for Navigation in Unknown Terrain", IEEE T-RO 21(3):354–363, 2005, DOI 10.1109/TRO.2004.838026. D* Lite finds the same paths as D* but is algorithmically different: it builds on LPA*, which repairs the search incrementally after edge-cost changes. The first version appeared at AAAI 2002. — [IEEE record](https://search.isc.ac/Inventory/49/823059.htm); [idm-lab](https://idm-lab.org/bib/abstracts/Koen05d.html)

### Inferences
- The theory has two levels. Answering a single departure-time query under FIFO is easy, like Dijkstra. Precomputing profiles over all departure times can be very expensive. So practical systems use hierarchical precomputation (TCH) plus approximation of the piecewise-linear functions, trading exactness for memory.
- D*/LPA*-style repair suits networks where only a few edges change between queries. When many edges change, as in LEO snapshots, full recomputation or precomputed snapshot tables are more common (see Q4).

### Gaps
- Dreyfus 1969 and Kaufman & Smith 1993 (FIFO and the Dijkstra extension) were not verified in this session.
- No source was found here for TCH query-time/memory numbers or for fully dynamic APSP theory (e.g., Demetrescu & Italiano).

## Q2. Stochastic and robust shortest paths

### Takeaway
Reliability-oriented routing (stochastic on-time arrival, SOTA, also called SPOTAR or RASP) is non-additive. Exact methods rely on stochastic dominance labels. The path-based (a priori) version has no known polynomial algorithm, while the adaptive policy version is easier.

### Cited Findings
- Nie & Wu, "Shortest path problem considering on-time arrival probability", Transportation Research Part B 43(6):597–613, 2009. It finds a priori paths that maximize on-time probability using non-dominated paths under first-order stochastic dominance ("local-reliable paths"), with a label-correcting algorithm. — [EconPapers](https://econpapers.repec.org/RePEc:eee:transb:v:43:y:2009:i:6:p:597-613)
- The Chicago route-guidance study by Nie, Wu, Nelson & Dillenburg frames the problem as the reliable a priori shortest path (RASP). — [Northwestern report](https://transportation.tech.northwestern.edu/docs/research/core-topics/transportation-network-modeling-and-planning/Nie-Nelson_ReliableRouting1.pdf)
- SOTA literature: the policy-based variant computes a decision at each junction, and no polynomial-time solution is known for the general path-based SOTA problem. — [arXiv 1408.4490](https://arxiv.org/pdf/1408.4490.pdf); [arXiv 1407.8295](https://arxiv.org/pdf/1407.8295.pdf)

### Inferences
- Minimizing expected travel time reduces to an ordinary shortest path on expected edge times when edges are independent. Reliability objectives do not, which is why dominance-based label-setting/correcting heuristics and pruning dominate the literature.

### Gaps
- Robust shortest path (min-max regret, budgeted uncertainty, e.g., Bertsimas & Sim 2003) and Frank (1969) / Fan et al. (2005) were not verified here.
- No benchmark comparison numbers for SOTA algorithms were collected.

## Q3. Multi-path: k-shortest, disjoint, alternative routes, ECMP/TE, SDN/SR

### Takeaway
Classical k-shortest-path algorithms give exact enumeration: Yen for loopless paths, Eppstein for paths with loops in O(m + n log n + k). For road navigation, Abraham et al. argue that the k shortest paths are poor alternatives because they are nearly identical. They define "admissible" alternatives instead (limited sharing, bounded stretch, local optimality) and compute them via single via-vertices on top of CH/Reach. In IP traffic engineering, Fortz & Thorup showed that choosing OSPF weights is NP-hard, and that local search over weights does nearly as well as optimal MPLS on their test instances.

### Cited Findings
- Eppstein, "Finding the k shortest paths", SIAM J. Computing 28(2):652–673, 1998 (FOCS 1994 version). — [Eppstein publications page](https://ics.uci.edu/~eppstein/pubs/p-kpath.html)
- Abraham, Delling, Goldberg & Werneck, "Alternative Routes in Road Networks", SEA 2010, LNCS 6049, DOI 10.1007/978-3-642-13193-6_3. Journal version in ACM JEA vol. 18, 2013. It defines admissible alternatives (substantially different, small stretch, locally optimal) and the single via-vertex method, computed with Reach and CH. — [MSR](https://www.microsoft.com/en-us/research/?p=159219); [PDF](https://microsoft.com/en-us/research/wp-content/uploads/2010/01/alternativeSea2010.pdf)
- Fortz & Thorup, "Internet Traffic Engineering by Optimizing OSPF Weights", IEEE INFOCOM 2000, pp. 519–528. Optimizing weights for given demands is NP-hard, so they use a local search heuristic. Operators commonly set weights inversely proportional to capacity. On the AT&T-like network and demands they studied, tuned OSPF came close to optimal MPLS-style routing, which challenges the belief that OSPF inherently causes congestion. Follow-ups: "Optimizing OSPF/IS-IS Weights in a Changing World" (IEEE JSAC 2002) and the 2004 COAP journal version. — [ORBi](https://orbi.uliege.be/handle/2268/318433); [PDF](https://orbi.uliege.be/bitstream/2268/318433/1/fortz-te-infocom00.pdf)

### Inferences
- Multi-path needs differ by domain. Road users want a few meaningfully different routes (diversity and stretch constraints). Networks want load splitting (ECMP over equal-cost shortest paths, set indirectly through weights) or protection (disjoint paths).
- The Fortz-Thorup result is the canonical example of a metaheuristic over a parameter space (link weights) instead of over paths directly.

### Gaps
- Yen 1971 (Management Science 17(11):712–716) and Suurballe 1974 (Networks 4:125–145) have widely cited metadata, but neither was verified here. Treat both as unverified.
- No sources were gathered on SDN routing heuristics, segment routing TE (e.g., Bhatia et al. 2015; Hartert et al. "DEFO" SIGCOMM 2015), or ECMP hash imbalance. These remain open.

## Q4. Communication-network metaheuristics (ACO, GA/PSO) and LEO satellite routing

### Takeaway
AntNet (1998) is the landmark ACO routing algorithm. Mobile agents explore paths and update probabilistic routing tables, and the paper compared AntNet with OSPF, SPF and distributed Bellman-Ford in simulation. In LEO routing (2020–2026), the network is time-varying but predictable. Surveys split approaches into snapshot routing and dynamic routing, with a growing ML/RL-based strand.

### Cited Findings
- Di Caro & Dorigo, "AntNet: Distributed Stigmergetic Control for Communications Networks", JAIR 9:317–365, 1998, DOI 10.1613/jair.530. Concurrent distributed agents solve adaptive routing through stigmergy. Experiments covered real and artificial IP datagram networks with several spatial and temporal traffic patterns, against OSPF, SPF and adaptive Bellman-Ford baselines. — [arXiv 1105.5449](https://arxiv.org/pdf/1105.5449.pdf); [mlanthology](https://mlanthology.org/jair/1998/caro1998jair-antnet)
- Westphal, Han & Li, "LEO Satellite Networking Relaunched: Survey and Current Research Challenges" (arXiv 2310.07646, ITU Journal 2023). Routing splits into snapshot and dynamic approaches. Dynamic routing is needed because each topology snapshot stays stable only briefly. — [arXiv](https://arxiv.org/pdf/2310.07646)
- "Dynamic Routings in Satellite Networks: An Overview" (Sensors, 2022): covers single-layer and multi-layer constellations, with time-varying topology and limited onboard compute and storage. — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9231381/)
- Intelligent routing for LEO networks based on machine learning, a comprehensive survey (Ad Hoc Networks, 2025): conventional terrestrial routing struggles with highly dynamic topologies, resource constraints and multi-objective optimization. — [Lancaster eprints](https://eprints.lancs.ac.uk/id/eprint/232840)
- Elbehiry et al., "Survey on Routing Algorithms for LEO Constellations Network", 2024. — [EKB](https://journals.ekb.eg/article_343800.html)

### Inferences
- Because satellite motion is deterministic, LEO routing is a time-dependent shortest-path problem over a time-expanded or snapshot graph, which connects back to Q1. The stochastic parts are traffic and link failures.
- AntNet-style evaluations are simulation-only and compare against 1990s baselines. Whether ACO still holds an advantage over modern TE (SR/SDN with central optimization) is not shown in the sources collected here.

### Gaps
- No verified sources for GA/PSO QoS multicast routing papers. These would need a targeted search.
- No head-to-head numbers were found for LEO routing (e.g., latency or throughput gains of ML routing over snapshot Dijkstra).

## Q5. Evaluation setups and benchmarks

### Takeaway
Network routing work evaluates on public topologies (Internet Topology Zoo, SNDlib, Rocketfuel) with synthetic or measured demand matrices. Road routing work uses large road graphs (e.g., DIMACS/PTV Europe), with time-dependent profiles where available. Many of the ACO and LEO results are simulation-based with synthetic traffic.

### Cited Findings
- Knight, Nguyen, Falkner, Bowden & Roughan, "The Internet Topology Zoo", IEEE JSAC 29(9):1765–1775, 2011, DOI 10.1109/JSAC.2011.111002. It is built from information operators make public, and its analysis of more than 140 PoP-level networks finds many designs don't match any single obvious generative model. — [PDF](https://matthewroughan.netlify.app/papers/jsac_2011b.pdf)
- A later dataset version lists 261 backbone and regional networks. — [Netzschleuder](https://networks.skewed.de/net/internet_top_pop)
- Fortz & Thorup evaluated on an AT&T-derived backbone and demand matrix plus synthetic topologies. — [PDF](https://orbi.uliege.be/bitstream/2268/318433/1/fortz-te-infocom00.pdf)
- AntNet used simulated real and artificial IP topologies with varied traffic distributions. — [arXiv 1105.5449](https://arxiv.org/pdf/1105.5449.pdf)

### Inferences
- Topology Zoo topologies come without traffic matrices, so studies that use them must generate synthetic demands (e.g., gravity models). Results can be sensitive to that choice, a known validity concern.

### Gaps
- SNDlib (Orlowski et al., Networks 2010) was not retrieved by search. Its metadata and content (topologies with real demand matrices, e.g., Abilene, GÉANT) are unverified here.
- No negative or contradictory empirical findings were collected (e.g., reproductions showing ACO or ML routing gains vanish against tuned baselines). That is an important open gap.
