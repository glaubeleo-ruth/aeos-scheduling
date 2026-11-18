# Heuristics and Metaheuristics for Constrained and Multi-Objective Path Problems (RCSP/SPPRC/ESPPRC, QoS routing, bi-objective SP)

Note on method: this pass ran 9 web searches and did not fetch full texts. Metadata (DOIs, venues) below was confirmed against indexed records. Performance claims come from abstracts or citing papers, and each one is marked as such. Items I know from background but did not verify in this pass are listed under Gaps, not presented as findings.

## Complexity: NP-hardness, Pareto-set size, FPTAS

### Takeaway
The constrained shortest path (CSP/RCSP, one resource) is NP-hard. The restricted shortest path admits an FPTAS (Hassin 1992), and Lorenz & Raz (2001) improved its running time to O(|E| n (log log n + 1/ε)). Pareto sets in multi-objective shortest path can be exponentially large. I could not verify the original source for that claim (Hansen 1980) in this pass.

### Cited Findings
- The delay-constrained least-cost (DCLC) problem, also called CSP, is described as NP-hard in the QoS-routing literature — [cs.ou.edu copy of QoS routing paper](https://cs.ou.edu/%7Ethulasi/Misc/01366309.pdf); [IEEE Xplore 4276447](https://ieeexplore.ieee.org/document/4276447)
- Lorenz & Raz, "A simple efficient approximation scheme for the restricted shortest path problem," *Operations Research Letters* 28(5):213–219, 2001, DOI 10.1016/S0167-6377(01)00069-4. Their FPTAS runs in O(|E|·n·(log log n + 1/ε)), which is described as a factor-n improvement over Hassin's original FPTAS — [dblp](https://dblp.org/rec/journals/orl/LorenzR01); [Nokia Bell Labs listing](https://www.nokia.com/bell-labs/publications-and-media/publications/simple-efficient-approximation-scheme-for-the-restricted-shortest-path-problem)
- Ergun et al. later reached O(nm/ε) on DAGs, and further improved schemes exist — [arXiv 1711.00284, "Improved Approximation Schemes for the RSP Problem"](https://arxiv.org/pdf/1711.00284)
- Hernández et al. (2020) motivate their work on bi-objective search with the cost of Pareto-set computation, and they identify dominance checks as the main bottleneck — [ICAPS 2020 OJS](https://ojs.aaai.org/index.php/ICAPS/article/view/6655)

### Inferences
- Theory and practice separate cleanly. The FPTAS results are polynomial but are rarely the fastest exact-in-practice methods. Benchmarks are dominated by label-setting, pulse, and A*-style methods (next section).
- ESPPRC adds elementarity, which makes it strongly NP-hard. That is why pricing relies on heuristic labeling plus relaxations. The strong-NP-hardness claim comes from background knowledge and was not verified in this pass.

### Gaps
- Not verified in this pass: Hansen 1980 (exponential Pareto sets, Lecture Notes in Economics and Mathematical Systems 177) and Hassin 1992 (*Mathematics of Operations Research* 17(1), FPTAS). Both are canonical, but their DOIs and pages were not checked.
- I found no source in this pass for the strong NP-hardness proof of ESPPRC with negative cycles (commonly attributed to Dror 1994).

## Exact and label-based baselines

### Takeaway
The current baselines are: bidirectional bounded DP (Righini & Salani 2006) for ESPPRC pricing; the pulse algorithm and bidirectional pulse (Lozano, Medaglia et al.) for CSP; NAMOA* (Mandow & Pérez de la Cruz, JACM 2010) for multi-objective A*; BOA* (Hernández et al., ICAPS 2020) for bi-objective search; and, from 2022 onward, A*-based WCSPP/RCSP solvers (Ahmadi et al.) that report orders-of-magnitude speedups.

### Cited Findings
- Righini & Salani, "Symmetry helps: Bounded bi-directional dynamic programming for the ESPPRC," *Discrete Optimization* 3(3):255–273, 2006, DOI 10.1016/j.disopt.2006.05.007. It was tested as a pricing subproblem for CVRP, VRP with distribution and collection, and CVRPTW — [UNIMI record](https://expertise.unimi.it/resource/item/91121); [dblp](https://dblp.uni-trier.de/rec/bibtex/journals/disopt/RighiniS06)
- Later literature calls bidirectional DP a "quasi-standard" for SPPRCs with general resource extension functions, often better than monodirectional labeling — [EJOR 261(2):530–539, 2017 (RePEc)](https://econpapers.repec.org/RePEc:eee:ejores:v:261:y:2017:i:2:p:530-539)
- Righini & Salani applied bounded bidirectional DP with decremental state-space relaxation (DSSR) to the orienteering problem with time windows (OPTW) — [AIR UNIMI OPTW paper](https://air.unimi.it/retrieve/dfa8b98e-5106-748b-e053-3a05fe0a3a96/optw.pdf)
- Pulse framework: Duque, Lozano & Medaglia, "Solving the orienteering problem with time windows via the pulse framework," *Computers & OR*, 2015, DOI 10.1016/j.cor.2014.08.019 — [search record](https://www.x-mol.com/paper/1275289899511607296)
- Bidirectional pulse: Cabrera, Medaglia, Lozano & Duque, "An exact bidirectional pulse algorithm for the constrained shortest path," *Networks*, 2020, DOI 10.1002/net.21960 — [BL catalog](https://eld.bl.uk/catalog/100157283227_0x000001); [X-MOL](https://www.x-mol.com/paper/1275289899511607296)
- NAMOA*: Mandow & Pérez-de-la-Cruz, "Multiobjective A* search with consistent heuristics," *J. ACM* 57(5):27, 2010, DOI 10.1145/1754399.1754400. It is proven optimal among admissible MO search algorithms under consistent heuristics. It extends Stewart & White's MOA* (*JACM* 38(4), 1991) — [dblp](https://dblp.uni-trier.de/rec/journals/jacm/MandowP10.html); [unpaywall](https://unpaywall.org/10.1145%2F1754399.1754400)
- BOA*: Hernández Ulloa, Yeoh, Baier, Zhang, Suazo & Koenig, "A Simple and Fast Bi-Objective Search Algorithm," ICAPS 2020, 30(1):143–151, DOI 10.1609/icaps.v30i1.6655. Its dominance checks take constant time, where earlier algorithms take linear time. The authors report it running an order of magnitude or more faster than NAMOA*, NAMOA*dr, Bi-Objective Dijkstra, and bidirectional BOD on road maps — [ICAPS OJS](https://ojs.aaai.org/index.php/ICAPS/article/view/6655); [NSF PAR](https://par.nsf.gov/servlets/purl/10193992)
- Ahmadi, Tack, Harabor, Kilby & Jalili, "Enhanced Methods for the Weight Constrained Shortest Path Problem," arXiv 2207.14744, 2022, later published in *Networks* (2024). It is an exact A*-based WCSPP solver that builds on bi-objective search techniques — [arXiv](https://arxiv.org/pdf/2207.14744)
- Ahmadi, Raith & Jalili, NWRCA* (arXiv 2503.11037, 2025; ESA 2025 version titled "A Fast and Simple Algorithm for the RCSP Problem"). It handles negative weights without negative cycles. The authors report it is "several orders of magnitude" faster than ERCA* and RCBDA* on hard instances (self-reported) — [arXiv](https://arxiv.org/html/2503.11037v1); [ESA 2025 LIPIcs](https://drops.dagstuhl.de/storage/00lipics/lipics-vol351-esa2025/html/LIPIcs.ESA.2025.97/LIPIcs.ESA.2025.97.html)
- DIMACS 9th Challenge road graphs (e.g., Rome, SF Bay) are a common RCSP benchmark source — [arXiv 1504.07880](https://arxiv.org/pdf/1504.07880)

### Inferences
- For a prize-collecting path with time windows on a time-expanded network, the closest exact baselines are OPTW solvers: pulse (Duque et al. 2015) and bidirectional DP with DSSR (Righini & Salani). These are natural comparators for the project's path-based MIP and ALNS. On a time-expanded DAG, time is encoded in the nodes, so labels only need to track prize and any remaining resources, and elementarity is automatic when each target appears once per time layer. This last point is my reasoning, not something from a source.
- Speedups across papers (BOA*, NWRCA*) are self-reported against each group's own reimplementations of competitors. Treat cross-paper comparisons with caution.

### Gaps
- Not verified in this pass: the original Lozano & Medaglia 2013 pulse paper (*Computers & OR* 40(1)), its DOI, and Irnich & Desaulniers' 2005 SPPRC survey chapter (in *Column Generation*, Springer). Both are widely cited, but their metadata was not checked.
- I found no independent head-to-head benchmark across pulse, bidirectional labeling, and A*-based RCSP.
- Santos et al. instances: none found in this pass.

## Heuristics: Lagrangian (Handler–Zang, LARAC), k-shortest paths, heuristic labeling, pricing heuristics

### Takeaway
Lagrangian relaxation of the side constraint is the classic heuristic and bounding approach. Handler & Zang (1980) closed the duality gap with k-shortest-path enumeration, and LARAC (Jüttner et al.) is the standard polynomial QoS-routing variant. Plain k-shortest-path enumeration (Yen) works only when the gap is small.

### Cited Findings
- Handler & Zang, "A dual algorithm for the constrained shortest path problem," *Networks* 10(4):293–309, 1980, DOI 10.1002/net.3230100403. It uses Lagrangian relaxation of a single knapsack-type constraint and was compared with the classical k-th shortest path approach. That approach is impractical when the final k is large. A secondary source (Dumitrescu & Boland) says the Lagrangian method was substantially faster, sometimes by orders of magnitude — [researchr](https://researchr.org/publication/HandlerZ80/bibtex); [TAU CRIS](https://cris.tau.ac.il/en/publications/a-dual-algorithm-for-the-constrained-shortest-path-problem-2/)
- LARAC: Jüttner, Szviatovski, Mécs & Rajkó, "Lagrange relaxation based method for the QoS routing problem." It finds the optimal multiplier for the aggregated cost c + λd, is proven polynomial, and is efficient in practice. Strong polynomiality is credited to Jüttner in later work — [IEEE Xplore](https://ieeexplore.ieee.org/document/4276447); [QoS routing paper](https://cs.ou.edu/%7Ethulasi/Misc/01366309.pdf). The venue is commonly given as IEEE INFOCOM 2001, but I did not confirm it in this pass.
- A 2021 modified LARAC for SDN cuts Dijkstra calls by up to 20% — [KFUPM "Bootstrapped LARAC"](https://pure.kfupm.edu.sa/en/publications/bootstrapped-larac-algorithm-for-fast-delay-sensitive-qos-provisi/)

### Inferences
- In column generation for VRP and scheduling, the usual practice is heuristic pricing first: relaxed dominance, bounded label counts, or ng-route and DSSR relaxations, followed by exact ESPPRC only when the heuristic pricing finds no negative reduced-cost column. This is background knowledge and was not verified here. The point for the project: an ALNS or greedy can serve as the "heuristic pricer" for a path-based MIP.

### Gaps
- Not verified in this pass: Yen 1971 (*Management Science* 17(11)) metadata, and quantitative results for heuristic dominance relaxation.

## Metaheuristics (GA, ACO, PSO, tabu, VNS, ALNS, NSGA-II/MOEA/D)

### Takeaway
Metaheuristics for constrained and multi-objective shortest path are mostly tested on small networks. The comparisons are usually against other heuristics (e.g., weighted-sum GA), not exact Pareto fronts. Only a few studies (e.g., Weise & Mostaghim 2022) compare against true fronts. Because polynomial-ish exact and label methods are strong for path problems, metaheuristics rarely beat them on pure SP variants. Metaheuristics pay off when the path problem is embedded in a harder problem, such as orienteering or VRP.

### Cited Findings
- NSGA-II applied to multi-objective shortest-path routing (Chitra et al.). The authors claim it converges "near the true Pareto-optimal set" on a sample network, but they compared only against a weighted-sum GA — [Inderscience](https://www.inderscience.com/filter.php?aid=42384)
- Weise & Mostaghim (2022) built true Pareto fronts for a multi-objective pathfinding benchmark and compared an exact approach against their metaheuristic using a combined runtime and quality indicator — [Natural Computing, DOI 10.1007/s11047-022-09908-z](https://springerlink.bibliotecabuap.elogim.com/content/pdf/10.1007/s11047-022-09908-z.pdf)
- Exact Martins's algorithm versus NSGA-II on time-dependent multimodal networks. The available excerpt does not report the gap — [UTB catalog record](https://vufind-test.katalog.k.utb.cz/SummonRecord/FETCH-LOGICAL-i90t-990d75bc35c5d7b0ce11f565a78f84c418b18b765096322e598de3da7ce100803)
- NSGA-II crowding distance has known weaknesses, such as poor coverage near the anchor points and difficulty with many objectives — [arXiv 2407.17687](https://arxiv.org/pdf/2407.17687); [arXiv 2505.01323](https://arxiv.org/pdf/2505.01323)

### Inferences
- Contradiction to flag: metaheuristic papers claim near-Pareto convergence, while exact bi-objective search (BOA*) computes full fronts on large road maps. The metaheuristic claims usually rest on small instances and weak baselines.
- For the satellite scheduling project, ALNS is justified because the problem is orienteering-like (prize-collecting, TW, possibly multiple satellites), not a plain RCSP. It should be benchmarked against an exact OPTW or label-based solver on the time-expanded DAG, or against the MIP, and the optimality gap should be reported.

### Gaps
- I did not find quantitative ACO, PSO, tabu, or VNS results against exact baselines for RCSP in this pass. I also did not find MOEA/D applied specifically to bi-objective SP with gaps to the exact front.

## 2020–2026 advances and benchmarks

### Takeaway
The recent action is in AI/heuristic-search venues (ICAPS, SoCS, AAAI, ESA): BOA* and its successors, A*-based WCSPP/RCSP solvers (Ahmadi et al. 2022–2025), and bidirectional pulse (2020). Benchmarks mostly use DIMACS road networks with a second cost as the resource.

### Cited Findings
- BOA* (ICAPS 2020), road-map experiments — [ICAPS](https://ojs.aaai.org/index.php/ICAPS/article/view/6655)
- Bidirectional pulse (*Networks* 2020) — [BL catalog](https://eld.bl.uk/catalog/100157283227_0x000001)
- WCSPP enhanced A* (2022, *Networks* 2024) and NWRCA* (2025, ESA 2025) — [arXiv 2207.14744](https://arxiv.org/pdf/2207.14744); [arXiv 2503.11037](https://arxiv.org/html/2503.11037v1)
- A theoretical study of multi-objective heuristic search appeared at IJCAI 2024 — [IJCAI 2024](https://ijcai.org/proceedings/2024/776)

### Inferences
- If the project needs a bi-criteria view (e.g., prize vs. energy or slew time), BOA*-style search on the time-expanded DAG is a cheap exact way to produce the Pareto front for a single satellite.

### Gaps
- Not verified in this pass: EMOA*, BOBA*, and multi-objective work after 2021 (Ren et al., Zhang et al.); the specific DIMACS instances used in Ahmadi 2022; Santos et al. benchmark sets.
