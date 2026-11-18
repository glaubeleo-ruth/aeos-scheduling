# Heuristic and Speedup Techniques for Classical Shortest-Path Problems

Primary source used: Bast, Delling, Goldberg, Müller-Hannemann, Pajor, Sanders, Wagner, Werneck, "Route Planning in Transportation Networks", arXiv:1504.05140 (2015), DOI 10.48550/arXiv.1504.05140 (an update of MSR-TR-2014-4). Full text was extracted and read. Below it is cited as [Bast2016] — https://arxiv.org/abs/1504.05140

## Foundations (Dijkstra, A*, bidirectional, admissibility, weighted A*, IDA*)

### Takeaway
Dijkstra (label-setting) and A* (Dijkstra with a feasible or consistent potential) are exact. Bidirectional search roughly halves the number of scanned vertices. Every route-planning speedup below is either a better potential (goal direction) or pruning (hierarchy).

### Cited Findings
- On Western Europe (18.0M vertices, 42.5M arcs), a random query in Dijkstra scans 9,326,696 vertices in 2,195,080 µs (about 2.2 s). Bidirectional Dijkstra scans 4,914,804 vertices in 1,205,660 µs. — [Bast2016, Table 1](https://arxiv.org/abs/1504.05140)
- ALT is A* with landmark lower bounds from the triangle inequality, dist(u,t) ≥ dist(u,l) − dist(t,l) and dist(u,t) ≥ dist(l,t) − dist(l,u), taking the maximum over the landmarks. The resulting potential is feasible, so queries stay exact. — [Bast2016 §2.1](https://arxiv.org/abs/1504.05140)
- Rice and Tsotras bound A*'s search space in terms of the underestimation error of the potential. — [Bast2016 §2.8](https://arxiv.org/abs/1504.05140)
- Learned heuristics usually lose admissibility, and with it the suboptimality guarantee. Recent work (arXiv 2509.22626, 2025) studies generalization bounds for learned admissible heuristics. — [arXiv 2509.22626](https://arxiv.org/html/2509.22626v1)

### Inferences
- Theory, from standard textbook results (no fetched source): with a consistent heuristic, A* is equivalent to Dijkstra on reduced costs and expands each node at most once. Weighted A* (f = g + w·h) returns a solution of cost at most w × the optimum.

### Gaps
- I did not verify DOIs in this session for Dijkstra 1959 (believed to be 10.1007/BF01386390, Numer. Math. 1:269–271), Hart–Nilsson–Raphael 1968 (believed to be 10.1109/TSSC.1968.300136), Pohl's weighted A* (1970), or Korf's IDA* (1985, Artificial Intelligence 27(1)). These need checking in Crossref before citation.
- I found no source on IDA* or bounded-suboptimal search (Focal search, EES) specific to road networks. These methods mostly come from AI or grid search, not road routing.

## Route-planning speedups (ALT, Arc Flags, Reach, HH, CH, TNR, HL, CRP) and survey numbers

### Takeaway
No single technique is best. The Pareto front runs from CH (5 min of preprocessing, 0.4 GiB, 110 µs queries) to HL (18.8 GiB, 0.56 µs). CRP trades some query speed for robustness to the metric and customization in under a second, which is why it is used in production (Bing Maps).

### Cited Findings
- Table 1 of the survey covers Western Europe (PTV), travel time, a single thread on an Intel X5680 3.33 GHz, and random queries. Columns are space, preprocessing time, scanned vertices and query time. — [Bast2016, Table 1](https://arxiv.org/abs/1504.05140)
  - CRP: 0.9 GiB, 1:00 h, 2,766 scanned, 1,650 µs
  - Arc Flags: 0.6 GiB, 0:20, 2,646 scanned, 408 µs
  - CH: 0.4 GiB, 0:05, 280 scanned, 110 µs
  - CHASE (CH + Arc Flags): 0.6 GiB, 0:30, 28 scanned, 5.76 µs
  - HLC: 1.8 GiB, 0:50, 2.55 µs
  - TNR: 2.5 GiB, 0:22, 2.09 µs
  - TNR+AF: 5.4 GiB, 1:24, 0.70 µs
  - HL: 18.8 GiB, 0:37, 0.56 µs
  - HL-∞: 17.7 GiB, 60:00, 0.25 µs
  - Full table lookup: 1,208,358.7 GiB (more than 1 PB), 145:30, 0.06 µs
- The survey summarizes: "CRP, CH and Arc Flags use little more space than Dijkstra but are 3–4 orders of magnitude faster." Non-graph methods (HL, TNR) are more than 10^6 times faster than Dijkstra, and HL-∞ is only 5 times slower than a table lookup. — [Bast2016 §3.1](https://arxiv.org/abs/1504.05140)
- Local and long-range queries behave differently. When queries are bucketed by Dijkstra rank, graph-search methods (CH, CRP, Arc Flags) are faster on local queries. TNR must fall back to graph search for local queries, while HL is uniform. — [Bast2016, Fig. 8](https://arxiv.org/abs/1504.05140)
- Realistic setting, Table 2 (turn costs, 12-core preprocessing): — [Bast2016, Table 2](https://arxiv.org/abs/1504.05140)
  - CH with the distance metric: 858 scans, 0.87 ms. With travel time: 280 scans, 0.11 ms. With arc-based turns, preprocessing grows to 0:23 h and 3.14 GiB.
  - CRP is nearly metric-independent: 1.91 ms for distance and 1.65 ms for time. Customization for a new metric takes 0.37 s.
- The survey says CH performance degrades under realistic constraints, while CRP was designed for them. — [Bast2016 §3.1.2](https://arxiv.org/abs/1504.05140)
- ALT works best with well-spaced landmarks near the graph boundary. For a small but noticeable fraction of queries, its speedup over bidirectional Dijkstra is minor. — [Bast2016 §2.1](https://arxiv.org/abs/1504.05140)
- Benchmark instances: Western Europe (PTV) has 18.0M vertices, 42.5M arcs and 13 road categories, with speeds set synthetically to 10·i km/h. TIGER/USA is slightly bigger, undirected, and misses some road segments. Both were used in the 9th DIMACS Challenge. — [Bast2016 §3.1](https://arxiv.org/abs/1504.05140)
- CH: Geisberger, Sanders, Schultes, Delling, "Contraction Hierarchies: Faster and Simpler Hierarchical Routing in Road Networks", WEA 2008, LNCS 5038, pp. 319–333. Nodes are contracted in importance order, adding shortcuts that preserve distances. — [dblp](https://dblp.uni-trier.de/rec/conf/wea/GeisbergerSSD08.html)
- CRP: Delling, Goldberg, Pajor, Werneck, "Customizable Route Planning in Road Networks", Transportation Science 51:566–591 (2017), DOI 10.1287/trsc.2014.0579. It has three phases: metric-independent preprocessing, customization, then query. It is the core of the Bing Maps routing engine. — [MSR page](https://www.microsoft.com/en-us/research/publication/customizable-route-planning/)
- PHAST builds on CH to compute one-to-all trees, and in road networks can be more than an order of magnitude faster than Dijkstra for this. — [Bast2016 §2.7](https://arxiv.org/abs/1504.05140)

### Inferences
- When metrics change often (traffic, user preferences), separator-based CRP or customizable CH are preferable to plain CH. For static, memory-rich settings, HL dominates on query time.

### Gaps
- Original-paper DOIs not verified here: ALT (Goldberg & Harrelson, SODA 2005), Reach (Gutman 2004), Highway Hierarchies (Sanders & Schultes, ESA 2005), TNR (Bast et al., Science 2007), Hub Labels (Abraham et al., SEA 2011), Customizable CH (Dibbelt, Strasser, Wagner, ACM JEA 2016). Their metadata must be checked before citation.
- I did not fetch DIMACS 9th Challenge site numbers or USA-instance tables directly. All figures above are for Western Europe.

## Theory: highway dimension, worst-case vs typical

### Takeaway
Highway dimension h gives polylogarithmic query bounds in h for CH, Reach, HL and TNR. These are proven results conditional on h being small. That road networks have small h is a conjecture backed by experiments, not a proof. Choosing optimal preprocessing (landmarks, partitions, vertex orders, hubs) is NP-hard.

### Cited Findings
- Definition: a graph has highway dimension h if, at every scale r, every shortest path of length at least r can be hit by a set S that has at most h elements in any ball of radius r. — [Bast2016 §2.8](https://arxiv.org/abs/1504.05140)
- Proven bounds hold for undirected graphs with integral lengths and diameter D. Polynomial preprocessing adds O(h log h log D) shortcuts. — [Bast2016 §2.8](https://arxiv.org/abs/1504.05140)
  - Reach and CH queries: O((h log h log D)^2)
  - HL queries: O(h log h log D)
  - Long-range TNR queries: O(h^2)
- A graph with highway dimension h has doubling dimension log(h+1). Together with Kleinberg et al.'s result on landmark triangulation in low-doubling graphs, this explains why ALT works well. — [Bast2016 §2.8](https://arxiv.org/abs/1504.05140)
- The claim that road networks have small h is a conjecture based on experiments. The theory also predicted HL's practical performance before HL was implemented. — [Bast2016 §2.8](https://arxiv.org/abs/1504.05140)
- Journal version: Abraham, Delling, Fiat, Goldberg, Werneck, "Highway Dimension and Provably Efficient Shortest Path Algorithms", J. ACM 63(5):41:1–41:26 (2016), DOI 10.1145/2985473. The conference version appeared at SODA 2010. — [dblp](https://dblp.org/rec/journals/jacm/AbrahamDFGW16)
- Negative and hardness results: — [Bast2016 §2.8](https://arxiv.org/abs/1504.05140)
  - Optimal landmarks for ALT are NP-hard to choose, as are the partition for Arc Flags, the vertex order for CH and the hubs for HL.
  - Minimizing the number of CH shortcuts is APX-hard.
  - Most techniques are hardly faster than Dijkstra on some other graph classes. Speedups on real roads exceed those on planar graphs or grids.

### Inferences
- In the final report, keep two things separate: the conditional theorems in terms of h, and the empirical observation that h is small and queries are fast on road data.

### Gaps
- I found no measured value of h for real continental networks. The survey only cites experimental support.

## Recent work 2020–2026 (learned heuristics, TD-CH, negatives)

### Takeaway
Learned A* heuristics come mostly from grid and robotics planning. They usually give up admissibility and are not competitive with CH or HL on road networks. I found no 2020–2026 paper that beats CH or HL on DIMACS road instances using learning.

### Cited Findings
- Learning heuristics for A* via neural algorithmic reasoning (arXiv 2204.08938, 2022). — [arXiv](https://arxiv.org/abs/2204.08938)
- SLOPE (arXiv 2406.04935, 2024) learns a node's distance from the optimal path, rather than cost-to-go, to prune expansions. — [arXiv](https://arxiv.org/html/2406.04935v1)
- TransPath (Kirilenko et al., 2023) uses transformer-learned heuristics for grid pathfinding. It is cited by UPath (arXiv 2602.23789, 2026), a universal heuristic predictor for grids. — [arXiv 2602.23789](https://arxiv.org/html/2602.23789v1)
- Learned admissible heuristics with generalization bounds (arXiv 2509.22626, 2025) note that learned heuristics typically lose admissibility. — [arXiv](https://arxiv.org/html/2509.22626v1)
- Time-dependent CH: Batz, Geisberger, Sanders, Vetter, "Minimum time-dependent travel times with contraction hierarchies", ACM JEA (2013), DOI 10.1145/2444016.2444020. An earlier version is arXiv 0804.3947 (2008). — [KIT](https://ae.iti.kit.edu/2140.php)

### Inferences
- In the report, present learned heuristics as a grid and robotics trend whose evidence is not comparable to road-network speedups.

### Gaps
- I did not search 2020–2026 algorithm-engineering work on road networks: CATCHUp and other TD-CH successors (Strasser et al.), CCH updates, or OSM-based benchmarks such as RoutingKit and OSRM measurements. This was due to the tool-call budget. Searching these is recommended.
- I found no OSM-graph benchmark numbers in this session.
