# Learning-based and Hybrid Advances for Network Path/Routing Optimization (2020–2026)

Note on evidence: unless marked "independent", performance numbers below are the **authors' own claims**. Items marked [unverified] came from background knowledge and were not confirmed by search in this session.

## Q1. Learned heuristics, GNN routing, DRL for TE, and neural CO solvers vs. classical heuristics (LKH/HGS)

### Takeaway
Learning has three main uses here: (a) guiding classical search, as in Neural A* and TransPath; (b) fast surrogate models or allocators for networks, as in RouteNet, DRL+GNN and Teal; and (c) end-to-end constructive solvers for TSP/VRP, as in AM and POMO. Hybrid designs (learning plus search, optimization or ADMM) report the strongest results. On classic VRP, the independent Routing Arena benchmark still finds HGS the clear winner.

### Cited Findings
**Learned heuristics for path search**
- Neural A* (Yonetani et al., ICML 2021, arXiv 2009.07476, PMLR v139 pp. 12029–12039) works in two stages. An encoder produces a guidance map, and a differentiable A* is then trained end to end to imitate expert paths (imitation learning). The authors claim a better trade-off between search optimality and efficiency than prior data-driven planners. — [arXiv](https://arxiv.org/abs/2009.07476); [ICML](https://icml.cc/virtual/2021/spotlight/9056)
- TransPath (Kirilenko et al., AAAI 2023, DOI 10.1609/aaai.v37i10.26465, arXiv 2212.11730) learns two things with transformers: a correction factor on top of an instance-independent heuristic, and a path-probability map. Used inside Focal Search, it keeps a bounded-suboptimality guarantee. The authors claim up to 4x less A* effort, with costs less than 0.3% above optimal on average. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26465); [arXiv](https://arxiv.org/abs/2212.11730)

**GNN-based network modeling and routing**
- RouteNet (Rusek et al., IEEE JSAC 38(10):2260–2270, 2020, DOI 10.1109/JSAC.2020.3000405, arXiv 1910.01508) is a GNN that predicts per-source/destination delay, jitter and loss. The authors claim it generalizes to unseen topologies, routing and traffic, with a worst-case mean relative error of 15.4%. They use it as a surrogate model for routing optimization. Follow-ups include RouteNet-Erlang and RouteNet-Fermi. — [arXiv](https://arxiv.org/abs/1910.01508)
- DRL+GNN (Almasan et al., Computer Communications 196:184–194, 2022, DOI 10.1016/j.comcom.2022.09.029, arXiv 1910.07421) states the main problem plainly: standard DRL routing agents built on fully connected networks fail on topologies they were not trained on. The GNN-based agent is evaluated on 180 synthetic and 232 real unseen topologies, and the authors claim it beats the baselines. — [arXiv](https://arxiv.org/abs/1910.07421); [UPC](https://upcommons.upc.edu/entities/publication/7b23157c-0058-4081-8b43-dd9b060a2482)

**DRL and learning-accelerated traffic engineering**
- Teal (Xu et al., SIGCOMM 2023, pp. 378–393, arXiv 2210.13763) uses a GNN for flow representation, multi-agent RL to allocate each demand, and an ADMM step to fix constraint violations. On Microsoft's WAN (more than 1,700 nodes), the authors claim 6–32% more satisfied demand and 197–625x speedups over other TE acceleration schemes. Microsoft's traffic data is proprietary, so the public code uses B4 topology with Yates traffic. — [arXiv](https://arxiv.org/abs/2210.13763); [MSR](https://www.microsoft.com/en-us/research/publication/teal/)
- DOTE (Perry et al., NSDI 2023, Best Paper, arXiv 2303.00735) learns directly from historical demands and skips explicit demand prediction. The authors claim TE quality close to an infeasible omniscient oracle, with lower runtimes. — [USENIX](https://www.usenix.org/conference/nsdi23/presentation/perry)

**Learning to solve routing problems**
- Attention Model (Kool, van Hoof, Welling, ICLR 2019, arXiv 1803.08475) [arXiv ID confirmed only indirectly, via citing papers] is trained with REINFORCE and a greedy-rollout baseline. It is the base architecture that POMO extends. — [POMO paper](https://arxiv.org/abs/2010.16011)
- POMO (Kwon et al., NeurIPS 2020, arXiv 2010.16011) generates multiple rollouts from different start nodes and uses a shared baseline. The authors claim a 0.14% optimality gap on TSP100 and more than 10x faster inference than earlier neural methods. It was tested on TSP, CVRP and knapsack. — [arXiv](https://arxiv.org/abs/2010.16011); [NeurIPS](https://papers.nips.cc/paper_files/paper/2020/file/f231f2107df69eab0a3862d50018a9b2-Paper.pdf)
- **Independent benchmark:** Routing Arena (arXiv 2310.04140) compares neural solvers against LKH, FILO and HGS. It finds HGS the clear overall winner for CVRP in both the fixed-budget and anytime settings, and recommends hybridizing neural methods with OR methods. — [arXiv](https://arxiv.org/abs/2310.04140)
- Some 2025 papers claim neural solvers beat HGS at very large scale. One example is arXiv 2503.03137, trained on 100-node instances, which claims to beat HGS on CVRP50K/100K with greedy decoding. These claims come from the authors, and the outcome depends on the HGS time budget. — [arXiv](https://arxiv.org/abs/2503.03137)

### Inferences
- Methods that keep a classical solver in the loop hold up best. Examples are Focal Search in TransPath, ADMM in Teal, and RouteNet used as a surrogate model. Their advantage is speed at near-optimal quality, not better final solutions.
- For pure shortest-path queries on road networks, I found no learned method that has been shown to beat Contraction Hierarchies or Transit Node Routing. CH answers continental-scale queries in roughly 10^2 microseconds ([ICS'25 CH paper](https://www.cs.ucr.edu/~ygu/papers/ICS25/ch.pdf)). Learning therefore targets settings without such preprocessing, such as grids or images, dynamic networks, and multi-commodity TE.

### Gaps
- I did not confirm a peer-reviewed independent replication of Teal or DOTE. One SIGCOMM/HotNets critique of ML-based TE is said to exist, but I could not retrieve it.
- My search found no paper that directly benchmarks learned heuristics against CH on DIMACS road graphs.
- The DRL-TE paper (Xu et al., INFOCOM 2018) is before 2020 and was not verified in this session.

## Q2. LLM-driven heuristic design (FunSearch, EoH, ReEvo) for routing/path problems

### Takeaway
Since 2024, LLMs have been used to evolve code heuristics inside evolutionary loops. The main benchmarks are combinatorial problems such as bin packing, TSP and CVRP. In these papers the LLM designs heuristic components, such as guided local search penalties or ACO priors; it does not replace the solver. All performance claims are by the authors, and they are still recent.

### Cited Findings
- EoH (Liu et al., ICML 2024 Oral, arXiv 2401.02051) evolves natural-language "thoughts" together with code, using the LLM as crossover and mutation operators. The authors claim it needs far fewer LLM queries than FunSearch on online bin packing and finds better heuristics. They also describe FunSearch as needing "a very large amount of computational resources". — [arXiv](https://arxiv.org/abs/2401.02051); [GitHub](https://github.com/FeiLiu36/EoH)
- ReEvo (Ye et al., NeurIPS 2024, arXiv 2402.01145) adds LLM "reflections" as verbal gradients in the evolutionary loop. The authors report experiments on 12 COP settings covering 5 algorithm types (including heuristics for GLS, ACO and neural solvers) and 6 problem classes, including TSP and CVRP. They claim results that are state of the art or competitive, plus better sample efficiency than earlier LLM hyper-heuristics. — [arXiv](https://arxiv.org/abs/2402.01145); [code](https://github.com/ai4co/LLM-as-HH)
- FunSearch (Romera-Paredes et al., Nature 2023/2024) is the precursor that EoH positions itself against. — [EoH paper](https://arxiv.org/abs/2401.02051) [the Nature DOI 10.1038/s41586-023-06924-6 is unverified]

### Inferences
- These methods suit a project that already has a solver skeleton, such as ALNS or GLS, because the LLM can generate operators or scoring rules for it. The cost is LLM queries during offline design, not at runtime.

### Gaps
- I found no LLM-heuristic paper specifically on network routing or TE (as opposed to TSP/VRP).
- I did not verify any independent replication of the ReEvo or EoH gains.

## Q3. Benchmarks and metrics

### Takeaway
Each community uses different benchmarks. Pathfinding uses grid maps, often from MovingAI, and reports nodes expanded and suboptimality. Network ML uses synthetic and real topologies (RouteNet datasets, Topology Zoo-style real topologies) and reports relative error, satisfied demand and runtime. Neural CO uses TSP/VRP instances (TSPLIB, CVRPLIB) and reports gap to the best-known solution, inference time and size generalization. Multi-objective work uses hypervolume.

### Cited Findings
- Neural CO papers commonly take reference HGS and LKH-3 numbers from Vidal (2022) and report gaps against best-known solutions, so their conclusions depend on those reference runs. — [arXiv 2401.06979](https://arxiv.org/abs/2401.06979)
- TransPath reports reduced A* computational effort (expansions) and solution cost relative to optimal. — [arXiv](https://arxiv.org/abs/2212.11730)
- RouteNet reports mean relative error of delay, jitter and loss predictions on unseen topologies. — [arXiv](https://arxiv.org/abs/1910.01508)
- Teal reports satisfied demand and computation time on a production WAN topology (more than 1,700 nodes) and on public B4 with Yates traffic. — [MSR](https://www.microsoft.com/en-us/research/publication/teal/)
- PMOCO (Lin, Yang, Zhang, ICLR 2022, arXiv 2203.15386) uses hypervolume because the true Pareto set is unknown. It was tested on multi-objective TSP, VRP and knapsack. — [arXiv](https://arxiv.org/abs/2203.15386)
- For classical road-network speedup techniques, the standard metrics are query time and preprocessing time. For example, CH on the North America road network (87M vertices) has roughly 79–317 microsecond queries and preprocessing from about 23 seconds to about 41 minutes, depending on the implementation. — [ICS'25](https://www.cs.ucr.edu/~ygu/papers/ICS25/ch.pdf)

### Inferences
- When comparing learned and classical methods fairly, report wall-clock time on the same hardware, including GPU vs CPU. Count training time and preprocessing time separately. Report gap against a strong baseline given an equal time budget, plus generalization to sizes and topologies not seen in training.

### Gaps
- I did not confirm in this session which specific learning papers use DIMACS 9th challenge graphs, SNDlib or Topology Zoo. Their usage is widely known but was not verified per paper.
- I did not confirm that TransPath uses MovingAI maps.

## Q4. Critical findings: generalization failures, unfair comparisons, learned methods lagging classical baselines

### Takeaway
There is consistent evidence that neural routing solvers generalize poorly beyond their training distribution and size, and that evaluation protocols overstate progress. Strong OR baselines, especially HGS, remain the best choice for VRP under fair time budgets.

### Cited Findings
- Joshi et al. (Constraints 27:70–98, 2022, DOI 10.1007/s10601-022-09327-y, arXiv 2006.07054; CP 2021) find that end-to-end neural TSP solvers are "intractable and inefficient beyond a few hundreds of nodes". Their controlled experiments show that extrapolating to larger instances requires rethinking the neural CO pipeline. — [arXiv](https://arxiv.org/abs/2006.07054); [Cambridge](https://www.repository.cam.ac.uk/handle/1810/337764)
- Routing Arena (independent benchmark) finds that HGS dominates neural solvers on CVRP in both the fixed-budget and anytime settings. — [arXiv](https://arxiv.org/abs/2310.04140)
- A 2026 survey (arXiv 2602.21761) proposes a generalization-focused evaluation pipeline. Under that pipeline, many neural routing solvers are beaten by simple construction heuristics such as nearest neighbor and random insertion. — [arXiv](https://arxiv.org/abs/2602.21761)
- arXiv 2602.16012 (2026) argues that long post-search runs distort how generalization is evaluated, so it compares all methods with greedy decoding. Its reported numbers on CVRP-100 are about 0.556% for LKH-3 and 5.00% for its own neural method under greedy decoding. — [arXiv](https://arxiv.org/abs/2602.16012)
- Almasan et al. state that DRL routing agents built on non-graph networks fail on unseen topologies. This motivated the move to GNNs. — [arXiv](https://arxiv.org/abs/1910.07421)

### Inferences
- The most defensible use of ML in a routing/OPT project is as an accelerator or guide inside a classical method. Examples are learned operator selection in ALNS, warm starts for MIP, and LLM-designed heuristics evaluated against a strong baseline at equal wall-clock time. Replacing a well-tuned metaheuristic with ML is much harder to defend.
- Speedup claims such as Teal's 197–625x are relative to LP-based or acceleration baselines on GPUs. They should not be read as a quality gain over the optimal solution.

### Gaps
- I found no independent replication of the Teal or DOTE claims.
- I did not retrieve a dedicated critique of RL-based traffic engineering.
