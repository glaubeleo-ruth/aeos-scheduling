# Metaheuristics for Path/Routing Optimization: Evidence Quality and Methodology Debates

Evidence labels used throughout: **[THEOREM]** = proven mathematical result; **[EMPIRICAL-REPLICATED]** = empirical finding supported across multiple studies or a meta-analysis; **[EMPIRICAL-SINGLE]** = one study; **[OPINION]** = position/critique paper.
All DOIs below were checked against Crossref metadata (title, venue, year, authors) on 2026-11-17. Where a specific number comes from my background knowledge of the paper rather than a fetched abstract, it is marked "(not re-verified from full text)".

## Q1. Core mechanisms, per-iteration cost, and convergence/runtime theory

### Takeaway
Convergence theorems for SA and ACO are asymptotic "probability-1 eventually" results that say nothing about practical speed; the rigorous runtime results that do exist for shortest paths show EAs/ACO solve the (polynomial) shortest-path problem in polynomial but far-from-Dijkstra time, i.e. the theory supports "they work in principle", not "they are competitive".

### Cited Findings
- [THEOREM] SA: Hajek (1988) gave necessary and sufficient conditions on logarithmic cooling schedules (T_k = c / log k, with c at least the depth of the deepest non-global local minimum) for convergence in probability to the global optimum set. Such schedules are far slower than those used in practice. — [Hajek 1988, Math. Oper. Res. 13(2), doi:10.1287/moor.13.2.311](https://doi.org/10.1287/moor.13.2.311)
- Original SA formulation for combinatorial optimization (Metropolis acceptance + cooling); per-iteration cost = one neighbor evaluation (often O(1) delta evaluation for routing moves). — [Kirkpatrick, Gelatt, Vecchi 1983, Science, doi:10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671)
- [THEOREM] ACO: Gutjahr (2000) proved convergence of the Graph-based Ant System to the optimal solution with probability arbitrarily close to 1 under parameter conditions. — [Gutjahr 2000, FGCS, doi:10.1016/S0167-739X(00)00044-3](https://doi.org/10.1016/S0167-739X(00)00044-3)
- [THEOREM] Gutjahr (2002) gave ACO variants (time-dependent evaporation / pheromone lower bounds) with convergence with probability 1 to the optimum. — [Gutjahr 2002, IPL, doi:10.1016/S0020-0190(01)00258-7](https://doi.org/10.1016/S0020-0190(01)00258-7)
- [THEOREM] Stützle & Dorigo (2002) gave a short proof that ACO with a pheromone lower bound τ_min (e.g. MAX-MIN Ant System) finds the optimum with probability → 1 ("convergence in value"), noting this is a weak guarantee similar to random search. — [Stützle & Dorigo 2002, IEEE TEVC, doi:10.1109/TEVC.2002.802444](https://doi.org/10.1109/TEVC.2002.802444)
- [THEOREM] EAs on single-source shortest paths: Scharnow, Tinnefeld & Wegener analyzed a (1+1) EA on SSSP, showing a polynomial expected optimization time with a multi-objective-style fitness (single-objective formulations can produce plateaus/traps) — expected O(n^3) evaluations (not re-verified from full text). — [Scharnow, Tinnefeld, Wegener 2004, J. Math. Model. Algorithms, doi:10.1023/B:JMMA.0000049379.14872.f5](https://doi.org/10.1023/B:JMMA.0000049379.14872.f5)
- [THEOREM] Crossover provably helps for all-pairs shortest path: a GA with crossover has asymptotically lower expected optimization time than mutation-only EAs (approx. O(n^3.25 log^0.25 n) vs Θ(n^4); not re-verified from full text). — [Doerr, Happ, Klein 2012, TCS, doi:10.1016/j.tcs.2010.10.035](https://doi.org/10.1016/j.tcs.2010.10.035)
- [THEOREM] ACO on shortest paths: first running-time analysis of an ACO (n-ANT) for SSSP in directed acyclic/general graphs. — [Attiratanasunthron & Fakcharoenphol 2008, IPL, doi:10.1016/j.ipl.2007.08.013](https://doi.org/10.1016/j.ipl.2007.08.013)
- [THEOREM] Improved/tight ACO bounds for SSSP and all-pairs; and an ACO for stochastic shortest paths where noisy edge weights can make the ant system fail or need exponential time unless designed carefully. — [Sudholt & Thyssen 2012, J. Discrete Algorithms, doi:10.1016/j.jda.2011.06.002](https://doi.org/10.1016/j.jda.2011.06.002); [Sudholt & Thyssen, Algorithmica (online 2011), doi:10.1007/s00453-011-9606-2](https://doi.org/10.1007/s00453-011-9606-2)
- [THEOREM] Multi-objective shortest path (NP-hard in general): a simple EA achieves a (1+ε)-approximation of the Pareto front in expected pseudo-polynomial time, comparable to an FPRAS-type guarantee. — [Horoba 2010, Evolutionary Computation, doi:10.1162/evco_a_00014](https://doi.org/10.1162/evco_a_00014)
- [THEOREM] PSO: runtime analysis of binary PSO (e.g., on OneMax, Θ(n log n)-type bounds). — [Sudholt & Witt 2010, TCS, doi:10.1016/j.tcs.2010.03.002](https://doi.org/10.1016/j.tcs.2010.03.002)
- [THEOREM, tool] Drift analysis is the standard tool for such lower bounds. — [Oliveto & Witt 2011, Algorithmica, doi:10.1007/s00453-010-9387-z](https://doi.org/10.1007/s00453-010-9387-z)

### Inferences
- Per-iteration costs (standard knowledge, not cited to a single source): SA/tabu/VNS = one or a neighborhood of move evaluations (tabu scans the whole neighborhood, O(|N|) per iteration); GA = population × (crossover+repair+evaluation); ACO = m ants × O(n·deg) solution construction; ALNS = destroy+repair (repair often greedy/regret insertion, O(q·n) or worse).
- All proven runtimes for SSSP by EAs/ACO are polynomially worse than Dijkstra's O(m + n log n); the theory community uses SSSP as an analyzable testbed, not as a recommended application.

### Gaps
- No convergence theory exists for ALNS's adaptive operator selection specifically (I found none).
- Tabu search and VNS convergence results exist (e.g., Glover/Hanafi for tabu with memory) but were not verified here.

## Q2. ALNS (Ropke & Pisinger 2006) and whether adaptivity matters

### Takeaway
A formal meta-analysis finds the adaptive operator-weighting layer contributes only ~0.14% objective improvement on average; most of ALNS's power comes from the large-neighborhood destroy/repair operators and the acceptance criterion.

### Cited Findings
- ALNS introduced for PDPTW: multiple destroy/repair heuristics selected by roulette wheel with weights adapted by segment scores, wrapped in SA-style acceptance. — [Ropke & Pisinger 2006, Transportation Science 40(4), doi:10.1287/trsc.1050.0135](https://doi.org/10.1287/trsc.1050.0135)
- [EMPIRICAL-REPLICATED, meta-analysis] 134 studies identified, 63 eligible; data obtained for 25 ALNS implementations; random-effects model: adding the adaptive layer improves objective by 0.14% on average (95% CI 0.07–0.22%); authors: it adds considerable complexity and is only recommended in very specific situations. — [Turkeš, Sörensen, Hvattum 2021, EJOR 292(2):423–442, doi:10.1016/j.ejor.2020.10.045](https://doi.org/10.1016/j.ejor.2020.10.045); data: [Data in Brief 2020 (PMC7711214)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7711214/)
- [EMPIRICAL-SINGLE, systematic] Acceptance criterion matters for ALNS performance; SA-like and record-to-record / threshold criteria compared across problems, with simple random-walk/greedy acceptance performing worse (details not re-verified). — [Santini, Ropke, Hvattum 2018, J. Heuristics, doi:10.1007/s10732-018-9377-x](https://doi.org/10.1007/s10732-018-9377-x)
- [EMPIRICAL-SINGLE] A single-destroy/single-repair ruin-and-recreate method (SISR) with a simple acceptance rule achieved state-of-the-art VRP results, consistent with "operator design > adaptivity". — [Christiaens & Vanden Berghe 2020, Transportation Science, doi:10.1287/trsc.2019.0914](https://doi.org/10.1287/trsc.2019.0914)

### Inferences (relevance to user's ALNS stalling on a small instance)
- On small instances, ALNS stalls are typically explained by: (a) destroy size q too large relative to n (a "large" neighborhood that rebuilds near-identical greedy solutions); (b) deterministic greedy repair returning to the same local optimum (add noise/regret/randomized repair); (c) acceptance temperature too low or cooled too fast, making it effectively hill-climbing; (d) the instance may simply be solved to optimality already — compare against the exact MIP optimum before calling it a stall. Turkeš et al. imply tuning operator weights is unlikely to fix it; Santini et al. imply checking the acceptance criterion is higher yield.
- Fair ALNS vs SA vs greedy comparison requires equal wall-clock or evaluation budgets, multiple seeds, and an optimality gap reference (see Q4).

### Gaps
- The meta-analysis pools VRP-type problems; I found no study specific to satellite/EOS scheduling quantifying adaptivity's effect.

## Q3. Critique of metaphor-based "novel" algorithms and No Free Lunch

### Takeaway
There is a strong, well-cited consensus among leading metaheuristics researchers that many nature-inspired "novel" algorithms are re-labelled existing methods; NFL is a theorem but is frequently misused in both directions.

### Cited Findings
- [OPINION, highly cited] Sörensen argues the metaphor trend produces methods that hide lack of novelty behind new vocabulary and calls for component-based description and rigorous testing. Published online 2013, issue ITOR 22(1), 2015. — [Sörensen, ITOR, doi:10.1111/itor.12001](https://doi.org/10.1111/itor.12001)
- [ANALYTICAL critique] Grey wolf, moth-flame, whale, firefly, bat, and antlion algorithms shown to be variants/combinations of PSO-like components with misleading metaphors. — [Camacho-Villalón, Dorigo, Stützle 2023 (online 2022), ITOR, doi:10.1111/itor.13176](https://doi.org/10.1111/itor.13176)
- [OPINION, multi-author] "Call for action" by editors/researchers urging journals to reject metaphor-driven papers lacking novelty. — [Aranha, Camacho Villalón, Campelo, Dorigo, et al. 2022 (online 2021), Swarm Intelligence, doi:10.1007/s11721-021-00202-9](https://doi.org/10.1007/s11721-021-00202-9)
- [EMPIRICAL-REPLICATED across many algorithms] Many recent nature-inspired algorithms have a "center bias": they perform well on benchmarks whose optimum is at the origin and degrade when the benchmark is shifted — invalidating many published comparisons. — [Kudela 2022, Nature Machine Intelligence, doi:10.1038/s42256-022-00579-0](https://doi.org/10.1038/s42256-022-00579-0)
- [THEOREM] No Free Lunch: averaged over all objective functions on a finite search space, all black-box algorithms have identical performance. — [Wolpert & Macready 1997, IEEE TEVC, doi:10.1109/4235.585893](https://doi.org/10.1109/4235.585893)

### Inferences
- NFL does not imply metaheuristics are equivalent on real routing problems (which are highly structured, not uniformly random functions); nor does it justify proposing yet another algorithm "because NFL". Structure exploitation (good neighborhoods, problem-specific repair) is the legitimate lesson.

### Gaps
- No quantitative estimate found of what fraction of routing papers use metaphor-based algorithms.

## Q4. Benchmarking and statistical methodology; metaheuristics vs exact solvers

### Takeaway
Methodological guidance (Hooker; Barr et al.; Bartz-Beielstein et al.) converges on: controlled experiments, equal budgets, multiple runs with statistics, standard instances, reporting gaps to optimal/best-known bounds, and explaining *why* an algorithm works rather than "horse races".

### Cited Findings
- [OPINION/methodology] Hooker criticizes competitive testing ("horse race") and argues for scientific, controlled experimentation to explain heuristic behavior. — [Hooker 1995, J. Heuristics, doi:10.1007/BF02430364](https://doi.org/10.1007/BF02430364)
- [Methodology guidelines] Reporting guidelines for computational experiments (reproducibility, measures of quality and time, statistical design). — [Barr, Golden, Kelly, Resende, Stewart 1995, J. Heuristics, doi:10.1007/BF02430363](https://doi.org/10.1007/BF02430363)
- [Methodology survey] Bartz-Beielstein et al. "Benchmarking in Optimization: Best Practice and Open Issues" — goals of benchmarking, problem selection, performance measures, experimental design, statistical analysis, reproducibility. — [arXiv:2007.03488](https://arxiv.org/abs/2007.03488)
- [EMPIRICAL] Center-bias finding (above) is a concrete example of benchmark artifacts producing false superiority claims. — [Kudela 2022](https://doi.org/10.1038/s42256-022-00579-0)

### Inferences
- For path/routing: when an exact solver (MIP, or polynomial algorithm) can solve an instance, the metaheuristic result should be reported as a gap to that optimum with runtimes; on small instances the exact solver is the appropriate baseline (the user already has MIP models — use them for small-instance optimality gaps).

### Gaps
- I did not locate (within budget) a large-scale published comparison of metaheuristics vs. MIP on shortest-path-type instances specifically; VRP literature (e.g. CVRPLIB best-known solutions) is the usual reference but was not fetched here.

## Q5. Contradictory findings: GA/ACO/PSO for shortest path and QoS routing

### Takeaway
Plain shortest path is polynomial (Dijkstra/Bellman–Ford); metaheuristic papers on it are legitimate only for constrained/multi-objective/QoS variants (often NP-hard) or as theory testbeds; claims of beating Dijkstra on unconstrained SP should be treated as methodological red flags.

### Cited Findings
- [EMPIRICAL-SINGLE] Well-cited GA for shortest-path routing (variable-length chromosomes, population sizing), compared against other GA/ANN approaches, not shown to beat Dijkstra in time for exact SP. — [Ahn & Ramakrishna 2002, IEEE TEVC, doi:10.1109/TEVC.2002.804323](https://doi.org/10.1109/TEVC.2002.804323)
- [THEOREM] Rigorous runtimes of EAs/ACO for SSSP are polynomial but asymptotically worse than Dijkstra (Q1 sources), so any "faster than Dijkstra" empirical claim on plain SP contradicts the theory unless the comparison is unequal (e.g., counting generations vs operations, or solving a different problem). — [Scharnow et al. 2004](https://doi.org/10.1023/B:JMMA.0000049379.14872.f5); [Attiratanasunthron & Fakcharoenphol 2008](https://doi.org/10.1016/j.ipl.2007.08.013)
- [THEOREM] For genuinely hard variants (multi-objective SP), EAs carry approximation guarantees. — [Horoba 2010](https://doi.org/10.1162/evco_a_00014)

### Inferences
- The user's satellite scheduling "path problem" (with time windows/transitions) is likely NP-hard, so metaheuristics are appropriate; the relevant comparison is vs exact MIP on small instances and vs greedy on large ones.

### Gaps
- I did not verify any specific published paper claiming GA/ACO/PSO superiority over Dijkstra; such claims are anecdotally common in low-tier venues, but I could not cite one with verified metadata within the tool budget, so none is cited.
