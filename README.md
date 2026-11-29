# Planning Which Photos Earth-Observation Satellites Should Take

**English** · [한국어](README.ko.md)

Sixteen imaging satellites, 2,783 photo requests in one day, room for only 2,470 photos.
This project decides **which requests to photograph, with which satellite, and at what second**,
so that the photos taken are worth as much as possible. It is a course project for Applied Optimization.

## The problem in one picture

![One satellite pass, three ways to choose](figures/fig2_why.png)

*One real satellite pass of about 6 minutes. The satellite can see 63 requests (circles; the number is the priority, 1–10) but can take at most 10 photos per orbit. "Take whatever comes next" scores 60 points, "take the most important next target" scores 77, and choosing the best sequence for the whole pass scores 95. Map labels are in Korean.*

Why it is hard:

- **Short viewing windows.** A satellite can see each target for only a couple of minutes per orbit.
- **Turning takes time.** The camera is fixed to the satellite, so the whole satellite must rotate between photos (12 seconds to over a minute), and that can make the next target unreachable.
- **Limited power.** At most 10 photos per orbit.
- **Satellites compete.** Most requests are visible to several satellites, but each counts only once. Deciding who takes what is the hard part.

## The idea: put a price on contested targets

The method, **LR-DP**, lets each satellite plan its own best sequence of photos, which is easy for one satellite.
When two satellites want the same target, that target gets a temporary **price** that makes it less attractive.
The satellite with a good alternative switches; the other keeps the target. This repeats, and the final schedule is built
from the choices the satellites made most often. Every schedule is checked against all the rules by a separate checker.

| Step | Satellite 1 (sees Seoul and Busan) | Satellite 2 (sees Seoul only) | Score |
|---|---|---|---|
| Both pick their best | Seoul (8 pts) | Seoul (8 pts) | Seoul counts once: **8** |
| Seoul is contested: price 3 | Seoul now looks like 5, Busan still 6 | Seoul looks like 5 | |
| Both pick again | **Busan** (6) | **Seoul** (8) | **14** |

*A toy example: each satellite has time for one photo. The price only changes how satellites rank options; the final score uses the real priorities.*

## Results

All methods got the same time budget (1 minute for an emergency re-plan, 5 minutes for a regular plan) on the same computer.
The **gap** is how far a schedule falls below the best score any schedule could reach (an upper bound, using start times on a 10-second grid). Smaller is better.

| Method | Gap after 1 min | Gap after 5 min | Beats ALNS on |
|---|---:|---:|---|
| Gurobi, a commercial optimization solver (8 threads) | no schedule on 5 of 6 days | 6.88% | 0 of 9 test cases |
| ALNS, a standard repair-and-improve heuristic (1 thread) | 1.98% | 1.27% | (reference) |
| **LR-DP, this project (1 thread)** | **0.45%** | **0.14%** | **9 of 9**, at both budgets |

*Average over six one-day test cases (experiment E17). "Beats ALNS" also includes three two-day test cases.*

![Gap for each one-day test case](figures/fig18_compare.png)

*Each row is one day; left is the 1-minute budget, right the 5-minute budget. Blue: LR-DP. Orange: ALNS (range over 5 random seeds). Green text: Gurobi, whose results are off the chart ("해 없음" = no schedule).*

In plain terms:

- **Fast and close to the best.** After 5 minutes on one processor thread, LR-DP is within 0.14% of the upper bound. Gurobi with 8 threads gets to 0.08%, but only after 20 minutes.
- **Better than the usual heuristic.** LR-DP scored higher than ALNS on every test case.
- **A general-purpose solver is too slow here.** Gurobi's model has about 13 million constraints. Building and simplifying it alone takes over 6 minutes, and Gurobi gives its first estimate of how good its schedule is only after about 13–15 minutes.

The full write-up, including limits (no clouds or image downloads modeled, one benchmark dataset), is in the report.

## Read more

| | |
|---|---|
| [report/report_AB.pdf](report/report_AB.pdf) | Full report (Korean, PDF) |
| `report/report_AB.html` | Interactive web version with animations (Korean; download and open in a browser) |
| [report/report_AB.ipynb](report/report_AB.ipynb) | The report as an executed notebook (Korean) |
| [docs/](docs) | Problem definition, algorithm design, decisions (Korean) |

## Data

All tests use **EOS-Bench** (Yin et al., 2026; [github.com/Ethan19YQ/EOS-Bench](https://github.com/Ethan19YQ/EOS-Bench)),
a public benchmark with real satellite orbits and, for each satellite and target, when the target is visible.
The raw data (about 6 GB) is not stored in this repository.

## Run it

The code is Python (`src/aeos/`). Comparison runs were done on Google Colab (8 CPU cores, 50 GB memory); Gurobi needs its own license.

```bash
python scripts/fetch_data.py output_s20 output_re_s20                 # download the benchmark files used
python scripts/slice_data.py --end-h 144 output_s20 output_re_s20     # keep the 6-day window used in the tests
python experiments/run_e15.py --horizons 24 --out experiments/results/E16
```

Colab setup, folder layout, and experiment logs are described in the [Korean README](README.ko.md) and [experiment.md](experiment.md).

```
src/aeos/      data loading, network, checker (evaluate), methods: greedy, alns, mip (Gurobi), lrdp
experiments/   one script per experiment (run_e*.py) and figure scripts
figures/       all figures used in the report
report/        report source and builds
```

---

Jungwoo Suh · Applied Optimization course project · 2026
