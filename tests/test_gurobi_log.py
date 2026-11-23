from aeos.gurobi_log import parse

LOG = """\
Root relaxation: objective 4.115765e+03, 5000 iterations, 2.54 seconds (1.17 work units)

    Nodes    |    Current Node    |     Objective Bounds      |     Work
 Expl Unexpl |  Obj  Depth IntInf | Incumbent    BestBd   Gap | It/Node Time

     0     0 4115.76514    0  949 3371.00000 4115.76514  22.1%     -    8s
H    0     0                    3816.0000000 4115.76514  7.86%     -    8s
     0     0 4010.12000    0  700 3816.00000 4010.12000  5.08%     -   20s
     0     2 4008.61139    0  690 3816.00000 4008.61139  5.05%     -   40s
   100    50 4005.00000   12  300 3990.00000 4007.00000  0.43%  50.0  100s

Cutting planes:
  Gomory: 20
  Clique: 488
  Zero half: 208

Explored 2156 nodes (1136235 simplex iterations) in 1644.79 seconds (947.63 work units)
"""


def test_parse_root_and_tree():
    r = parse(LOG)
    assert r["root_lp"] == 4115.765
    assert r["root_intinf"] == 949
    assert r["root_bound"] == 4008.61139  # 탐색 노드 0인 마지막 줄
    assert r["bb_nodes"] == 2156
    assert r["cuts"] == {"Gomory": 20, "Clique": 488, "Zero half": 208}


def test_parse_missing_fields():
    r = parse("Optimal solution found\n")
    assert r["root_lp"] is None and r["bb_nodes"] is None and r["cuts"] == {}
