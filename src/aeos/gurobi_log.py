"""Gurobi 로그에서 난이도 지표를 읽는다: 루트 LP 값, 루트 분수 변수 수, 루트 절단 후 상한, 분기 노드 수, 절단 평면.

E10에서 손으로 읽던 값을 E12(어려움 지도)에서 자동으로 모은다. 로그 형식은 Gurobi 14 기준.
"""
from __future__ import annotations

import re
from pathlib import Path

_ROOT = re.compile(r"^Root relaxation: objective ([-+0-9.eE]+)", re.M)
_EXPLORED = re.compile(r"^Explored (\d+) nodes .* in ([0-9.]+) seconds", re.M)
# 노드 로그 한 줄: [H*] 탐색 미탐색 목적값 깊이 분수변수수 현재해 상한 갭 ...
_NODE0 = re.compile(r"^[H* ]\s*0\s+\d+\s+([-+0-9.eE]+)\s+(\d+)\s+(\d+)\s", re.M)
_NODE0_ANY = re.compile(r"^[H* ]\s*0\s+\d+\s.*%", re.M)


def parse(text: str) -> dict:
    """반환 키: root_lp, root_intinf, root_bound, bb_nodes, cuts (값을 못 찾으면 None)."""
    out: dict = {"root_lp": None, "root_intinf": None, "root_bound": None, "bb_nodes": None, "cuts": {}}
    if m := _ROOT.search(text):
        out["root_lp"] = float(m.group(1))
    if m := _NODE0.search(text):  # 루트의 첫 노드 줄: LP 해의 분수 변수 수
        out["root_intinf"] = int(m.group(3))
    lines = _NODE0_ANY.findall(text)
    if lines:  # 루트 절단을 다 넣은 뒤의 상한: 탐색 노드 0인 마지막 줄의 BestBd (갭 바로 앞 칸)
        tok = lines[-1].split()
        gap_i = next(i for i, t in enumerate(tok) if t.endswith("%"))
        try:
            out["root_bound"] = float(tok[gap_i - 1])
        except ValueError:
            pass
    if m := _EXPLORED.search(text):
        out["bb_nodes"] = int(m.group(1))
    block = re.search(r"^Cutting planes:\n((?:  .+\n)+)", text, re.M)
    if block:
        for line in block.group(1).splitlines():
            name, _, n = line.strip().rpartition(":")
            if n.strip().isdigit():
                out["cuts"][name.strip()] = int(n)
    return out


def parse_file(path: str | Path) -> dict:
    return parse(Path(path).read_text(errors="replace"))
