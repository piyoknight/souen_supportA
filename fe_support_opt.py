#!/usr/bin/env python3
"""
fe_support_opt.py

FE支援 最適出撃編成 (OR-Tools CP-SAT)

入力CSV（--dir で指定したディレクトリ配下）:
  1) availability.csv
     - 必須列: char, chapter_1 ... chapter_28
     - セル値: FORCE / OK / NO  （大小・前後スペースは吸収）
       ※あなたの生データから変換するなら:
         ★ -> FORCE, -/途 -> NO, 空白 -> OK, 選 -> OK（+ choice制約で最低1人）

  2) chapter_capacity.csv
     - 列: chapter, capacity
     - chapter は chapter_1 ... chapter_28

  3) supports.csv
     - 列: a, b, thC, thB, thA
     - 無向ペアとして扱う（a<b の正規化推奨）

  4) choice_constraints.csv（任意）
     - 列: chapter, candidates
     - candidates は "キャラ1,キャラ2,..." のようなカンマ区切り
     - 複数行で同じ章を指定可能（複数の制約グループ）
     - 各行につき制約: その章で candidates のうち最低1人は出撃
       sum(x[i,t] for i in candidates) >= 1
     - 例: chapter_5 で「グループA」と「グループB」の両方の制約を課したい場合
       chapter_5,キャラA1,キャラA2
       chapter_5,キャラB1,キャラB2

目的（2フェーズの辞書式最適化）:
  Phase1: 「支援Aを持つキャラ人数」を最大化
  Phase2: Phase1の最適値を固定し、「A相手 + 別B相手」を最大化
          + 支援枠(1人あたり最大5人)を反映
          + B閾値を反映（AはB以上扱い）

出力:
  - Phase1の最適A人数
  - Phase2のA+別B人数
  - 各章の出撃メンバー
  - Aペア、Bペア（達成同時出撃回数も）

依存:
  pip install ortools pandas
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import pandas as pd
from ortools.sat.python import cp_model


# -----------------------------
# Data structures
# -----------------------------

@dataclass(frozen=True)
class SupportEdge:
    i: int
    j: int
    thC: int
    thB: int
    thA: int


def _canon_pair(i: int, j: int) -> Tuple[int, int]:
    return (i, j) if i < j else (j, i)


def _norm(s) -> str:
    return ("" if pd.isna(s) else str(s)).strip()


# -----------------------------
# Loading CSVs
# -----------------------------

def load_availability(availability_csv: str, chapter_count: int) -> Tuple[List[str], List[str], List[List[str]]]:
    df = pd.read_csv(availability_csv)

    if "char" not in df.columns:
        raise ValueError("availability.csv must have column 'char'")

    chars = df["char"].astype(str).str.strip().tolist()
    chapters = [f"chapter_{t+1}" for t in range(chapter_count)]
    missing = [c for c in ["char"] + chapters if c not in df.columns]
    if missing:
        raise ValueError(f"availability.csv missing columns: {missing}")

    avail: List[List[str]] = []
    for _, row in df.iterrows():
        row_status = []
        for ch in chapters:
            v = _norm(row[ch]).upper()
            if v not in ("FORCE", "OK", "NO"):
                # unknown -> NO (safe)
                v = "NO"
            row_status.append(v)
        avail.append(row_status)

    return chars, chapters, avail


def load_capacity(capacity_csv: str, chapters: List[str]) -> List[int]:
    df = pd.read_csv(capacity_csv)
    for col in ["chapter", "capacity"]:
        if col not in df.columns:
            raise ValueError(f"chapter_capacity.csv missing column {col}")

    cap_map: Dict[str, int] = {}
    for _, r in df.iterrows():
        ch = str(r["chapter"]).strip()
        cap_map[ch] = int(r["capacity"])

    K: List[Optional[int]] = [cap_map.get(ch, None) for ch in chapters]
    if any(v is None for v in K):
        missing = [chapters[t] for t, v in enumerate(K) if v is None]
        raise ValueError(f"chapter_capacity.csv missing capacities for: {missing}")
    return [int(v) for v in K]  # type: ignore[arg-type]


def load_supports(supports_csv: str, chars: List[str]) -> Dict[Tuple[int, int], SupportEdge]:
    df = pd.read_csv(supports_csv)
    for col in ["a", "b", "thC", "thB", "thA"]:
        if col not in df.columns:
            raise ValueError(f"supports.csv missing column {col}")

    name_to_idx = {name: i for i, name in enumerate(chars)}
    edges: Dict[Tuple[int, int], SupportEdge] = {}

    for _, r in df.iterrows():
        a = str(r["a"]).strip()
        b = str(r["b"]).strip()
        if a not in name_to_idx or b not in name_to_idx:
            raise ValueError(f"supports.csv references unknown character: {a}, {b}")

        i, j = _canon_pair(name_to_idx[a], name_to_idx[b])
        thC = int(r["thC"])
        thB = int(r["thB"])
        thA = int(r["thA"])
        if not (0 <= thC <= thB <= thA):
            raise ValueError(f"Invalid thresholds for ({a},{b}): thC<=thB<=thA required")

        # If duplicates exist, keep stricter (max) for safety
        if (i, j) in edges:
            prev = edges[(i, j)]
            edges[(i, j)] = SupportEdge(
                i=i, j=j,
                thC=max(prev.thC, thC),
                thB=max(prev.thB, thB),
                thA=max(prev.thA, thA),
            )
        else:
            edges[(i, j)] = SupportEdge(i=i, j=j, thC=thC, thB=thB, thA=thA)

    return edges


def load_choice_constraints(choice_csv: str, chars: List[str], chapters: List[str]) -> Dict[int, List[List[int]]]:
    """
    Returns mapping: t -> list of groups, where each group is a list of character indices.
    Each group constraint: sum(x[i,t] for i in group) >= 1
    Multiple rows with the same chapter are allowed.

    choice_constraints.csv format:
      chapter,candidates
      chapter_10,"アイク,オスカー,ボーレ"
      chapter_10,"ティアマト,ナバール"
    """
    if not os.path.exists(choice_csv):
        return {}

    df = pd.read_csv(choice_csv)
    if df.empty:
        return {}
    for col in ["chapter", "candidates"]:
        if col not in df.columns:
            raise ValueError(f"choice_constraints.csv missing column {col}")

    name_to_idx = {name: i for i, name in enumerate(chars)}
    ch_to_t = {ch: t for t, ch in enumerate(chapters)}

    out: Dict[int, List[List[int]]] = {}
    for _, r in df.iterrows():
        ch = str(r["chapter"]).strip()
        if ch not in ch_to_t:
            raise ValueError(f"choice_constraints.csv references unknown chapter: {ch}")
        cand_str = _norm(r["candidates"])
        if cand_str == "":
            continue
        names = [s.strip() for s in cand_str.split(",") if s.strip() != ""]
        idxs = []
        for nm in names:
            if nm not in name_to_idx:
                raise ValueError(f"choice_constraints.csv references unknown character: {nm}")
            idxs.append(name_to_idx[nm])
        t = ch_to_t[ch]
        
        if t not in out:
            out[t] = []
        out[t].append(sorted(set(idxs)))

    return out

def load_must_pairs(path: str, chars: List[str]) -> List[Tuple[int,int]]:
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    for col in ["a","b"]:
        if col not in df.columns:
            raise ValueError("must_A_pairs.csv needs columns a,b")
    name_to_idx = {n:i for i,n in enumerate(chars)}
    out = []
    for _, r in df.iterrows():
        a = str(r["a"]).strip()
        b = str(r["b"]).strip()
        i, j = _canon_pair(name_to_idx[a], name_to_idx[b])
        out.append((i, j))
    return out

# -----------------------------
# Model building / solving
# -----------------------------

@dataclass
class ModelVars:
    x: Dict[Tuple[int, int], cp_model.IntVar]              # (i,t)
    w: Dict[Tuple[int, int, int], cp_model.IntVar]         # (i,j,t) for edges only
    a: Dict[Tuple[int, int], cp_model.IntVar]              # A edge chosen
    zA: Dict[int, cp_model.IntVar]                         # char has A

    # Phase2
    s: Optional[Dict[Tuple[int, int], cp_model.IntVar]] = None
    b: Optional[Dict[Tuple[int, int], cp_model.IntVar]] = None
    uAB: Optional[Dict[int, cp_model.IntVar]] = None


def build_base_model(
    chars: List[str],
    chapters: List[str],
    edges: Dict[Tuple[int, int], SupportEdge],
    K: List[int],
    avail: List[List[str]],
    choice_by_t: Dict[int, List[List[int]]],
    must_A_pairs: List[Tuple[int, int]],
) -> Tuple[cp_model.CpModel, ModelVars, Dict[Tuple[int, int], List[int]]]:
    """
    Phase1 base model:
      - x[i,t] obeying FORCE/NO/OK and chapter capacities
      - optional choice constraints: sum_{i in group} x[i,t] >= 1
      - w[(i,j),t] only for support edges and feasible chapters
      - a[(i,j)] indicates pair reaches A
      - zA[i] indicates character i has some A partner
    """
    N = len(chars)
    T = len(chapters)
    model = cp_model.CpModel()

    # x variables
    x: Dict[Tuple[int, int], cp_model.IntVar] = {}
    for i in range(N):
        for t in range(T):
            v = model.NewBoolVar(f"x_{i}_{t}")
            x[(i, t)] = v
            st = avail[i][t]
            if st == "NO":
                model.Add(v == 0)
            elif st == "FORCE":
                model.Add(v == 1)
            else:
                # OK
                pass

    # chapter capacity
    for t in range(T):
        model.Add(sum(x[(i, t)] for i in range(N)) <= int(K[t]))

    # choice constraints (multiple groups per chapter allowed)
    for t, groups in choice_by_t.items():
        for idxs in groups:
            if not idxs:
                continue
            model.Add(sum(x[(i, t)] for i in idxs) >= 1)

    # w variables (only for edges, only where both are not NO)
    feasible_ts_by_edge: Dict[Tuple[int, int], List[int]] = {}
    w: Dict[Tuple[int, int, int], cp_model.IntVar] = {}

    for (i, j), e in edges.items():
        feasible_ts = [t for t in range(T) if (avail[i][t] != "NO" and avail[j][t] != "NO")]
        feasible_ts_by_edge[(i, j)] = feasible_ts

        for t in feasible_ts:
            wt = model.NewBoolVar(f"w_{i}_{j}_{t}")
            w[(i, j, t)] = wt
            model.Add(wt <= x[(i, t)])
            model.Add(wt <= x[(j, t)])
            model.Add(wt >= x[(i, t)] + x[(j, t)] - 1)

    # A edge vars and zA vars
    a = {(i, j): model.NewBoolVar(f"a_{i}_{j}") for (i, j) in edges.keys()}
    zA = {i: model.NewBoolVar(f"zA_{i}") for i in range(N)}

    # A thresholds
    for (i, j), e in edges.items():
        model.Add(sum(w[(i, j, t)] for t in feasible_ts_by_edge[(i, j)]) >= e.thA * a[(i, j)])

    # each character at most one A partner
    for i in range(N):
        incident_a = [a[(u, v)] for (u, v) in edges.keys() if (u == i or v == i)]
        model.Add(sum(incident_a) <= 1)
        model.Add(zA[i] <= sum(incident_a))

    vars_ = ModelVars(x=x, w=w, a=a, zA=zA)
    for (i, j) in must_A_pairs:
        if (i, j) not in vars_.a:
            raise ValueError(f"Pair not in supports.csv: {chars[i]}-{chars[j]}")
        model.Add(vars_.a[(i, j)] == 1)


    return model, vars_, feasible_ts_by_edge


def solve_phase1(model: cp_model.CpModel, vars_: ModelVars, time_limit_s: int, workers: int) -> Tuple[cp_model.CpSolver, int]:
    model.Maximize(sum(vars_.zA.values()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(workers)

    status = solver.Solve(model)
    print("[Phase1 status]", solver.StatusName(status))
    print("[Phase1 objective]", solver.ObjectiveValue())
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"Phase1 infeasible (status={status})")

    best_A = int(round(solver.ObjectiveValue()))
    return solver, best_A


def add_phase2(
    model: cp_model.CpModel,
    vars_: ModelVars,
    edges: Dict[Tuple[int, int], SupportEdge],
    feasible_ts_by_edge: Dict[Tuple[int, int], List[int]],
    target_A_count: int,
):
    """
    Phase2:
      - Fix A count to Phase1 optimum
      - Add support-slot constraint: each character <= 5 partners (s)
      - Add B variables (b) with thresholds
      - Maximize uAB: chars that have A + another B partner (not the A partner)
    """
    N = len(vars_.zA)

    # Fix A count
    model.Add(sum(vars_.zA[i] for i in range(N)) == target_A_count)

    # s and b
    s = {(i, j): model.NewBoolVar(f"s_{i}_{j}") for (i, j) in edges.keys()}
    b = {(i, j): model.NewBoolVar(f"b_{i}_{j}") for (i, j) in edges.keys()}

    for (i, j) in edges.keys():
        model.Add(vars_.a[(i, j)] <= b[(i, j)])  # A implies B
        model.Add(b[(i, j)] <= s[(i, j)])        # B implies slot used

    # B thresholds
    for (i, j), e in edges.items():
        model.Add(sum(vars_.w[(i, j, t)] for t in feasible_ts_by_edge[(i, j)]) >= e.thB * b[(i, j)])

    # slot <= 5 per character
    for i in range(N):
        incident_s = [s[(u, v)] for (u, v) in edges.keys() if (u == i or v == i)]
        model.Add(sum(incident_s) <= 5)

    # uAB
    uAB = {i: model.NewBoolVar(f"uAB_{i}") for i in range(N)}
    for i in range(N):
        incident_a = [vars_.a[(u, v)] for (u, v) in edges.keys() if (u == i or v == i)]
        incident_b = [b[(u, v)] for (u, v) in edges.keys() if (u == i or v == i)]
        model.Add(uAB[i] <= sum(incident_a))
        model.Add(uAB[i] <= sum(incident_b) - sum(incident_a))

    vars_.s = s
    vars_.b = b
    vars_.uAB = uAB

    model.Maximize(sum(uAB.values()))

def add_phase2_min_deploy(model: cp_model.CpModel, vars_: ModelVars, target_A_count: int):
    N = len(vars_.zA)
    model.Add(sum(vars_.zA[i] for i in range(N)) == target_A_count)

    # 総出撃数 = 全章の出撃人数合計
    total_deploy = sum(vars_.x.values())
    model.Minimize(total_deploy)

def add_phase2_prefer_units(
    model: cp_model.CpModel,
    vars_: ModelVars,
    chars: List[str],
    chapters: List[str],
    target_A_count: int,
    w_sv: int = 1,
    w_reyson: int = 1,
):
    """
    Phase2: A数を固定したうえで
      - 各章で (サザ OR フォルカ) が出ていれば加点（両方出ても +1）
      - 各章で リュシオン が出ていれば加点
    """
    N = len(chars)
    T = len(chapters)
    model.Add(sum(vars_.zA[i] for i in range(N)) == target_A_count)

    # index取得（存在しないと落とす）
    idx_sothe = chars.index("サザ")
    idx_volke = chars.index("フォルカ")
    idx_reyson = chars.index("リュシオン")

    sv_ch = []   # chapter-wise OR(Sothe,Volke)
    ry_ch = []   # chapter-wise Reyson

    for t in range(T):
        sv_t = model.NewBoolVar(f"sv_{t}")
        # OR: sv_t = max(x_sothe, x_volke)
        model.AddMaxEquality(sv_t, [vars_.x[(idx_sothe, t)], vars_.x[(idx_volke, t)]])
        sv_ch.append(sv_t)

        # Reyson is already a BoolVar x[(idx_reyson,t)]
        ry_ch.append(vars_.x[(idx_reyson, t)])

    # maximize weighted sum
    model.Maximize(w_sv * sum(sv_ch) + w_reyson * sum(ry_ch))

def solve_phase2(model: cp_model.CpModel, time_limit_s: int, workers: int) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(workers)

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"Phase2 infeasible (status={status})")

    return solver


# -----------------------------
# Output formatting
# -----------------------------

def _co_deploy_count(
    solver: cp_model.CpSolver,
    vars_: ModelVars,
    feasible_ts_by_edge: Dict[Tuple[int, int], List[int]],
    i: int,
    j: int,
) -> int:
    return sum(solver.Value(vars_.w[(i, j, t)]) for t in feasible_ts_by_edge[(i, j)])


def extract_solution(
    solver: cp_model.CpSolver,
    chars: List[str],
    chapters: List[str],
    edges: Dict[Tuple[int, int], SupportEdge],
    vars_: ModelVars,
    feasible_ts_by_edge: Dict[Tuple[int, int], List[int]],
) -> Dict:
    N = len(chars)
    T = len(chapters)

    schedule = {
        chapters[t]: [chars[i] for i in range(N) if solver.Value(vars_.x[(i, t)])]
        for t in range(T)
    }

    A_pairs = []
    for (i, j), e in edges.items():
        if solver.Value(vars_.a[(i, j)]):
            co = _co_deploy_count(solver, vars_, feasible_ts_by_edge, i, j)
            A_pairs.append((chars[i], chars[j], co, e.thA))

    B_pairs = []
    if vars_.b is not None:
        for (i, j), e in edges.items():
            if solver.Value(vars_.b[(i, j)]):
                co = _co_deploy_count(solver, vars_, feasible_ts_by_edge, i, j)
                B_pairs.append((chars[i], chars[j], co, e.thB))

    A_count = sum(1 for i in range(N) if solver.Value(vars_.zA[i]))
    AB_count = None
    if vars_.uAB is not None:
        AB_count = sum(1 for i in range(N) if solver.Value(vars_.uAB[i]))

    return {
        "A_count": A_count,
        "AB_count": AB_count,
        "A_pairs": sorted(A_pairs, key=lambda x: (-x[2], x[0], x[1])),
        "B_pairs": sorted(B_pairs, key=lambda x: (-x[2], x[0], x[1])),
        "schedule": schedule,
    }

def build_deploy_matrix_csv(
    solver: cp_model.CpSolver,
    chars: List[str],
    chapters: List[str],
    vars_: ModelVars,
    circle: str = "〇",
    blank: str = "",
) -> pd.DataFrame:
    """
    出撃結果を availability.csv に近い形式で DataFrame 化する。
    - 出撃: '〇'
    - 非出撃: ''（空欄）
    """
    N = len(chars)
    T = len(chapters)

    out = pd.DataFrame({"char": chars})
    for t in range(T):
        ch = chapters[t]
        col = []
        for i in range(N):
            col.append(circle if solver.Value(vars_.x[(i, t)]) == 1 else blank)
        out[ch] = col
    return out


def save_deploy_matrix_csv(
    solver: cp_model.CpSolver,
    chars: List[str],
    chapters: List[str],
    vars_: ModelVars,
    out_path: str,
):
    df = build_deploy_matrix_csv(solver, chars, chapters, vars_)
    df.to_csv(out_path, index=False)
    print(f"[out] wrote deploy matrix CSV: {out_path}")


def print_solution(sol: Dict, max_chapters: Optional[int] = None):
    print(f"A_count = {sol['A_count']}")
    if sol["AB_count"] is not None:
        print(f"A+otherB_count = {sol['AB_count']}")
    print()

    print("=== A pairs (a, b, co, thA) ===")
    for a, b, co, th in sol["A_pairs"]:
        print(f"  {a} - {b}  co={co}  thA={th}")
    print()

    if sol["B_pairs"]:
        print("=== B pairs (includes A pairs) ===")
        for a, b, co, th in sol["B_pairs"]:
            print(f"  {a} - {b}  co={co}  thB={th}")
        print()

    print("=== Schedule ===")
    items = list(sol["schedule"].items())
    if max_chapters is not None:
        items = items[:max_chapters]
    for ch, members in items:
        print(f"{ch}: ({len(members)}) " + ", ".join(members))


# -----------------------------
# CLI / main
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default="data", help="directory containing CSV files")
    ap.add_argument("--chapters", type=int, default=28)
    ap.add_argument("--time1", type=int, default=30, help="Phase1 time limit (s)")
    ap.add_argument("--time2", type=int, default=30, help="Phase2 time limit (s)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--print-chapters", type=int, default=28, help="how many chapters to print")
    ap.add_argument("--out-dir", type=str, default=None, help="output directory (default: --dir)")
    ap.add_argument("--deploy-csv", type=str, default="deploy_matrix.csv", help="deploy matrix csv filename")
    ap.add_argument(
        "--phase2",
        choices=["ab", "min_deploy", "prefer_units"],
        default="ab",
        help="Phase2 objective: ab / min_deploy / prefer_units",
    )
    ap.add_argument("--w-sv", type=int, default=1, help="weight for (Sothe OR Volke) per chapter")
    ap.add_argument("--w-reyson", type=int, default=1, help="weight for Reyson per chapter")


    args = ap.parse_args()

    availability_csv = os.path.join(args.dir, "availability.csv")
    capacity_csv = os.path.join(args.dir, "chapter_capacity.csv")
    supports_csv = os.path.join(args.dir, "supports.csv")
    choice_csv = os.path.join(args.dir, "choice_constraints.csv")

    if not os.path.exists(availability_csv):
        raise FileNotFoundError(availability_csv)
    if not os.path.exists(capacity_csv):
        raise FileNotFoundError(capacity_csv)
    if not os.path.exists(supports_csv):
        raise FileNotFoundError(supports_csv)

    # Load
    chars, chapters, avail = load_availability(availability_csv, chapter_count=args.chapters)
    K = load_capacity(capacity_csv, chapters)
    edges = load_supports(supports_csv, chars)
    choice_by_t = load_choice_constraints(choice_csv, chars, chapters)
    must_A_pairs = load_must_pairs(os.path.join(args.dir, "must_A_pairs.csv"), chars)

    print(f"[info] chars={len(chars)}, chapters={len(chapters)}, support_edges={len(edges)}")
    if choice_by_t:
        print(f"[info] choice constraints: {len(choice_by_t)} chapter(s)")

    # Build model (Phase1)
    model, vars_, feasible_ts_by_edge = build_base_model(
        chars=chars,
        chapters=chapters,
        edges=edges,
        K=K,
        avail=avail,
        choice_by_t=choice_by_t,
        must_A_pairs=must_A_pairs,
    )

    # Phase1 solve
    _, best_A = solve_phase1(model, vars_, time_limit_s=args.time1, workers=args.workers)
    print(f"[Phase1] best A_count = {best_A}")

    # Phase2
    if args.phase2 == "ab":
        add_phase2(model, vars_, edges, feasible_ts_by_edge, target_A_count=best_A)
        solver2 = solve_phase2(model, time_limit_s=args.time2, workers=args.workers)
        print(f"[Phase2-ab] objective (A+otherB_count) = {int(round(solver2.ObjectiveValue()))}")

    elif args.phase2 == "min_deploy":
        add_phase2_min_deploy(model, vars_, target_A_count=best_A)
        solver2 = solve_phase2(model, time_limit_s=args.time2, workers=args.workers)
        print(f"[Phase2-min_deploy] total_deploy = {int(round(solver2.ObjectiveValue()))}")

    else:  # prefer_units
        add_phase2_prefer_units(
            model, vars_, chars, chapters,
            target_A_count=best_A,
            w_sv=args.w_sv,
            w_reyson=args.w_reyson,
        )
        solver2 = solve_phase2(model, time_limit_s=args.time2, workers=args.workers)
        print(f"[Phase2-prefer_units] preference_score = {int(round(solver2.ObjectiveValue()))}")

    sol = extract_solution(solver2, chars, chapters, edges, vars_, feasible_ts_by_edge)
    print_solution(sol, max_chapters=min(args.print_chapters, args.chapters))

    # Save deploy matrix CSV
    out_dir = args.out_dir if args.out_dir is not None else args.dir
    os.makedirs(out_dir, exist_ok=True)

    deploy_csv_path = os.path.join(out_dir, args.deploy_csv)
    save_deploy_matrix_csv(solver2, chars, chapters, vars_, deploy_csv_path)
    print(f"[out] wrote deploy matrix CSV: {deploy_csv_path}")


if __name__ == "__main__":
    main()
