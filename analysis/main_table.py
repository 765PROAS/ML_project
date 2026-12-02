"""본 실험 종합 결과표: 3 패턴 × {안 함, 주기, 임계값, DQN, PPO}.

    python -m analysis.main_table                  # -> results/tables/main_results.md

- 효율: 휴리스틱은 EVAL 30 에피소드 평균 ± 95% CI (에피소드 단위),
        RL 은 run 5 개 (각 EVAL 30 에피소드 평균) 의 평균 ± 95% CI (run 단위)
- vs 임계값: 같은 EVAL 에피소드에서 총 시간 차이 (정책 − 임계값) / 임계값 평균 총 시간.
  RL 은 run 별 값의 평균 ± CI, 휴리스틱은 에피소드 차이의 평균 ± CI. 음수면 임계값보다 빠름.
- RL_RUNS 에 패턴별로 보고에 쓰는 실험 디렉터리를 고정한다 (moving 은 안정화/PPO 실험의 채택 설정).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from analysis.stats import mean_ci
from analysis.summarize_runs import load_group
from experiments.train import load_baseline

PATTERNS = ("static", "moving", "burst")
RL_RUNS = {
    ("DQN", "static"): "results/runs/main/dqn_static",
    ("DQN", "moving"): "results/runs/stab_excess_g090/dqn_moving",
    ("DQN", "burst"): "results/runs/main/dqn_burst",
    ("PPO", "static"): "results/runs/main/ppo_static",
    ("PPO", "moving"): "results/runs/ppo_excess_g099/ppo_moving",
    ("PPO", "burst"): "results/runs/main/ppo_burst",
}
HEUR = (("none", "안 함"), ("periodic", "주기"), ("threshold", "임계값"))


def heuristic_cells(base_csv: Path, pattern: str):
    eps = {}
    with open(base_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["pattern"] == pattern:
                eps.setdefault(r["policy"], {})[int(r["seed"])] = (float(r["efficiency"]),
                                                                   float(r["total_time"]), r["params"])
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="results/baselines/default/eval_episodes.csv")
    ap.add_argument("--out", default="results/tables/main_results.md")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    header = ["| 정책 | " + " | ".join(f"{p} 효율" for p in PATTERNS) + " | "
              + " | ".join(f"{p} vs 임계값" for p in PATTERNS) + " |",
              "|---|" + "---|" * (2 * len(PATTERNS))]
    rows = {}
    for pat in PATTERNS:
        h = heuristic_cells(Path(args.baseline), pat)
        th_tt = {s: v[1] for s, v in h["threshold"].items()}
        th_mean = np.mean(list(th_tt.values()))
        for fam, name in HEUR:
            effs = [v[0] for v in h[fam].values()]
            diffs = [(v[1] - th_tt[s]) / th_mean * 100 for s, v in h[fam].items()]
            rows.setdefault(name, {})[pat] = (mean_ci(effs), mean_ci(diffs), next(iter(h[fam].values()))[2])
        for algo in ("DQN", "PPO"):
            runs = load_group(Path(RL_RUNS[(algo, pat)]))
            effs = [r["final"]["efficiency"] for r in runs]
            diffs = [np.mean([t - th_tt[s] for s, t in r["eval"].items()]) / th_mean * 100 for r in runs]
            rows.setdefault(algo, {})[pat] = (mean_ci(effs), mean_ci(diffs), f"run {len(runs)}개")

    lines = ["# 본 실험 종합 결과", "",
             "효율 = Σ 이상적 시간 / Σ 실제 시간 (↑). vs 임계값 = 같은 EVAL 에피소드의 총 시간 차이 / 임계값 총 시간 "
             "(음수면 임계값보다 빠름). 휴리스틱 CI 단위 = 에피소드 30개, RL CI 단위 = run seed 5개. "
             "굵게 = 패턴별 최고 효율.", ""] + header
    best = {p: max(rows[n][p][0][0] for n in rows) for p in PATTERNS}
    for name, by_pat in rows.items():
        effc = []
        for p in PATTERNS:
            (m, h), _, _ = by_pat[p]
            cell = f"{m:.3f} ± {h:.3f}"
            effc.append(f"**{cell}**" if np.isclose(m, best[p]) else cell)
        diffc = []
        for p in PATTERNS:
            _, (m, h), _ = by_pat[p]
            diffc.append("0 (기준)" if name == "임계값" else f"{m:+.1f}% ± {h:.1f}%")
        lines.append(f"| {name} | " + " | ".join(effc) + " | " + " | ".join(diffc) + " |")
    lines += ["", "선택된 휴리스틱 파라미터 (TUNE_SEEDS 그리드 서치):", ""]
    for fam, name in HEUR[1:]:
        lines.append(f"- {name}: " + ", ".join(f"{p} `{rows[name][p][2]}`" for p in PATTERNS))
    lines += ["", "RL 설정: DQN = 초과 보상 + γ 0.9, PPO = 초과 보상 + γ 0.99, 20만 스텝, 마지막 모델.", "",
              "RL 실험 디렉터리: " + ", ".join(f"{a}/{p} `{d}`" for (a, p), d in RL_RUNS.items())]
    md = "\n".join(lines) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
