"""여러 학습 실험(results/runs/<tag>/<algo>_<pattern>/seed*)을 한 표로 집계.

    python -m analysis.summarize_runs                       # 전체
    python -m analysis.summarize_runs --tags dqn_v1 stab_   # 태그 접두어로 필터
    python -m analysis.summarize_runs --out results/tables/stab.md

열
- 효율: run 별 EVAL 30 에피소드 평균 효율 -> run seed 들의 평균 ± 95% CI (CI 단위 = run seed)
- vs 임계값: 같은 EVAL 에피소드에서 총 시간 차이 (RL − 튜닝된 임계값) / 임계값 평균, run 평균 ± 95% CI.
  음수면 RL 이 빠름. 지표에 영향 있는 환경 설정이 다른 실험은 비교하지 않음 ("–")
- 최고/최저 run: run 간 편차(안정성) 확인용
- 설정: config.json 의 기본값과 다른 알고리즘·환경 설정
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from analysis.stats import mean_ci
from experiments.train import METRIC_NEUTRAL_KEYS, load_baseline


def load_group(group_dir: Path):
    runs = []
    for d in sorted(group_dir.glob("seed*")):
        if not (d / "final.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        with open(d / "eval_episodes.csv", encoding="utf-8") as f:
            eps = {int(r["seed"]): float(r["total_time"]) for r in csv.DictReader(f)}
        runs.append({"cfg": cfg, "final": json.loads((d / "final.json").read_text(encoding="utf-8")),
                     "eval": eps})
    return runs


def describe(cfg: dict) -> str:
    from agents.dqn import DQNConfig
    from agents.ppo import PPOConfig
    default = (PPOConfig() if cfg["algo"] == "ppo" else DQNConfig()).to_dict()
    parts = [f"{k}={v}" for k, v in cfg["algo_config"].items()
             if k != "total_steps" and default.get(k) != v]
    parts += [f"{k}={v}" for k, v in cfg["env_overrides"].items()]
    return ", ".join(parts) or "기본값"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/runs")
    ap.add_argument("--tags", nargs="*", help="태그 접두어 필터")
    ap.add_argument("--baseline", default="results/baselines/default/eval_episodes.csv")
    ap.add_argument("--out", help="마크다운 표 저장 경로")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    rows = []
    for group in sorted(Path(args.root).glob("*/*_*")):
        tag = group.parent.name
        if args.tags and not any(tag.startswith(t) for t in args.tags):
            continue
        runs = load_group(group)
        if not runs:
            continue
        cfg0 = runs[0]["cfg"]
        effs = [r["final"]["efficiency"] for r in runs]
        m, h = mean_ci(effs)
        row = {"tag": tag, "algo": cfg0["algo"], "pattern": cfg0["pattern"], "n": len(runs),
               "eff": m, "eff_ci": h, "best": max(effs), "worst": min(effs),
               "steps": cfg0["algo_config"]["total_steps"], "desc": describe(cfg0), "vs": None}
        if not set(cfg0["env_overrides"]) - METRIC_NEUTRAL_KEYS:
            base = load_baseline(Path(args.baseline), cfg0["pattern"]).get("threshold")
            if base:
                base_mean = np.mean(list(base.values()))
                diffs = [np.mean([t - base[s] for s, t in r["eval"].items()]) / base_mean * 100
                         for r in runs]
                row["vs"] = mean_ci(diffs)
        rows.append(row)

    lines = ["| 태그 | 알고리즘 | 패턴 | run | 효율 (평균 ± 95% CI) | 최고 / 최저 run | vs 임계값 총 시간 | 설정 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = f"± {r['eff_ci']:.3f}" if r["n"] > 1 else ""
        vs = f"{r['vs'][0]:+.1f}% ± {r['vs'][1]:.1f}%" if r["vs"] and r["n"] > 1 else (
            f"{r['vs'][0]:+.1f}%" if r["vs"] else "–")
        lines.append(f"| {r['tag']} | {r['algo']} | {r['pattern']} | {r['n']} | {r['eff']:.3f} {ci} "
                     f"| {r['best']:.3f} / {r['worst']:.3f} | {vs} | {r['desc']} |")
    md = "\n".join(lines) + "\n"
    print(md)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
