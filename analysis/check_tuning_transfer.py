"""튜닝 일반화 점검: 튜닝 seed 에서 고른 휴리스틱 설정이 평가 seed 에서도 (거의) 최적인가?

    python -m analysis.check_tuning_transfer            # -> results/tables/tuning_transfer.md

질문: "평가 seed(시험 문제)를 미리 보고 골랐다면 휴리스틱이 얼마나 더 잘할 수 있었나?"
1. 평가 seed(EVAL_SEEDS 30개)에서 그리드 전체(주기 54개, 임계값 60개)를 직접 실행
2. 거기서의 1등 설정 = 사후 최적 (평가 seed 를 보고 고른 것이라 실제 비교에는 쓰면 안 되는 값)
3. baselines.tune 이 튜닝 seed 로 고른 설정이 평가 seed 에서 몇 등인지, 1등과 효율 차이가 얼마인지 기록

차이가 작으면 튜닝이 처음 보는 에피소드로 일반화된 것이고, 휴리스틱 기준점이 약하게 평가되지 않았다는 뜻.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from baselines.tune import _job, build_grid
from experiments.seeds import EVAL_SEEDS

# 점검할 설정: (results/baselines 의 태그, 환경 설정, 패턴)
SETTINGS = (
    ("default", {}, ("static", "moving", "burst")),
    ("cmig4", {"c_mig": 4.0}, ("moving", "burst")),
    ("cmig8", {"c_mig": 8.0}, ("moving", "burst")),
    ("cost_cfix0_citer02", {"c_fixed": 0.0, "c_iter": 0.2}, ("moving", "burst")),
)
FAMILIES = (("periodic", "주기"), ("threshold", "임계값"))


def params_str(p: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in p.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="results/tables/tuning_transfer.md")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    rows = []
    for tag, env_over, patterns in SETTINGS:
        best_path = Path("results/baselines") / tag / "best.json"
        if not best_path.exists():
            print(f"[건너뜀] {best_path} 없음 (먼저 baselines.tune 실행)")
            continue
        meta = json.loads(best_path.read_text(encoding="utf-8"))
        best = meta["best"]
        n_actions = len(meta["actions"])
        grid = [g for g in build_grid(n_actions, quick=False) if g[0] != "none"]
        jobs = [(p, fam, prm, env_over, EVAL_SEEDS) for p in patterns for fam, prm in grid]
        with Pool(args.workers) as pool:
            res = pool.map(_job, jobs, chunksize=2)
        for p in patterns:
            for fam, name in FAMILIES:
                cand = [(float(np.mean([e["efficiency"] for e in eps])), prm)
                        for pp, f, prm, eps in res if pp == p and f == fam]
                oracle_eff, oracle_prm = max(cand, key=lambda c: c[0])
                chosen_prm = best[p][fam]["params"]
                chosen_eff = next(e for e, prm in cand if prm == chosen_prm)
                rank = 1 + sum(e > chosen_eff for e, _ in cand)
                rows.append({"tag": tag, "pattern": p, "family": name, "chosen": params_str(chosen_prm),
                             "chosen_eff": chosen_eff, "oracle": params_str(oracle_prm),
                             "oracle_eff": oracle_eff, "gap": oracle_eff - chosen_eff,
                             "rank": rank, "n": len(cand)})
                print(f"{tag:20s} {p:7s} {name:4s} 선택 {rows[-1]['chosen']:28s} {chosen_eff:.4f} | "
                      f"사후 최적 {rows[-1]['oracle']:28s} {oracle_eff:.4f} | 차이 {rows[-1]['gap']:.4f} "
                      f"| {rank}/{len(cand)}위")

    same = sum(r["rank"] == 1 for r in rows)
    lines = ["# 튜닝 일반화 점검", "",
             "튜닝 seed(0–19)로 고른 휴리스틱 설정을, 평가 seed(10000–10029)에서 그리드 전체를 직접 돌려 구한 "
             "**사후 최적**(평가 seed를 보고 고른 값, 실제 비교에는 쓸 수 없음)과 비교. "
             "효율은 평가 에피소드 30개 평균. `python -m analysis.check_tuning_transfer`로 생성.", "",
             f"**요약: {len(rows)}가지 중 {same}가지에서 고른 설정 = 사후 최적. "
             f"최대 효율 차이 {max(r['gap'] for r in rows):.4f}.**", "",
             "| 설정 | 패턴 | 휴리스틱 | 튜닝으로 고른 설정 | 효율 | 사후 최적 설정 | 효율 | 차이 | 평가 seed 순위 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['tag']} | {r['pattern']} | {r['family']} | {r['chosen']} | {r['chosen_eff']:.4f} "
                     f"| {r['oracle']} | {r['oracle_eff']:.4f} | {r['gap']:.4f} | {r['rank']} / {r['n']} |")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n요약: {len(rows)}가지 중 {same}가지 일치, 최대 차이 {max(r['gap'] for r in rows):.4f}")
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
