"""휴리스틱 베이스라인 그리드 서치 튜닝.

    python -m baselines.tune                       # 전체 (3 패턴)
    python -m baselines.tune --patterns moving --quick
    python -m baselines.tune --env-json '{"c_mig": 4.0}' --tag cmig4   # ablation 설정

절차
1. TUNE_SEEDS 에서 (패턴 × 정책군 × 파라미터) 전 조합 평가 -> grid.csv
2. 패턴·정책군별로 평균 총 실행 시간이 가장 작은 파라미터 선택 -> best.json
   (선택된 값이 그리드 경계면 경고 -> 그리드를 넓혀야 함)
3. 선택된 설정을 TUNE 과 겹치지 않는 EVAL_SEEDS 에서 재평가
   -> eval_episodes.csv (에피소드별, RL 과 짝지은 비교용), summary.csv / summary.md (평균 ± 95% CI)

결과는 results/baselines/<tag>/ 에 저장된다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from analysis.stats import mean_ci
from baselines.heuristics import NoRebalance, Periodic, Threshold, run_episode
from envs import make_env
from experiments.seeds import EVAL_SEEDS, TUNE_SEEDS

PERIODS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 200]
THRESHOLDS = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3,
              0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
QUICK_PERIODS = [1, 2, 5, 10, 20, 50, 200]
QUICK_THRESHOLDS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]

METRICS = ("total_time", "efficiency", "compute_time", "mig_time", "overhead",
           "volume", "rebalance_frac")
FAMILIES = ("none", "periodic", "threshold")
GRID_KEY = {"periodic": "period", "threshold": "threshold"}   # 경계 검사 대상 파라미터


def make_policy(family: str, params: dict):
    if family == "none":
        return NoRebalance()
    if family == "periodic":
        return Periodic(params["period"], params["action"])
    if family == "threshold":
        return Threshold(params["threshold"], params["action"])
    raise ValueError(family)


def build_grid(n_actions: int, quick: bool) -> list[tuple[str, dict]]:
    periods = QUICK_PERIODS if quick else PERIODS
    thresholds = QUICK_THRESHOLDS if quick else THRESHOLDS
    actions = range(1, n_actions)
    grid = [("none", {})]
    grid += [("periodic", {"period": T, "action": a}) for T in periods for a in actions]
    grid += [("threshold", {"threshold": th, "action": a}) for th in thresholds for a in actions]
    return grid


def _job(args):
    """워커: 한 설정을 여러 seed 에서 실행. Windows spawn 을 위해 최상위 함수."""
    pattern, family, params, env_overrides, seeds = args
    env = make_env(pattern, **env_overrides)
    policy = make_policy(family, params)
    eps = []
    for s in seeds:
        m = run_episode(env, policy, s)
        m.pop("action_hist")
        m["seed"] = s
        eps.append(m)
    return pattern, family, params, eps


def run_jobs(jobs, workers: int):
    if workers <= 1:
        return [_job(j) for j in jobs]
    with Pool(workers) as pool:
        return pool.map(_job, jobs, chunksize=1)


def summarize(eps: list[dict]) -> dict:
    out = {}
    for k in METRICS:
        m, h = mean_ci([e[k] for e in eps])
        out[k] = m
        out[k + "_ci"] = h
    return out


def params_str(params: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in params.items()) or "-"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns", nargs="+", default=["static", "moving", "burst"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--quick", action="store_true", help="거친 그리드 + 적은 seed (동작 확인용)")
    ap.add_argument("--env-json", default="{}", help="환경 설정 덮어쓰기 (JSON)")
    ap.add_argument("--tag", default="default", help="결과 하위 폴더 이름")
    ap.add_argument("--out", default="results/baselines")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):           # Windows cp949 콘솔에서 한글/기호 출력
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    env_overrides = json.loads(args.env_json)
    tune_seeds = TUNE_SEEDS[:5] if args.quick else TUNE_SEEDS
    eval_seeds = EVAL_SEEDS[:10] if args.quick else EVAL_SEEDS
    tag = args.tag + ("_quick" if args.quick else "")
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)

    probe = make_env(args.patterns[0], **env_overrides)
    grid = build_grid(probe.action_space.n, args.quick)
    print(f"[tune] patterns={args.patterns} configs/pattern={len(grid)} "
          f"tune_seeds={len(tune_seeds)} eval_seeds={len(eval_seeds)} workers={args.workers}")
    print(f"[tune] actions={probe.actions} env_overrides={env_overrides}")

    # ---------------------------------------------------------------- 1. 그리드 서치
    t0 = time.perf_counter()
    jobs = [(p, fam, prm, env_overrides, tune_seeds) for p in args.patterns for fam, prm in grid]
    results = run_jobs(jobs, args.workers)
    print(f"[tune] grid search {time.perf_counter() - t0:.1f}s")

    grid_rows = []
    for pattern, family, params, eps in results:
        row = {"pattern": pattern, "family": family, "params": params_str(params),
               "period": params.get("period", ""), "threshold": params.get("threshold", ""),
               "action": params.get("action", 0)}
        row.update(summarize(eps))
        grid_rows.append(row)
    write_csv(out / "grid.csv", grid_rows)

    # ---------------------------------------------------------------- 2. 최적값 선택
    best, warnings = {}, []
    for pattern in args.patterns:
        best[pattern] = {}
        for family in FAMILIES:
            cands = [(r, prm) for (p, fam, prm, _), r in zip(results, grid_rows)
                     if p == pattern and fam == family]
            row, prm = min(cands, key=lambda c: c[0]["total_time"])
            best[pattern][family] = {"params": prm, "tune_total_time": row["total_time"],
                                     "tune_efficiency": row["efficiency"]}
            key = GRID_KEY.get(family)
            if key:
                values = sorted({c[1][key] for c in cands})
                if prm[key] in (values[0], values[-1]):
                    warnings.append(f"{pattern}/{family}: {key}={prm[key]} 이 그리드 경계 "
                                    f"[{values[0]}, {values[-1]}] 에 있음")
                if prm["action"] == probe.action_space.n - 1:
                    warnings.append(f"{pattern}/{family}: 가장 강한 행동(a={prm['action']}, "
                                    f"{probe.actions[prm['action']]})이 최적 -> 더 강한 행동 후보 검토")

    # ---------------------------------------------------------------- 3. 평가 seed 재평가
    t0 = time.perf_counter()
    jobs = [(p, fam, best[p][fam]["params"], env_overrides, eval_seeds)
            for p in args.patterns for fam in FAMILIES]
    eval_results = run_jobs(jobs, args.workers)
    print(f"[tune] evaluation {time.perf_counter() - t0:.1f}s")

    ep_rows, sum_rows = [], []
    for pattern, family, params, eps in eval_results:
        for e in eps:
            ep_rows.append({"pattern": pattern, "policy": family, "params": params_str(params), **e})
        s = summarize(eps)
        best[pattern][family]["eval"] = s
        sum_rows.append({"pattern": pattern, "policy": family, "params": params_str(params), **s})
    write_csv(out / "eval_episodes.csv", ep_rows)
    write_csv(out / "summary.csv", sum_rows)

    # 이상치(하한): 같은 평가 에피소드의 ideal_time 합. 어떤 정책이든 같은 값이어야 함.
    ideal = {}
    for pattern in args.patterns:
        vals = [e["ideal_time"] for p, fam, _, eps in eval_results if p == pattern and fam == "none"
                for e in eps]
        ideal[pattern] = float(np.mean(vals))

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "env_overrides": env_overrides,
        "actions": probe.actions,
        "tune_seeds": tune_seeds,
        "eval_seeds": eval_seeds,
        "grid": {"periods": QUICK_PERIODS if args.quick else PERIODS,
                 "thresholds": QUICK_THRESHOLDS if args.quick else THRESHOLDS},
        "ideal_time": ideal,
        "boundary_warnings": warnings,
        "best": best,
    }
    (out / "best.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    md = summary_markdown(sum_rows, ideal, len(eval_seeds))
    (out / "summary.md").write_text(md, encoding="utf-8")

    print("\n" + md)
    for w in warnings:
        print("[경고]", w)
    print(f"[tune] 결과 저장: {out}")


def summary_markdown(rows, ideal, n_eval) -> str:
    lines = [f"평가 에피소드 {n_eval}개 (EVAL_SEEDS), 평균 ± 95% CI. 총 시간은 낮을수록, 효율은 높을수록 좋음.\n",
             "| 패턴 | 정책 | 파라미터 | 총 시간 | 효율 | 재분배 비율 | 마이그레이션 | 오버헤드 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['pattern']} | {r['policy']} | {r['params']} "
                     f"| {r['total_time']:.1f} ± {r['total_time_ci']:.1f} "
                     f"| {r['efficiency']:.3f} ± {r['efficiency_ci']:.3f} "
                     f"| {r['rebalance_frac']:.3f} | {r['mig_time']:.1f} | {r['overhead']:.1f} |")
    lines.append("")
    lines.append("이상적 하한(완벽 균등 + 비용 0) 총 시간: "
                 + ", ".join(f"{p} {v:.1f}" for p, v in ideal.items()))
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))   # 모든 행의 열 합집합 (순서 유지)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
