"""RL 학습 실행기.

    python -m experiments.train --algo dqn --pattern moving --seeds 0 1 2 --steps 200000
    python -m experiments.train --algo dqn --pattern moving --seeds 0 --steps 20000 --tag smoke

결과: results/runs/<tag>/<algo>_<pattern>/seed<k>/
    config.json        실행 설정 (알고리즘·환경·커밋)
    train_log.csv      학습 에피소드별 (탐색 포함) 반환값·효율·epsilon·loss
    valid_log.csv      eval_interval 마다 VALID_SEEDS greedy 평가 (학습 곡선)
    eval_episodes.csv  최종 모델의 EVAL_SEEDS 에피소드별 결과 (휴리스틱과 같은 seed)
    final.json         최종 평가 요약
    model.pt           최종 모델 (체크포인트 선택 없음: 마지막 모델 = 보고 모델)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from analysis.stats import mean_ci
from baselines.heuristics import run_episode
from baselines.tune import git_commit, write_csv
from envs import make_env
from experiments.seeds import EVAL_SEEDS, VALID_SEEDS, train_env_seed

ALGOS = ("dqn", "ppo")
# 평가 지표(총 시간·효율)를 바꾸지 않는 환경 설정: 이것만 바꾸면 기본 베이스라인과 그대로 비교 가능
DEFAULT_BASELINE = "results/baselines/default/eval_episodes.csv"
METRIC_NEUTRAL_KEYS = {"reward_mode", "features"}   # 관측 특징 선택도 지표 불변


def evaluate_policy(env, policy, seeds):
    eps = []
    for s in seeds:
        m = run_episode(env, policy, s)
        hist = m.pop("action_hist")
        m["seed"] = s
        m["action_hist"] = " ".join(map(str, hist))
        eps.append(m)
    return eps


def run_one(job):
    algo, pattern, run_seed, steps, env_overrides, algo_overrides, out_root, eval_interval = job
    import torch
    torch.set_num_threads(1)               # 병렬 run 끼리 CPU 경합 방지

    out = Path(out_root) / f"{algo}_{pattern}" / f"seed{run_seed}"
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(pattern, **env_overrides)
    valid_env = make_env(pattern, **env_overrides)

    if algo == "dqn":
        from agents.dqn import DQNConfig, GreedyPolicy, train
        cfg = DQNConfig(total_steps=steps, **algo_overrides)
    elif algo == "ppo":
        from agents.ppo import GreedyPolicy, PPOConfig, train
        cfg = PPOConfig(total_steps=steps, **algo_overrides)
    else:
        raise ValueError(algo)

    (out / "config.json").write_text(json.dumps({
        "algo": algo, "pattern": pattern, "run_seed": run_seed,
        "algo_config": cfg.to_dict(), "env_overrides": env_overrides,
        "actions": env.actions, "features": env.cfg.features,
        "git_commit": git_commit(), "created": datetime.now().isoformat(timespec="seconds"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    train_rows, valid_rows = [], []

    def on_eval(step, agent):
        eps = evaluate_policy(valid_env, GreedyPolicy(agent), VALID_SEEDS)
        eff = [e["efficiency"] for e in eps]
        m, h = mean_ci(eff)
        hist = np.sum([list(map(int, e["action_hist"].split())) for e in eps], axis=0)
        valid_rows.append({"step": step, "efficiency": m, "efficiency_ci": h,
                           "total_time": float(np.mean([e["total_time"] for e in eps])),
                           "rebalance_frac": float(np.mean([e["rebalance_frac"] for e in eps])),
                           "action_dist": " ".join(f"{x / hist.sum():.2f}" for x in hist)})

    t0 = time.perf_counter()
    agent = train(env, cfg, run_seed, lambda ep: train_env_seed(run_seed, ep),
                  on_episode=train_rows.append, on_eval=on_eval, eval_interval=eval_interval)
    train_sec = time.perf_counter() - t0

    eval_eps = evaluate_policy(make_env(pattern, **env_overrides), GreedyPolicy(agent), EVAL_SEEDS)
    for e in eval_eps:
        e.update({"pattern": pattern, "policy": algo, "run_seed": run_seed})
    agent.save(out / "model.pt", extra={"pattern": pattern, "env_overrides": env_overrides})
    write_csv(out / "train_log.csv", train_rows)
    write_csv(out / "valid_log.csv", valid_rows)
    write_csv(out / "eval_episodes.csv", eval_eps)

    eff_m, eff_h = mean_ci([e["efficiency"] for e in eval_eps])
    tt_m, tt_h = mean_ci([e["total_time"] for e in eval_eps])
    final = {"efficiency": eff_m, "efficiency_ci": eff_h, "total_time": tt_m, "total_time_ci": tt_h,
             "rebalance_frac": float(np.mean([e["rebalance_frac"] for e in eval_eps])),
             "train_seconds": train_sec, "steps": steps}
    (out / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return run_seed, final, [e["total_time"] for e in eval_eps]


def load_baseline(path: Path, pattern: str):
    """튜닝된 휴리스틱의 EVAL_SEEDS 에피소드별 총 시간 {정책: {seed: total_time}}."""
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["pattern"] == pattern:
                out.setdefault(row["policy"], {})[int(row["seed"])] = float(row["total_time"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=ALGOS, default="dqn")
    ap.add_argument("--pattern", default="moving")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--eval-interval", type=int, default=10_000)
    ap.add_argument("--env-json", default="{}")
    ap.add_argument("--algo-json", default="{}", help='알고리즘 설정 덮어쓰기, 예: {"lr": 1e-3, "dueling": true}')
    ap.add_argument("--tag", default="default")
    ap.add_argument("--baseline", default=None,
                    help="비교할 휴리스틱 eval_episodes.csv. 지정하면 환경 설정과 상관없이 이것과 비교 "
                         "(c_mig 등 지표가 바뀌는 설정은 같은 설정으로 baselines.tune 한 결과를 지정)")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    env_overrides, algo_overrides = json.loads(args.env_json), json.loads(args.algo_json)
    out_root = Path("results/runs") / args.tag
    jobs = [(args.algo, args.pattern, s, args.steps, env_overrides, algo_overrides,
             str(out_root), args.eval_interval) for s in args.seeds]
    workers = args.workers or min(len(jobs), max(1, (os.cpu_count() or 2) - 2))
    print(f"[train] {args.algo} pattern={args.pattern} seeds={args.seeds} steps={args.steps} "
          f"workers={workers} algo_overrides={algo_overrides} env_overrides={env_overrides}")
    t0 = time.perf_counter()
    if workers <= 1:
        results = [run_one(j) for j in jobs]
    else:
        with Pool(workers) as pool:
            results = pool.map(run_one, jobs, chunksize=1)
    print(f"[train] 완료 {time.perf_counter() - t0:.0f}s -> {out_root / f'{args.algo}_{args.pattern}'}")

    # ------------------------------------------------------------------ 요약
    print(f"\n{'run seed':>8} {'효율 (EVAL 30ep)':>20} {'총 시간':>16} {'재분배%':>8} {'학습(s)':>8}")
    for seed, f, _ in sorted(results):
        print(f"{seed:>8} {f['efficiency']:>12.3f} ± {f['efficiency_ci']:.3f} "
              f"{f['total_time']:>9.1f} ± {f['total_time_ci']:.1f} {100 * f['rebalance_frac']:>7.1f} "
              f"{f['train_seconds']:>8.0f}")
    run_effs = [f["efficiency"] for _, f, _ in results]
    if len(run_effs) > 1:
        m, h = mean_ci(run_effs)
        print(f"{'run 평균':>8} {m:>12.3f} ± {h:.3f}   (95% CI, run seed 단위)")

    explicit = args.baseline is not None
    base = load_baseline(Path(args.baseline or DEFAULT_BASELINE), args.pattern)
    metric_overrides = set(env_overrides) - METRIC_NEUTRAL_KEYS
    if (explicit or not metric_overrides) and base:
        print("\n짝지은 비교 (같은 EVAL 에피소드): 총 시간 차이 = RL − 휴리스틱, 음수면 RL 이 빠름")
        for pol in ("threshold", "periodic"):
            if pol not in base:
                continue
            per_run = []
            for seed, _, times in sorted(results):
                diff = [t - base[pol][s] for t, s in zip(times, EVAL_SEEDS)]
                per_run.append(np.mean(diff) / np.mean(list(base[pol].values())) * 100)
                m, h = mean_ci(diff)
                print(f"  vs {pol:<9} run {seed}: {m:+7.1f} ± {h:.1f}  ({per_run[-1]:+.1f}%)")
            if len(per_run) > 1:
                m, h = mean_ci(per_run)
                print(f"  vs {pol:<9} run 평균: {m:+.1f}% ± {h:.1f}%")
    elif metric_overrides:
        print("\n(환경 설정이 기본값과 달라 기본 베이스라인과 비교하지 않음 — 같은 설정으로 baselines.tune 실행 필요)")


if __name__ == "__main__":
    main()
