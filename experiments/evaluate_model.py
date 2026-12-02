"""학습된 모델 파일(.pt) 하나를 평가 seed 에서 평가.

    python -m experiments.evaluate_model results/models/main/ppo_moving/seed0.pt
    python -m experiments.evaluate_model results/models/main/dqn_burst/seed0.pt --episodes 5

모델 파일에는 알고리즘 설정, 패턴, 환경 설정(env_overrides)이 함께 저장되어 있어 파일 하나로 평가할 수 있다.
알고리즘은 저장된 설정으로 판별한다 (PPO 설정에는 clip_eps, DQN 설정에는 double 이 있음).
평가 seed 30개 전체로 평가하면 학습 때 기록한 final.json 의 효율과 같은 값이 나온다 (결정적 평가).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from analysis.stats import mean_ci
from baselines.heuristics import run_episode
from envs import make_env
from experiments.seeds import EVAL_SEEDS


def load_policy(path: str):
    """(정책, 알고리즘 이름, 패턴, env_overrides)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "clip_eps" in ck["cfg"]:
        from agents.ppo import GreedyPolicy, PPOAgent
        return GreedyPolicy(PPOAgent.load(path)), "PPO", ck["pattern"], ck.get("env_overrides", {})
    if "double" in ck["cfg"]:
        from agents.dqn import DQNAgent, GreedyPolicy
        return GreedyPolicy(DQNAgent.load(path)), "DQN", ck["pattern"], ck.get("env_overrides", {})
    raise ValueError(f"알 수 없는 모델 형식: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--episodes", type=int, default=len(EVAL_SEEDS), help="평가 seed 앞에서부터 사용할 개수")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.set_num_threads(1)

    policy, algo, pattern, env_over = load_policy(args.model)
    env = make_env(pattern, **env_over)
    seeds = EVAL_SEEDS[:args.episodes]
    eps = [run_episode(env, policy, s) for s in seeds]
    eff_m, eff_h = mean_ci([e["efficiency"] for e in eps])
    tt_m, tt_h = mean_ci([e["total_time"] for e in eps])
    hist = np.sum([e["action_hist"] for e in eps], axis=0)
    print(f"모델: {args.model}")
    print(f"알고리즘 {algo}, 패턴 {pattern}, 환경 설정 {env_over}")
    print(f"평가 에피소드 {len(seeds)}개 (seed {seeds[0]}–{seeds[-1]})")
    print(f"  효율     {eff_m:.4f} ± {eff_h:.4f}")
    print(f"  총 시간   {tt_m:.1f} ± {tt_h:.1f}")
    print(f"  재분배 비율 {np.mean([e['rebalance_frac'] for e in eps]):.3f}")
    print(f"  행동 분포 (a=0/1/2/3) " + " / ".join(f"{x / hist.sum():.3f}" for x in hist))


if __name__ == "__main__":
    main()
