"""기본 설정에서 단순 정책들의 성능과 환경 속도를 확인하는 점검 스크립트.

    python -m experiments.sanity_check [--patterns static moving burst] [--seeds 5]

목적: 비용 상수가 트레이드오프를 만드는지(항상 재분배 / 전혀 안 함 둘 다 최적이 아닌지) 확인.
"""
from __future__ import annotations

import argparse
import time

from baselines import FixedAction, NoRebalance, Periodic, Threshold, evaluate
from envs import make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", nargs="+", default=["static", "moving", "burst"])
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    seeds = range(1000, 1000 + args.seeds)

    for pat in args.patterns:
        env = make_env(pat)
        print(f"\n=== pattern: {pat}  actions={env.actions} ===")
        policies = [("none", NoRebalance())]
        policies += [(f"always a={a}", FixedAction(a)) for a in range(1, env.action_space.n)]
        policies += [(f"periodic T={T} a=3", Periodic(T, 3)) for T in (2, 5, 10, 20)]
        policies += [(f"threshold {th} a=3", Threshold(th, 3)) for th in (0.1, 0.3, 0.6, 1.0)]
        print(f"{'policy':<22}{'total':>9}{'eff':>7}{'compute':>9}{'mig':>8}{'ovh':>8}{'rebal%':>8}")
        for name, pol in policies:
            t0 = time.perf_counter()
            m = evaluate(env, pol, seeds)
            dt = time.perf_counter() - t0
            print(f"{name:<22}{m['total_time']:>9.1f}{m['efficiency']:>7.3f}{m['compute_time']:>9.1f}"
                  f"{m['mig_time']:>8.1f}{m['overhead']:>8.1f}{100 * m['rebalance_frac']:>8.1f}"
                  f"   ({dt / len(seeds) * 1000:.0f} ms/ep)")
        print(f"{'ideal (lower bound)':<22}{m['ideal_time']:>9.1f}")


if __name__ == "__main__":
    main()
