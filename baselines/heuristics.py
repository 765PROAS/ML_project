"""휴리스틱 베이스라인 3종과 공통 평가 루프.

정책 인터페이스:
    policy.reset()
    policy.act(obs, env) -> action index
휴리스틱은 env.current_imbalance() (관측의 imbalance 특징과 같은 값)와 스텝 카운터만 사용한다.
"""
from __future__ import annotations

import numpy as np


class NoRebalance:
    name = "none"

    def reset(self):
        pass

    def act(self, obs, env):
        return 0


class Periodic:
    """period 스텝마다 action 으로 재분배."""
    name = "periodic"

    def __init__(self, period: int, action: int):
        self.period, self.action = period, action

    def reset(self):
        self.t = 0

    def act(self, obs, env):
        a = self.action if self.t % self.period == 0 else 0
        self.t += 1
        return a


class Threshold:
    """불균형(max/mean - 1)이 threshold 를 넘으면 action 으로 재분배."""
    name = "threshold"

    def __init__(self, threshold: float, action: int):
        self.threshold, self.action = threshold, action

    def reset(self):
        pass

    def act(self, obs, env):
        return self.action if env.current_imbalance() > self.threshold else 0


class FixedAction:
    """매 스텝 같은 행동 (보정·디버깅용)."""
    name = "fixed"

    def __init__(self, action: int):
        self.action = action

    def reset(self):
        pass

    def act(self, obs, env):
        return self.action


def run_episode(env, policy, seed: int) -> dict:
    """정책으로 에피소드 1회 실행 후 지표 반환."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    tot = {"step_time": 0.0, "compute_time": 0.0, "mig_time": 0.0, "overhead": 0.0,
           "locality_time": 0.0, "ideal_time": 0.0, "volume": 0.0}
    ret, n_rebal = 0.0, 0
    actions = []
    done = False
    while not done:
        a = policy.act(obs, env)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        ret += r
        n_rebal += info["k"] > 0
        actions.append(a)
        for key in tot:
            tot[key] += info[key]
    return {
        "return": ret,
        "total_time": tot["step_time"],
        "ideal_time": tot["ideal_time"],
        "efficiency": tot["ideal_time"] / tot["step_time"],   # 1 이 이상적
        "compute_time": tot["compute_time"],
        "mig_time": tot["mig_time"],
        "overhead": tot["overhead"],
        "locality_time": tot["locality_time"],
        "volume": tot["volume"],
        "rebalance_frac": n_rebal / len(actions),
        "action_hist": np.bincount(actions, minlength=env.action_space.n).tolist(),
    }


def evaluate(env, policy, seeds) -> dict:
    """여러 seed 평균 / 표준편차."""
    runs = [run_episode(env, policy, s) for s in seeds]
    keys = [k for k in runs[0] if k != "action_hist"]
    out = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    out.update({f"{k}_std": float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0
                for k in ("total_time", "efficiency")})
    return out
