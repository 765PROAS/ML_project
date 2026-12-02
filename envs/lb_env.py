"""메타 로드밸런서 Gymnasium 환경.

에이전트는 매 스텝 "재분배할지, 한다면 어떤 세기(alpha, 반복 횟수 k)로 할지"를 고른다.
실제 재분배는 envs.mesh.diffuse (소유 행렬 기반 확산)가 수행한다.

한 스텝의 순서
--------------
1. 관측: 현재 셀 작업량 w_t 와 소유 행렬 M 으로 계산한 부하 L = w_t @ M 의 요약 통계
2. 행동: actions[a] = (alpha, k). k = 0 이면 재분배 안 함
3. 확산 k회 -> M'
4. 스텝 시간 = max(w_t @ M')                       (계산: 가장 느린 PE)
             + c_mig  * sum_iter agg(PE별 송신량)  (마이그레이션: 이동량 x hop)
             + c_iter * k                          (iteration별 이웃 부하 교환 지연)
             + c_fixed * [k > 0]                   (재분배 착수 고정 오버헤드)
             + c_locality * 평균 hop 변위             (선택, 기본 0)
5. 보상 = -스텝 시간 / ref_load   (ref_load = base * C / P : 상수 스케일링이므로
                                    보상 합의 최대화 = 총 실행 시간 최소화)
   reward_mode="excess" 이면 보상 = -(스텝 시간 - ideal_time) / ref_load.
   ideal_time(평균 부하)은 패턴만으로 정해지고 행동과 무관하므로 최적 정책은 같고,
   행동과 무관한 큰 성분이 빠져 가치 함수의 크기(와 분산)가 줄어든다.
6. 패턴이 진행하여 w_{t+1}
"""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .mesh import Mesh2D, diffuse
from .patterns import make_pattern

# (alpha, k): 안 함 / 약 / 중 / 강.  8x8 기본 설정에서 보정 (progress.md 참고)
DEFAULT_ACTIONS = ((0.0, 0), (0.10, 2), (0.20, 4), (0.20, 16))

ALL_FEATURES = (
    "imbalance",      # max/mean - 1
    "cv",             # std/mean
    "d_imbalance",    # 직전 스텝 재분배 후 대비 imbalance 변화 (패턴에 의한 변화)
    "change_rate",    # 패턴에 의한 부하 분포 변화율 ||L_t - L_{t-1}'||_1 / sum
    "max_grad",       # 이웃 간 최대 부하 차 / mean  (확산이 얼마나 빨리 작동할지)
    "load_level",     # mean / ref_load  (전체 작업량 수준)
    "since_last",     # 마지막 재분배 이후 경과 스텝 (cap으로 정규화)
    "time_frac",      # t / T
    "last_action",    # 직전 행동 one-hot (len(actions) 차원)
)


@dataclass
class EnvConfig:
    height: int = 8
    width: int = 8
    cells_per_pe: int = 1
    pattern: str = "moving"
    pattern_kwargs: dict = field(default_factory=dict)
    episode_len: int = 200
    actions: tuple = DEFAULT_ACTIONS
    c_mig: float = 1.0
    c_iter: float = 0.05
    c_fixed: float = 0.5
    c_locality: float = 0.0
    reward_mode: str = "time"       # "time": -step_time, "excess": -(step_time - ideal_time)
    mig_aggregate: str = "max"      # "max": 링크 병렬 전송 (PE 최대 송신량), "mean": 평균
    features: tuple = ALL_FEATURES
    since_cap: int = 50
    warm_start: bool = False        # True면 reset 시 초기 부하로 충분히 확산된 M에서 시작


class MeshLBEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None, **overrides):
        super().__init__()
        cfg = config or EnvConfig()
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise ValueError(f"알 수 없는 설정: {k}")
            setattr(cfg, k, v)
        cfg.features = tuple(cfg.features)          # JSON 등에서 리스트로 와도 튜플로 고정
        unknown = set(cfg.features) - set(ALL_FEATURES)
        if unknown:
            raise ValueError(f"알 수 없는 feature: {unknown}")
        if cfg.reward_mode not in ("time", "excess"):
            raise ValueError("reward_mode는 'time' 또는 'excess'")
        if cfg.mig_aggregate not in ("max", "mean"):
            raise ValueError("mig_aggregate는 'max' 또는 'mean'")
        self.cfg = cfg

        self.mesh = Mesh2D(cfg.height, cfg.width, cfg.cells_per_pe)
        self.pattern = make_pattern(cfg.pattern, self.mesh.cell_H, self.mesh.cell_W,
                                    **cfg.pattern_kwargs)
        self.actions = tuple((float(a), int(k)) for a, k in cfg.actions)
        self.ref_load = self.pattern.base * self.mesh.C / self.mesh.P

        # 셀 c의 초기 PE와 각 PE 사이 hop 거리 (지역성 지표용), (C, P)
        home = self.mesh.initial_ownership().argmax(axis=1)
        self._home_dist = self.mesh.hop_distance(home[:, None], np.arange(self.mesh.P)[None, :])

        self.action_space = spaces.Discrete(len(self.actions))
        self.obs_dim = sum(len(self.actions) if f == "last_action" else 1 for f in cfg.features)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32)

    # ------------------------------------------------------------------ 내부 통계
    def _stats(self, L: np.ndarray) -> dict:
        mean = L.mean()
        src, dst = self.mesh.edges[:, 0], self.mesh.edges[:, 1]
        return {
            "imbalance": L.max() / mean - 1.0,
            "cv": L.std() / mean,
            "max_grad": float(np.max(L[src] - L[dst])) / mean if len(src) else 0.0,
            "mean": mean,
        }

    def current_imbalance(self) -> float:
        """현재(행동 전) max/mean - 1. 휴리스틱 베이스라인이 사용."""
        L = self.w @ self.M
        return float(L.max() / L.mean() - 1.0)

    def _obs(self) -> np.ndarray:
        L = self.w @ self.M
        st = self._stats(L)
        vals = {
            "imbalance": st["imbalance"],
            "cv": st["cv"],
            "d_imbalance": st["imbalance"] - self._prev_imbalance,
            "change_rate": np.abs(L - self._L_after).sum() / L.sum(),
            "max_grad": st["max_grad"],
            "load_level": st["mean"] / self.ref_load,
            "since_last": min(self._since_last, self.cfg.since_cap) / self.cfg.since_cap,
            "time_frac": self.t / self.cfg.episode_len,
        }
        parts = []
        for f in self.cfg.features:
            if f == "last_action":
                oh = np.zeros(len(self.actions))
                oh[self._last_action] = 1.0
                parts.extend(oh)
            else:
                parts.append(vals[f])
        return np.asarray(parts, dtype=np.float32)

    # ------------------------------------------------------------------ Gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.t = 0
        self.w = self.pattern.reset(self.np_random)
        self.M = self.mesh.initial_ownership()
        if self.cfg.warm_start:
            self.M, _ = diffuse(self.w, self.M, self.mesh, 0.2, 200)
        self._L_after = self.w @ self.M
        self._prev_imbalance = self._stats(self._L_after)["imbalance"]
        self._since_last = self.cfg.since_cap
        self._last_action = 0
        obs = self._obs()
        return obs, {"loads": self._L_after.copy()}

    def step(self, action):
        a = int(action)
        if not self.action_space.contains(a):
            raise ValueError(f"잘못된 행동: {action}")
        alpha, k = self.actions[a]
        cfg = self.cfg

        mig_time = 0.0
        volume = 0.0
        if k > 0:
            self.M, dinfo = diffuse(self.w, self.M, self.mesh, alpha, k)
            per_iter = dinfo["max_outflow_per_iter"] if cfg.mig_aggregate == "max" \
                else dinfo["volume_per_iter"] / self.mesh.P
            mig_time = cfg.c_mig * float(per_iter.sum())
            volume = dinfo["volume"]
            self._since_last = 0
        else:
            self._since_last += 1

        L = self.w @ self.M
        compute_time = float(L.max())
        overhead = cfg.c_iter * k + (cfg.c_fixed if k > 0 else 0.0)
        # 평균 hop 변위: 작업 한 단위가 원래 PE에서 몇 hop 떨어진 곳에서 계산되는가
        displacement = float((self.w[:, None] * self.M * self._home_dist).sum() / self.w.sum())
        locality_time = cfg.c_locality * displacement
        step_time = compute_time + mig_time + overhead + locality_time
        ideal_time = float(L.mean())
        excess = step_time - ideal_time if cfg.reward_mode == "excess" else step_time
        reward = -excess / self.ref_load

        info = {
            "step_time": step_time,
            "compute_time": compute_time,
            "mig_time": mig_time,
            "overhead": overhead,
            "locality_time": locality_time,
            "ideal_time": ideal_time,           # 완벽 균등 + 비용 0 일 때의 하한
            "volume": volume,                   # 이동량 x hop 총합
            "imbalance_after": compute_time / ideal_time - 1.0,
            "displacement": displacement,
            "alpha": alpha,
            "k": k,
        }

        # 다음 스텝으로 진행
        self._L_after = L
        self._prev_imbalance = info["imbalance_after"]   # d_imbalance = 패턴에 의한 변화
        self._last_action = a
        self.t += 1
        self.w = self.pattern.step()
        obs = self._obs()
        truncated = self.t >= cfg.episode_len
        return obs, reward, False, truncated, info


def make_env(pattern: str = "moving", **overrides) -> MeshLBEnv:
    return MeshLBEnv(EnvConfig(pattern=pattern), **overrides)
