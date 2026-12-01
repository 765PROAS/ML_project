"""DQN (직접 구현). 강의 예제 slide6/ex016_cartpole_dqn.py 의 구조(Qnet, DuelingQnet, ReplayBuffer,
DQN / Double DQN 타깃)를 기반으로, 이 환경에 맞게 다음을 바꿨다.

- 스텝 단위 업데이트: train_freq 스텝마다 gradient_steps 회 (예제는 에피소드 끝에 10회)
- 타깃 네트워크: target_update 스텝마다 hard copy (예제는 20 에피소드마다)
- 시간 제한 종료(truncation)는 bootstrap: done mask 에는 terminated 만 반영
  (이 환경은 terminated 가 항상 False, 관측에 time_frac 이 있어 시간 정보는 상태에 포함)
- Huber loss, gradient clipping, 보상 스케일링 (Q 값 크기를 O(10) 으로)
- epsilon: 총 스텝의 eps_frac 동안 eps_start -> eps_end 선형 감소
- numpy 기반 고정 크기 replay buffer (deque + 파이썬 리스트보다 빠름)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DQNConfig:
    total_steps: int = 200_000
    lr: float = 5e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 5_000
    train_freq: int = 1
    gradient_steps: int = 1
    target_update: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_frac: float = 0.3
    hidden: int = 128
    double: bool = True
    dueling: bool = False
    reward_scale: float = 0.1
    grad_clip: float = 10.0

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------- 네트워크
class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class DuelingQNet(nn.Module):
    """Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc_value = nn.Linear(hidden, hidden)
        self.fc_adv = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, 1)
        self.adv = nn.Linear(hidden, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        v = self.value(F.relu(self.fc_value(x)))
        a = self.adv(F.relu(self.fc_adv(x)))
        return v + a - a.mean(dim=1, keepdim=True)


# ---------------------------------------------------------------------- 리플레이 버퍼
class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)   # 1.0 = terminated (bootstrap 안 함)
        self.ptr = 0
        self.size = 0

    def put(self, s, a, r, s2, terminated: bool):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int):
        idx = self.rng.integers(0, self.size, size=n)
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]),
                torch.from_numpy(self.r[idx]), torch.from_numpy(self.s2[idx]),
                torch.from_numpy(self.done[idx]))

    def __len__(self):
        return self.size


# ---------------------------------------------------------------------- 에이전트
def dqn_targets(q_target_next: torch.Tensor, r: torch.Tensor, done: torch.Tensor, gamma: float,
                q_online_next: torch.Tensor | None = None) -> torch.Tensor:
    """TD 타깃 y = r + gamma * (1 - done) * Q_target(s', a*).

    q_online_next 가 주어지면 Double DQN: a* = argmax_a Q_online(s', a),
    아니면 표준 DQN: a* = argmax_a Q_target(s', a).
    """
    if q_online_next is None:
        next_v = q_target_next.max(dim=1).values
    else:
        a_star = q_online_next.argmax(dim=1, keepdim=True)
        next_v = q_target_next.gather(1, a_star).squeeze(1)
    return r + gamma * (1.0 - done) * next_v


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig, seed: int = 0):
        self.cfg = cfg
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        Net = DuelingQNet if cfg.dueling else QNet
        self.q = Net(obs_dim, n_actions, cfg.hidden)
        self.q_target = Net(obs_dim, n_actions, cfg.hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, obs_dim, self.rng)
        self.n_updates = 0

    def epsilon(self, step: int) -> float:
        c = self.cfg
        frac = min(1.0, step / max(1, c.eps_frac * c.total_steps))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.no_grad()
    def greedy(self, obs: np.ndarray) -> int:
        return int(self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax(1).item())

    def act(self, obs: np.ndarray, eps: float) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        return self.greedy(obs)

    def update(self) -> float:
        c = self.cfg
        s, a, r, s2, done = self.buffer.sample(c.batch_size)
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_t_next = self.q_target(s2)
            q_o_next = self.q(s2) if c.double else None
            y = dqn_targets(q_t_next, r, done, c.gamma, q_o_next)
        loss = F.smooth_l1_loss(q_sa, y)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), c.grad_clip)
        self.optimizer.step()
        self.n_updates += 1
        return float(loss.item())

    def sync_target(self):
        self.q_target.load_state_dict(self.q.state_dict())

    # 저장 / 불러오기 --------------------------------------------------------
    def save(self, path, extra: dict | None = None):
        torch.save({"state_dict": self.q.state_dict(), "cfg": self.cfg.to_dict(),
                    "obs_dim": self.q.fc1.in_features, "n_actions": self.n_actions,
                    **(extra or {})}, path)

    @classmethod
    def load(cls, path) -> "DQNAgent":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(ck["obs_dim"], ck["n_actions"], DQNConfig(**ck["cfg"]))
        agent.q.load_state_dict(ck["state_dict"])
        agent.sync_target()
        return agent


class GreedyPolicy:
    """baselines.run_episode 와 호환되는 평가용 래퍼 (탐색 없음)."""
    name = "dqn"

    def __init__(self, agent: DQNAgent):
        self.agent = agent

    def reset(self):
        pass

    def act(self, obs, env):
        return self.agent.greedy(obs)


def train(env, cfg: DQNConfig, run_seed: int, env_seed_fn, on_episode=None, on_eval=None,
          eval_interval: int = 10_000):
    """DQN 학습 루프.

    env_seed_fn(episode) -> 학습 에피소드의 환경 seed
    on_episode(dict)     : 에피소드 종료마다 호출 (학습 로그)
    on_eval(step, agent) : eval_interval 스텝마다 호출 (학습 곡선용 평가)
    """
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg, seed=run_seed)
    episode = 0
    obs, _ = env.reset(seed=env_seed_fn(episode))
    ep_ret, ep_time, ep_ideal, losses = 0.0, 0.0, 0.0, []
    for step in range(1, cfg.total_steps + 1):
        eps = agent.epsilon(step)
        a = agent.act(obs, eps)
        obs2, r, terminated, truncated, info = env.step(a)
        agent.buffer.put(obs, a, r * cfg.reward_scale, obs2, terminated)
        obs = obs2
        ep_ret += r
        ep_time += info["step_time"]
        ep_ideal += info["ideal_time"]

        if step >= cfg.learning_starts and step % cfg.train_freq == 0:
            for _ in range(cfg.gradient_steps):
                losses.append(agent.update())
        if step % cfg.target_update == 0:
            agent.sync_target()

        if terminated or truncated:
            if on_episode:
                on_episode({"step": step, "episode": episode, "return": ep_ret,
                            "total_time": ep_time, "efficiency": ep_ideal / ep_time,
                            "epsilon": eps,
                            "loss": float(np.mean(losses)) if losses else float("nan")})
            episode += 1
            obs, _ = env.reset(seed=env_seed_fn(episode))
            ep_ret, ep_time, ep_ideal, losses = 0.0, 0.0, 0.0, []

        if on_eval and step % eval_interval == 0:
            on_eval(step, agent)
    return agent
