"""PPO-Clip (직접 구현). 강의 예제 slide9/ex022_cartpole_ppo.py 의 구조(정책·가치 네트워크,
GAE 어드밴티지, 클리핑된 surrogate loss, K epoch 반복)를 기반으로 다음을 보완했다.

- 롤아웃: 고정 길이 n_steps 를 모은 뒤 업데이트 (예제는 T_horizon=20 마다)
- 미니배치 SGD: n_epochs x (n_steps / minibatch_size)
- 어드밴티지 정규화 (미니배치 단위), 엔트로피 보너스, gradient clipping
- 시간 제한 종료(truncation) bootstrap: 잘린 스텝에서 r <- r + gamma * V(s_마지막) 후 에피소드 경계로 처리
  (terminated 는 bootstrap 없음. 이 환경은 terminated 가 항상 False)
- 가치 타깃 = GAE 어드밴티지 + V_old (λ-return)
- 정책·가치 네트워크 분리 (같은 크기의 MLP), 학습률 선형 감소(선택)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    total_steps: int = 200_000
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    n_steps: int = 2048
    n_epochs: int = 10
    minibatch_size: int = 256
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    reward_scale: float = 0.1
    lr_anneal: bool = True

    def to_dict(self):
        return asdict(self)


def mlp(inp: int, out: int, hidden: int, out_gain: float) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                        nn.Linear(hidden, out))
    for i, layer in enumerate(l for l in net if isinstance(l, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=out_gain if i == 2 else np.sqrt(2))
        nn.init.zeros_(layer.bias)
    return net


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.pi_net = mlp(obs_dim, n_actions, hidden, out_gain=0.01)   # 초기 정책 ≈ 균등
        self.v_net = mlp(obs_dim, 1, hidden, out_gain=1.0)

    def dist(self, x) -> Categorical:
        return Categorical(logits=self.pi_net(x))

    def value(self, x) -> torch.Tensor:
        return self.v_net(x).squeeze(-1)


def compute_gae(rewards, values, next_values, dones, gamma: float, lam: float):
    """GAE(λ).  dones[t]=1 이면 t 가 에피소드의 마지막 스텝 (t+1 로 이어지지 않음).

    next_values[t] = V(s_{t+1}). 에피소드 경계에서는 (1 - done) 으로 끊긴다.
    잘린(truncated) 스텝의 bootstrap 은 호출 전에 rewards 에 gamma * V(s_last) 로 더해 둔다.
    반환: (advantages, returns = advantages + values)
    """
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values[t] * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values


class PPOAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: PPOConfig, seed: int = 0):
        self.cfg = cfg
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.ac = ActorCritic(obs_dim, n_actions, cfg.hidden)
        self.optimizer = torch.optim.Adam(self.ac.parameters(), lr=cfg.lr, eps=1e-5)
        self.n_updates = 0

    @torch.no_grad()
    def step(self, obs: np.ndarray):
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        d = self.ac.dist(x)
        a = d.sample()
        return int(a.item()), float(d.log_prob(a).item()), float(self.ac.value(x).item())

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> float:
        return float(self.ac.value(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).item())

    @torch.no_grad()
    def greedy(self, obs: np.ndarray) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return int(self.ac.pi_net(x).argmax(1).item())

    def update(self, batch: dict) -> dict:
        c = self.cfg
        s = torch.as_tensor(batch["obs"])
        a = torch.as_tensor(batch["actions"])
        old_logp = torch.as_tensor(batch["logp"])
        adv_all = torch.as_tensor(batch["adv"])
        ret = torch.as_tensor(batch["returns"])
        n = len(a)
        stats = {"pi_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
        for _ in range(c.n_epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, c.minibatch_size):
                idx = torch.as_tensor(perm[start:start + c.minibatch_size])
                d = self.ac.dist(s[idx])
                logp = d.log_prob(a[idx])
                ratio = torch.exp(logp - old_logp[idx])
                adv = adv_all[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pi_loss = -torch.min(ratio * adv,
                                     torch.clamp(ratio, 1 - c.clip_eps, 1 + c.clip_eps) * adv).mean()
                v_loss = F.mse_loss(self.ac.value(s[idx]), ret[idx])
                ent = d.entropy().mean()
                loss = pi_loss + c.vf_coef * v_loss - c.ent_coef * ent
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    stats["pi_loss"].append(pi_loss.item())
                    stats["v_loss"].append(v_loss.item())
                    stats["entropy"].append(ent.item())
                    stats["approx_kl"].append(((ratio - 1) - torch.log(ratio)).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > c.clip_eps).float().mean().item())
        self.n_updates += 1
        return {k: float(np.mean(v)) for k, v in stats.items()}

    def save(self, path, extra: dict | None = None):
        torch.save({"state_dict": self.ac.state_dict(), "cfg": self.cfg.to_dict(),
                    "obs_dim": self.obs_dim, "n_actions": self.n_actions, **(extra or {})}, path)

    @classmethod
    def load(cls, path) -> "PPOAgent":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(ck["obs_dim"], ck["n_actions"], PPOConfig(**ck["cfg"]))
        agent.ac.load_state_dict(ck["state_dict"])
        return agent


class GreedyPolicy:
    """평가용: 정책 확률이 가장 큰 행동 (결정적). baselines.run_episode 와 호환."""
    name = "ppo"

    def __init__(self, agent: PPOAgent):
        self.agent = agent

    def reset(self):
        pass

    def act(self, obs, env):
        return self.agent.greedy(obs)


def train(env, cfg: PPOConfig, run_seed: int, env_seed_fn, on_episode=None, on_eval=None,
          eval_interval: int = 10_000):
    """PPO 학습 루프. 인터페이스는 agents.dqn.train 과 같다."""
    obs_dim, n_act = env.observation_space.shape[0], env.action_space.n
    agent = PPOAgent(obs_dim, n_act, cfg, seed=run_seed)
    N = cfg.n_steps
    buf = {"obs": np.zeros((N, obs_dim), np.float32), "actions": np.zeros(N, np.int64),
           "logp": np.zeros(N, np.float32), "values": np.zeros(N, np.float32),
           "next_values": np.zeros(N, np.float32), "rewards": np.zeros(N, np.float32),
           "dones": np.zeros(N, np.float32)}
    n_rollouts = max(1, cfg.total_steps // N)
    episode = 0
    obs, _ = env.reset(seed=env_seed_fn(episode))
    ep_ret, ep_time, ep_ideal = 0.0, 0.0, 0.0
    upd = {}
    step = 0
    for it in range(n_rollouts):
        if cfg.lr_anneal:
            for g in agent.optimizer.param_groups:
                g["lr"] = cfg.lr * (1.0 - it / n_rollouts)
        for t in range(N):
            a, logp, v = agent.step(obs)
            obs2, r, terminated, truncated, info = env.step(a)
            step += 1
            r_s = r * cfg.reward_scale
            buf["obs"][t], buf["actions"][t], buf["logp"][t], buf["values"][t] = obs, a, logp, v
            ep_ret += r
            ep_time += info["step_time"]
            ep_ideal += info["ideal_time"]
            if terminated or truncated:
                if truncated and not terminated:
                    r_s += cfg.gamma * agent.value(obs2)      # 잘린 에피소드 bootstrap
                buf["dones"][t] = 1.0
                buf["next_values"][t] = 0.0
                if on_episode:
                    on_episode({"step": step, "episode": episode, "return": ep_ret,
                                "total_time": ep_time, "efficiency": ep_ideal / ep_time, **upd})
                episode += 1
                obs, _ = env.reset(seed=env_seed_fn(episode))
                ep_ret, ep_time, ep_ideal = 0.0, 0.0, 0.0
            else:
                buf["dones"][t] = 0.0
                obs = obs2
                buf["next_values"][t] = np.nan          # 아래에서 다음 스텝의 V 로 채움
            buf["rewards"][t] = r_s
            if on_eval and step % eval_interval == 0:
                on_eval(step, agent)
        # 이어지는 스텝의 next_value = 다음 칸의 value, 롤아웃 마지막은 현재 obs 의 V
        cont = buf["dones"] == 0
        nv = np.append(buf["values"][1:], agent.value(obs))
        buf["next_values"][cont] = nv[cont]
        adv, ret = compute_gae(buf["rewards"], buf["values"], buf["next_values"], buf["dones"],
                               cfg.gamma, cfg.gae_lambda)
        upd = agent.update({"obs": buf["obs"], "actions": buf["actions"], "logp": buf["logp"],
                            "adv": adv, "returns": ret})
    return agent
