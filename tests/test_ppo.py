"""PPO 구현 검증: GAE, 에피소드 경계, old log-prob 일관성, 저장/불러오기, 재현성, 롤아웃 bootstrap."""
import numpy as np
import pytest
import torch

from agents.ppo import GreedyPolicy, PPOAgent, PPOConfig, compute_gae, train
from baselines.heuristics import run_episode
from envs import make_env


def test_gae_hand_computed():
    r = np.array([1.0, 2.0], np.float32)
    v = np.array([0.5, 1.0], np.float32)
    nv = np.array([1.0, 3.0], np.float32)          # V(s1)=1.0 (=v[1]), V(s2)=3.0
    d = np.array([0.0, 0.0], np.float32)
    g, lam = 0.9, 0.8
    adv, ret = compute_gae(r, v, nv, d, g, lam)
    d1 = 2.0 + g * 3.0 - 1.0                        # 3.7
    d0 = 1.0 + g * 1.0 - 0.5                        # 1.4
    np.testing.assert_allclose(adv, [d0 + g * lam * d1, d1], rtol=1e-6)
    np.testing.assert_allclose(ret, adv + v, rtol=1e-6)


def test_gae_lambda1_equals_discounted_return():
    rng = np.random.default_rng(0)
    T, g = 7, 0.95
    r = rng.standard_normal(T).astype(np.float32)
    v = rng.standard_normal(T).astype(np.float32)
    nv = np.append(v[1:], 0.0).astype(np.float32)
    d = np.zeros(T, np.float32); d[-1] = 1.0        # 마지막에 종료, bootstrap 없음
    _, ret = compute_gae(r, v, nv, d, g, 1.0)
    expect = [sum(g ** k * r[t + k] for k in range(T - t)) for t in range(T)]
    np.testing.assert_allclose(ret, expect, rtol=1e-5)


def test_gae_cuts_at_episode_boundary():
    r = np.array([1.0, 100.0], np.float32)
    v = np.zeros(2, np.float32)
    nv = np.array([5.0, 0.0], np.float32)           # done 이면 next value 는 무시돼야 함
    d = np.array([1.0, 0.0], np.float32)
    adv, _ = compute_gae(r, v, nv, d, 0.99, 0.95)
    assert adv[0] == pytest.approx(1.0)             # 다음 에피소드의 100 이 새어 들어오지 않음


def test_old_logp_matches_policy_before_update():
    ag = PPOAgent(5, 4, PPOConfig(hidden=16), seed=0)
    obs = np.random.default_rng(1).standard_normal(5).astype(np.float32)
    a, logp, v = ag.step(obs)
    with torch.no_grad():
        x = torch.as_tensor(obs).unsqueeze(0)
        assert ag.ac.dist(x).log_prob(torch.tensor([a])).item() == pytest.approx(logp, abs=1e-6)
        assert ag.ac.value(x).item() == pytest.approx(v, abs=1e-6)


def test_initial_policy_near_uniform():
    ag = PPOAgent(12, 4, PPOConfig(), seed=0)
    p = ag.ac.dist(torch.randn(32, 12)).probs
    assert torch.allclose(p, torch.full_like(p, 0.25), atol=0.02)


def test_save_load_roundtrip(tmp_path):
    ag = PPOAgent(5, 4, PPOConfig(hidden=16), seed=2)
    x = np.random.default_rng(0).standard_normal((10, 5)).astype(np.float32)
    ag.save(tmp_path / "p.pt")
    ag2 = PPOAgent.load(tmp_path / "p.pt")
    assert [ag.greedy(o) for o in x] == [ag2.greedy(o) for o in x]


def _short(seed):
    env = make_env("moving", episode_len=50)
    cfg = PPOConfig(total_steps=256, n_steps=128, minibatch_size=32, n_epochs=2, hidden=16)
    eps = []
    agent = train(env, cfg, seed, lambda ep: 500 + ep, on_episode=eps.append)
    return agent, eps


def test_training_reproducible_and_logs_episodes():
    torch.set_num_threads(1)
    (a1, e1), (a2, _) = _short(0), _short(0)
    for p1, p2 in zip(a1.ac.parameters(), a2.ac.parameters()):
        torch.testing.assert_close(p1, p2)
    assert len(e1) == 256 // 50                     # 50 스텝 에피소드 5개 완료
    assert a1.n_updates == 2


def test_greedy_policy_runs_in_eval_loop():
    ag = PPOAgent(make_env("moving").observation_space.shape[0], 4, PPOConfig(hidden=16))
    m = run_episode(make_env("moving", episode_len=20), GreedyPolicy(ag), seed=0)
    assert sum(m["action_hist"]) == 20
