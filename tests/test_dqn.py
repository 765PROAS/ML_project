"""DQN 구현 검증: TD 타깃, 버퍼, epsilon 스케줄, 저장/불러오기, 재현성, 간단한 학습."""
import numpy as np
import pytest
import torch

from agents.dqn import DQNAgent, DQNConfig, DuelingQNet, GreedyPolicy, ReplayBuffer, dqn_targets, train
from baselines.heuristics import run_episode
from envs import make_env


def test_targets_standard_vs_double():
    q_t = torch.tensor([[1.0, 5.0, 2.0], [0.0, -1.0, 3.0]])     # 타깃 네트워크 Q(s')
    q_o = torch.tensor([[9.0, 0.0, 0.0], [0.0, 0.0, 9.0]])      # 온라인 네트워크 Q(s')
    r = torch.tensor([1.0, 2.0])
    done = torch.tensor([0.0, 0.0])
    # 표준 DQN: max_a Q_t = [5, 3]
    np.testing.assert_allclose(dqn_targets(q_t, r, done, 0.5), [1 + 2.5, 2 + 1.5])
    # Double DQN: a* = argmax Q_o = [0, 2] -> Q_t = [1, 3]
    np.testing.assert_allclose(dqn_targets(q_t, r, done, 0.5, q_o), [1 + 0.5, 2 + 1.5])


def test_targets_terminal_mask():
    q_t = torch.tensor([[4.0, 4.0]])
    y = dqn_targets(q_t, torch.tensor([1.0]), torch.tensor([1.0]), 0.99)
    assert y.item() == pytest.approx(1.0)     # terminated: bootstrap 없음


def test_buffer_wraps_and_samples_valid():
    buf = ReplayBuffer(5, 2, np.random.default_rng(0))
    for i in range(8):
        buf.put(np.array([i, i]), i % 3, float(i), np.array([i + 1, i + 1]), False)
    assert len(buf) == 5
    assert set(buf.r.tolist()) == {3.0, 4.0, 5.0, 6.0, 7.0}   # 오래된 것부터 덮어씀
    s, a, r, s2, d = buf.sample(32)
    assert s.shape == (32, 2) and a.dtype == torch.int64
    np.testing.assert_allclose(s2[:, 0].numpy(), s[:, 0].numpy() + 1)   # 전이 쌍 유지


def test_epsilon_schedule():
    ag = DQNAgent(3, 2, DQNConfig(total_steps=1000, eps_start=1.0, eps_end=0.1, eps_frac=0.5))
    assert ag.epsilon(0) == pytest.approx(1.0)
    assert ag.epsilon(250) == pytest.approx(0.55)
    assert ag.epsilon(500) == pytest.approx(0.1)
    assert ag.epsilon(1000) == pytest.approx(0.1)


def test_dueling_mean_zero_advantage():
    net = DuelingQNet(4, 3, hidden=16)
    x = torch.randn(7, 4)
    q = net(x)
    v = net.value(torch.relu(net.fc_value(torch.relu(net.fc1(x)))))
    np.testing.assert_allclose(q.mean(1).detach().numpy(), v.squeeze(1).detach().numpy(), atol=1e-5)


def test_save_load_roundtrip(tmp_path):
    ag = DQNAgent(5, 4, DQNConfig(hidden=32, dueling=True), seed=3)
    x = np.random.default_rng(0).standard_normal((10, 5)).astype(np.float32)
    ag.save(tmp_path / "m.pt")
    ag2 = DQNAgent.load(tmp_path / "m.pt")
    assert [ag.greedy(o) for o in x] == [ag2.greedy(o) for o in x]


def _short_train(seed):
    env = make_env("moving", episode_len=50)
    cfg = DQNConfig(total_steps=600, learning_starts=200, buffer_size=1000, batch_size=16,
                    target_update=100, hidden=16)
    return train(env, cfg, seed, lambda ep: 1000 + ep)


def test_training_reproducible():
    torch.set_num_threads(1)
    a1, a2 = _short_train(0), _short_train(0)
    for p1, p2 in zip(a1.q.parameters(), a2.q.parameters()):
        torch.testing.assert_close(p1, p2)


def test_greedy_policy_runs_in_eval_loop():
    ag = DQNAgent(make_env("moving").observation_space.shape[0], 4, DQNConfig(hidden=16))
    m = run_episode(make_env("moving", episode_len=20), GreedyPolicy(ag), seed=0)
    assert sum(m["action_hist"]) == 20
