"""Gymnasium 환경 검증: API, 재현성, 비용 계산, 보존, feature 마스킹."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from envs import ALL_FEATURES, PATTERNS, make_env


@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_gymnasium_api(pattern):
    env = make_env(pattern, height=8, width=8, episode_len=20)
    check_env(env, skip_render_check=True)


def rollout(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    out = [obs]
    rewards = []
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        out.append(obs)
        rewards.append(r)
    return np.stack(out), np.array(rewards)


@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_same_seed_same_episode(pattern):
    actions = np.random.default_rng(0).integers(0, 4, size=60)
    kw = dict(height=8, width=8, episode_len=60, pattern_kwargs={"noise": 0.05})
    o1, r1 = rollout(make_env(pattern, **kw), 3, actions)
    o2, r2 = rollout(make_env(pattern, **kw), 3, actions)
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(r1, r2)
    o3, _ = rollout(make_env(pattern, **kw), 4, actions)
    assert not np.array_equal(o1, o3)


def test_episode_truncates_at_length():
    env = make_env("static", height=4, width=4, episode_len=5)
    env.reset(seed=0)
    for t in range(5):
        _, _, term, trunc, _ = env.step(0)
        assert not term
        assert trunc == (t == 4)


@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_load_conserved_through_env(pattern):
    env = make_env(pattern, height=8, width=8, episode_len=50)
    env.reset(seed=0)
    rng = np.random.default_rng(1)
    for _ in range(50):
        w_before = env.w.copy()
        _, _, _, _, info = env.step(int(rng.integers(4)))
        # 이번 스텝 계산 시점의 PE 부하 합 = 셀 작업량 합
        assert info["ideal_time"] * env.mesh.P == pytest.approx(w_before.sum())
        np.testing.assert_allclose(env.M.sum(axis=1), 1.0, atol=1e-10)
        assert env.M.min() >= 0


def test_step_time_decomposition():
    env = make_env("static", height=8, width=8, c_mig=0.7, c_iter=0.03, c_fixed=0.11,
                   c_locality=0.2)
    env.reset(seed=0)
    _, r, _, _, info = env.step(3)
    alpha, k = env.actions[3]
    assert info["k"] == k and info["alpha"] == alpha
    assert info["overhead"] == pytest.approx(0.03 * k + 0.11)
    assert info["locality_time"] == pytest.approx(0.2 * info["displacement"])
    total = info["compute_time"] + info["mig_time"] + info["overhead"] + info["locality_time"]
    assert info["step_time"] == pytest.approx(total)
    assert r == pytest.approx(-info["step_time"] / env.ref_load)


def test_noop_has_no_cost_and_no_migration():
    env = make_env("static", height=8, width=8)
    env.reset(seed=0)
    M0 = env.M.copy()
    _, _, _, _, info = env.step(0)
    assert info["mig_time"] == info["overhead"] == info["volume"] == 0.0
    np.testing.assert_array_equal(env.M, M0)


def test_mig_time_matches_max_outflow():
    """mig_aggregate='max': 마이그레이션 시간 = c_mig * sum_iter max_p 송신량."""
    from envs.mesh import diffuse
    env = make_env("static", height=8, width=8, c_mig=2.0)
    env.reset(seed=0)
    alpha, k = env.actions[2]
    _, dinfo = diffuse(env.w, env.M.copy(), env.mesh, alpha, k)
    _, _, _, _, info = env.step(2)
    assert info["mig_time"] == pytest.approx(2.0 * dinfo["max_outflow_per_iter"].sum())
    assert info["volume"] == pytest.approx(dinfo["volume"])


def test_rebalancing_reduces_compute_time_on_static():
    env = make_env("static", height=8, width=8)
    env.reset(seed=0)
    _, _, _, _, info0 = env.step(0)
    _, _, _, _, info1 = env.step(3)
    assert info1["compute_time"] < info0["compute_time"]


def test_feature_masking_changes_obs_dim():
    full = make_env("moving", height=4, width=4)
    assert full.observation_space.shape[0] == len(ALL_FEATURES) - 1 + len(full.actions)
    reduced = make_env("moving", height=4, width=4, features=("imbalance", "since_last"))
    obs, _ = reduced.reset(seed=0)
    assert obs.shape == (2,)
    with pytest.raises(ValueError):
        make_env("moving", features=("nope",))


def test_excess_reward_same_dynamics_shifted_by_ideal():
    """reward_mode='excess': 같은 행동열이면 상태·지표는 같고, 보상은 ideal_time 만큼만 다르다."""
    actions = np.random.default_rng(2).integers(0, 4, size=40)
    envs = [make_env("burst", episode_len=40, reward_mode=m) for m in ("time", "excess")]
    for e in envs:
        e.reset(seed=11)
    for a in actions:
        (o1, r1, _, _, i1), (o2, r2, _, _, i2) = (e.step(int(a)) for e in envs)
        np.testing.assert_array_equal(o1, o2)
        assert i1["step_time"] == i2["step_time"]
        assert r2 == pytest.approx(r1 + i1["ideal_time"] / envs[0].ref_load)
    with pytest.raises(ValueError):
        make_env("moving", reward_mode="nope")
