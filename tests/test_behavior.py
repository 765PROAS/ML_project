"""행동 분석 유틸 검증: 임계값 규칙 적합, 버스트 구성, 스텝별 기록."""
import numpy as np
import pytest

from analysis.behavior import burst_composition, fit_threshold_rule, trace_episode
from baselines.heuristics import Threshold, run_episode
from envs import make_env


def test_fit_threshold_perfect_rule():
    imb = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    reb = (imb > 0.35).astype(int)
    th, acc = fit_threshold_rule(imb, reb)
    assert acc == 1.0
    assert 0.3 < th < 0.4


def test_fit_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    imb = rng.uniform(0, 2, 300)
    reb = ((imb > 0.8) ^ (rng.random(300) < 0.1)).astype(int)   # 잡음 10%
    th, acc = fit_threshold_rule(imb, reb)
    grid = np.concatenate([[-1], np.sort(imb), [3]])
    brute = max(((imb > g).astype(int) == reb).mean() for g in grid)
    assert acc == pytest.approx(brute)
    assert ((imb > th).astype(int) == reb).mean() == pytest.approx(acc)


def test_fit_threshold_all_or_nothing():
    imb = np.array([0.1, 0.5, 0.9])
    assert fit_threshold_rule(imb, np.ones(3, int))[1] == 1.0
    assert fit_threshold_rule(imb, np.zeros(3, int))[1] == 1.0


def test_burst_composition_split():
    env = make_env("burst", pattern_kwargs={"p_burst": 0.0})
    env.reset(seed=0)
    env.pattern.bursts = [{"center": np.array([1.0, 1.0]), "amp": 2.0, "decay": np.exp(-1 / 3.0)},
                          {"center": np.array([5.0, 5.0]), "amp": 7.0, "decay": np.exp(-1 / 40.0)}]
    assert burst_composition(env) == pytest.approx((2.0, 7.0))
    assert burst_composition(make_env("moving")) == (0.0, 0.0)


def test_trace_matches_run_episode():
    env = make_env("burst", episode_len=50)
    rows = trace_episode(env, Threshold(0.25, 3), seed=7)
    m = run_episode(make_env("burst", episode_len=50), Threshold(0.25, 3), seed=7)
    assert len(rows) == 50 and [r["t"] for r in rows] == list(range(50))
    assert sum(r["step_time"] for r in rows) == pytest.approx(m["total_time"])
    assert np.mean([r["rebalance"] for r in rows]) == pytest.approx(m["rebalance_frac"])
    # 임계값 정책: 기록된 행동 전 불균형과 결정이 정확히 일치
    assert all(r["rebalance"] == int(r["imbalance"] > 0.25) for r in rows)
