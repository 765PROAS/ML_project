"""확산 연산 검증: 보존, 비음수, 수렴, 이동 비용, 참조 구현과의 일치."""
import numpy as np
import pytest

from envs.mesh import Mesh2D, diffuse, diffusion_step


def reference_step(w, M, mesh, alpha):
    """간선 하나씩 이동시키는 느린 참조 구현 (K 행렬 구현과 비교용)."""
    L = w @ M
    M_new = M.copy()
    vol = 0.0
    for p, q in mesh.edges:
        f = alpha * max(L[p] - L[q], 0.0)
        if f > 0:
            moved = M[:, p] * (f / L[p])      # 원래 M 기준 (동시 갱신)
            M_new[:, p] -= moved
            M_new[:, q] += moved
            vol += f
    return M_new, vol


def random_case(rng, H=5, W=6, s=1):
    mesh = Mesh2D(H, W, s)
    w = rng.uniform(0.1, 10.0, size=mesh.C)
    return mesh, w, mesh.initial_ownership()


# ---------------------------------------------------------------- 위상
def test_edges_count_and_symmetry():
    mesh = Mesh2D(4, 5)
    # 방향 간선 수 = 2 * (수평 간선 + 수직 간선)
    assert len(mesh.edges) == 2 * (4 * 4 + 3 * 5)
    pairs = {tuple(e) for e in mesh.edges}
    assert all((q, p) in pairs for p, q in pairs)
    assert all(mesh.hop_distance(p, q) == 1 for p, q in pairs)


def test_initial_ownership_blocks():
    mesh = Mesh2D(3, 4, cells_per_pe=2)
    M = mesh.initial_ownership()
    assert M.shape == (mesh.C, mesh.P) == (6 * 8, 12)
    np.testing.assert_allclose(M.sum(axis=1), 1.0)
    # PE마다 정확히 s*s 개의 셀
    np.testing.assert_allclose(M.sum(axis=0), 4.0)


# ---------------------------------------------------------------- 보존 / 비음수
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2, 0.25])
def test_conservation_and_nonnegativity(alpha):
    rng = np.random.default_rng(0)
    for s in (1, 2):
        mesh, w, M = random_case(rng, s=s)
        total = (w @ M).sum()
        for _ in range(30):
            M, _ = diffusion_step(w, M, mesh, alpha)
            np.testing.assert_allclose((w @ M).sum(), total, rtol=1e-12)   # 총부하 보존
            np.testing.assert_allclose(M.sum(axis=1), 1.0, atol=1e-12)     # 셀 단위 보존
            assert M.min() >= 0.0                                          # 비음수


def test_alpha_out_of_range_rejected():
    mesh = Mesh2D(2, 2)
    with pytest.raises(ValueError):
        diffusion_step(np.ones(4), mesh.initial_ownership(), mesh, 0.3)


def test_matches_reference_implementation():
    rng = np.random.default_rng(1)
    mesh, w, M = random_case(rng, s=2)
    M_ref = M.copy()
    for _ in range(10):
        M, info = diffusion_step(w, M, mesh, 0.2)
        M_ref, vol_ref = reference_step(w, M_ref, mesh, 0.2)
        np.testing.assert_allclose(M, M_ref, atol=1e-12)
        assert info["volume"] == pytest.approx(vol_ref)


def test_net_flow_is_linear_diffusion():
    """순 흐름은 L_new = L - alpha * (그래프 라플라시안) @ L 과 같아야 한다."""
    rng = np.random.default_rng(2)
    mesh, w, M = random_case(rng)
    L = w @ M
    A = np.zeros((mesh.P, mesh.P))
    A[mesh.edges[:, 0], mesh.edges[:, 1]] = 1.0
    lap = np.diag(A.sum(1)) - A
    M_new, _ = diffusion_step(w, M, mesh, 0.15)
    np.testing.assert_allclose(w @ M_new, L - 0.15 * lap @ L, atol=1e-10)


# ---------------------------------------------------------------- 수렴
def test_converges_to_uniform_on_static_load():
    rng = np.random.default_rng(3)
    mesh = Mesh2D(8, 8)
    w = rng.uniform(0.5, 5.0, size=mesh.C)
    w[10] += 50.0                                  # 강한 핫스팟
    M, _ = diffuse(w, mesh.initial_ownership(), mesh, 0.2, 800)
    L = w @ M
    np.testing.assert_allclose(L, L.mean(), rtol=1e-5)


def test_already_balanced_no_flow():
    mesh = Mesh2D(4, 4)
    M, info = diffuse(np.ones(mesh.C), mesh.initial_ownership(), mesh, 0.2, 5)
    assert info["volume"] == 0.0
    np.testing.assert_allclose(M, mesh.initial_ownership())


# ---------------------------------------------------------------- 이동 비용
def test_migration_volume_hand_computed():
    """1x2 메시, w=[3,1], alpha=0.25: L차 2 -> 0.5 이동."""
    mesh = Mesh2D(1, 2)
    w = np.array([3.0, 1.0])
    M, info = diffusion_step(w, mesh.initial_ownership(), mesh, 0.25)
    assert info["volume"] == pytest.approx(0.5)
    np.testing.assert_allclose(info["outflow"], [0.5, 0.0])
    np.testing.assert_allclose(w @ M, [2.5, 1.5])
    # PE0 이 보낸 0.5 는 전부 셀0 의 작업 (셀0 의 1/6)
    np.testing.assert_allclose(M, [[1 - 1 / 6, 1 / 6], [0.0, 1.0]])


def test_multi_hop_counted_per_iteration():
    """1x3 메시에서 2 hop 이동한 작업은 이동량 x hop 에 2번 계상된다.
    따라서 (작업량 x 실제 hop 변위) 합 <= 총 이동량 (삼각부등식)."""
    mesh = Mesh2D(1, 3)
    w = np.array([9.0, 0.0, 0.0]) + 1e-9
    M, info = diffuse(w, mesh.initial_ownership(), mesh, 0.2, 20)
    home = np.arange(3)
    dist = mesh.hop_distance(home[:, None], home[None, :])
    displacement_work = (w[:, None] * M * dist).sum()
    assert (w @ M)[2] > 0                         # 2 hop 떨어진 PE까지 도달
    assert displacement_work <= info["volume"] + 1e-9
