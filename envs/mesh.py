"""2D 메시 위상과 소유 행렬(ownership matrix) 기반 확산 로드밸런싱.

핵심 개념
---------
- 셀(cell): 시뮬레이션 도메인의 한 위치. 셀별 작업량 w[c]는 부하 패턴이 결정한다.
- PE: 계산을 수행하는 처리 소자. H x W 2D 메시, 4-이웃 연결.
- 소유 행렬 M (C x P): M[c, p] = 셀 c의 작업 중 PE p가 맡은 비율.
  각 행의 합은 1 (셀의 작업은 어딘가에 100% 할당됨), 모든 원소는 0 이상.
- PE 부하: L = w @ M

확산 1회(Jacobi, 동시 갱신)
--------------------------
L을 계산한 뒤, 모든 방향 간선 (p -> q)에 대해
    flow[p->q] = alpha * max(L[p] - L[q], 0)
p가 가진 작업을 비율 r = flow / L[p] 만큼, 셀 구성 그대로 q로 옮긴다.
이는 M_new = M @ K 로 쓸 수 있으며, K는 행 확률 행렬(row-stochastic)이다
(구현은 K를 만들지 않고 메시의 4방향 슬라이싱으로 같은 값을 계산한다):
    K[p, q] = r[p->q]      (p != q, 이웃)
    K[p, p] = 1 - sum_q r[p->q]
alpha <= 0.25 이면 sum_q r[p->q] <= 4 * alpha <= 1 이므로 K >= 0 이고,
따라서 M은 비음수와 행 합 1을 유지한다 (셀 단위 보존).

주의: 순 흐름은 alpha * (L[p] - L[q]) 로 선형 확산(열방정식 명시적 스킴)과 같다.
라플라시안 고유값이 [0, 8] 이므로 alpha = 0.25 에서는 체커보드 모드가 감쇠하지 않는다.
실사용 alpha는 0.25 미만을 권장한다.
"""
from __future__ import annotations

import numpy as np


class Mesh2D:
    """H x W PE 메시와 (선택적으로 더 세밀한) 셀 격자.

    cells_per_pe: PE 하나가 처음에 담당하는 셀 블록의 한 변 길이.
        1이면 셀 격자 = PE 격자 (C = P).
    """

    def __init__(self, height: int = 16, width: int = 16, cells_per_pe: int = 1):
        if height < 1 or width < 1 or cells_per_pe < 1:
            raise ValueError("height, width, cells_per_pe 는 1 이상이어야 합니다")
        self.H, self.W = height, width
        self.s = cells_per_pe
        self.P = height * width
        self.cell_H, self.cell_W = height * cells_per_pe, width * cells_per_pe
        self.C = self.cell_H * self.cell_W
        self.edges = self._build_edges()          # (E, 2) 방향 간선, 양방향 모두 포함
        self.degree = np.bincount(self.edges[:, 0], minlength=self.P)

    # ------------------------------------------------------------------ 위상
    def pe_index(self, i: int, j: int) -> int:
        return i * self.W + j

    def pe_coords(self, p: int) -> tuple[int, int]:
        return divmod(p, self.W)

    def _build_edges(self) -> np.ndarray:
        edges = []
        for i in range(self.H):
            for j in range(self.W):
                p = self.pe_index(i, j)
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.H and 0 <= nj < self.W:
                        edges.append((p, self.pe_index(ni, nj)))
        return np.asarray(edges, dtype=np.int64).reshape(-1, 2)

    def initial_ownership(self) -> np.ndarray:
        """셀 블록 -> PE 의 초기 소유 행렬 (각 셀은 자기 블록의 PE가 100% 소유)."""
        M = np.zeros((self.C, self.P))
        ci, cj = np.divmod(np.arange(self.C), self.cell_W)
        owner = (ci // self.s) * self.W + (cj // self.s)
        M[np.arange(self.C), owner] = 1.0
        return M

    def hop_distance(self, p: np.ndarray | int, q: np.ndarray | int) -> np.ndarray:
        """PE 간 맨해튼 거리 (메시 hop 수)."""
        pi, pj = np.divmod(np.asarray(p), self.W)
        qi, qj = np.divmod(np.asarray(q), self.W)
        return np.abs(pi - qi) + np.abs(pj - qj)


def pe_loads(w: np.ndarray, M: np.ndarray) -> np.ndarray:
    """PE 부하 L = w @ M."""
    return w @ M


def diffusion_step(w: np.ndarray, M: np.ndarray, mesh: Mesh2D, alpha: float):
    """확산 1회. (M_new, info) 반환.

    info:
        outflow   : (P,) PE별 송신 총량
        volume    : 이번 iteration 총 이동량 (= flow.sum(), 각 이동은 1 hop)
    """
    if not (0.0 <= alpha <= 0.25):
        raise ValueError(f"alpha는 [0, 0.25] 범위여야 합니다 (받은 값: {alpha})")
    H, W = mesh.H, mesh.W
    Lg = (w @ M).reshape(H, W)

    # 4방향 흐름. 각 배열은 "보내는 PE" 위치 기준.
    dh = Lg[:, :-1] - Lg[:, 1:]                  # (H, W-1): (i,j) vs (i,j+1)
    dv = Lg[:-1, :] - Lg[1:, :]                  # (H-1, W): (i,j) vs (i+1,j)
    f_right = alpha * np.maximum(dh, 0.0)        # (i,j)   -> (i,j+1)
    f_left = alpha * np.maximum(-dh, 0.0)        # (i,j+1) -> (i,j)
    f_down = alpha * np.maximum(dv, 0.0)         # (i,j)   -> (i+1,j)
    f_up = alpha * np.maximum(-dv, 0.0)          # (i+1,j) -> (i,j)

    outflow = np.zeros((H, W))
    outflow[:, :-1] += f_right
    outflow[:, 1:] += f_left
    outflow[:-1, :] += f_down
    outflow[1:, :] += f_up

    def ratio(f, Ls):
        return np.divide(f, Ls, out=np.zeros_like(f), where=Ls > 0)

    r_right, r_left = ratio(f_right, Lg[:, :-1]), ratio(f_left, Lg[:, 1:])
    r_down, r_up = ratio(f_down, Lg[:-1, :]), ratio(f_up, Lg[1:, :])
    out_ratio = ratio(outflow, Lg)               # alpha <= 0.25 이면 <= 1

    # M_new = M @ K 를 메시 구조로 직접 계산 (K는 행 확률 행렬, 비음수)
    Mg = M.reshape(-1, H, W)
    Mn = Mg * (1.0 - out_ratio)
    Mn[:, :, 1:] += Mg[:, :, :-1] * r_right
    Mn[:, :, :-1] += Mg[:, :, 1:] * r_left
    Mn[:, 1:, :] += Mg[:, :-1, :] * r_down
    Mn[:, :-1, :] += Mg[:, 1:, :] * r_up
    # 부동소수 오차로 생기는 아주 작은 음수 제거 (이론상 K >= 0 이므로 M_new >= 0)
    np.maximum(Mn, 0.0, out=Mn)

    outflow = outflow.ravel()
    return Mn.reshape(M.shape), {"outflow": outflow, "volume": float(outflow.sum())}


def diffuse(w: np.ndarray, M: np.ndarray, mesh: Mesh2D, alpha: float, iters: int):
    """확산을 iters 회 반복. (M_new, info) 반환.

    info:
        volume_per_iter   : (iters,) iteration별 총 이동량
        max_outflow_per_iter : (iters,) iteration별 PE 최대 송신량
        volume            : 총 이동량 = 이동량 x hop 합 (각 iteration의 이동은 1 hop)
    """
    vols, maxouts = [], []
    for _ in range(iters):
        M, info = diffusion_step(w, M, mesh, alpha)
        vols.append(info["volume"])
        maxouts.append(float(info["outflow"].max()) if info["outflow"].size else 0.0)
    return M, {
        "volume_per_iter": np.asarray(vols),
        "max_outflow_per_iter": np.asarray(maxouts),
        "volume": float(np.sum(vols)),
    }
