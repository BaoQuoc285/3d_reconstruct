"""B3-B4. Factor graph: một bộ biến (camera, trục, trạng thái, nhãn) giải thích cùng lúc flow, depth, track.

X' = C_t' A_i(q_t') A_i(q_t)^-1 C_t^-1 X
e_flow  = x + f_obs - pi(K X')            (chia sigma_f, px)
e_depth = n^T (X' - Y_t')                  (chia sigma_d, m; Y, n lấy tại x + f_obs ở frame t')
e_track = X'_k - X^_k                      (chia sigma_k, m; hệ camera)
min sum rho(.) + lambda sum |D2 q_t|^2     (rho = Huber trên residual đã chia sigma)
Xen kẽ: gán lại nhãn pixel theo residual flow nhỏ nhất, rồi tối ưu biến liên tục.
Chọn loại khớp: BIC = sum r^2/sigma^2 + k ln N, k: static 0, revolute 4+T, prismatic 2+T.
Covariance (u, p) ~ (J^T J)^-1.

Tham số hóa: C_t = exp(xi_t) C_t^init (t >= 1, C_0 cố định); trục u = normalize(u0 + a1 e1 + a2 e2);
pivot p = p0 + b1 e1 + b2 e2 (e1, e2 vuông góc u0); q_t tự do với t != t_fix (q_{t_fix} cố định).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from ..geometry.joints import Joint, REVOLUTE, PRISMATIC, STATIC, joint_transform
from ..geometry.se3 import (rotvec_to_R, inv_T, backproject_pixels, project, sample_bilinear, sample_nearest, apply_T)
from ..scene import BG, BASE, IGNORE


def _basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def _exp_se3(xi: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rotvec_to_R(xi[:3])
    T[:3, 3] = xi[3:]
    return T


@dataclass
class FGConfig:
    """Mọi trường lấy từ configs/default.yaml (motion.factor_graph); thiếu key thì lỗi, không có giá trị mặc định."""
    sigma_flow_px: float
    sigma_depth_m: float
    sigma_track_m: float
    smooth_lambda: float
    huber: float
    use_flow: bool
    use_depth: bool
    use_track: bool
    use_smooth: bool
    optimize_cameras: bool
    n_flow_per_pair_label: int
    max_nfev: int
    relabel_px: float
    relabel_margin_px: float   # chỉ đổi nhãn khi giả thuyết tốt nhất hơn giả thuyết thứ hai ít nhất ngần này
    t_fix: int                 # frame có q cố định
    low_obs_axis_rad: float
    low_obs_pivot_m: float
    bic_cost: str              # "sq": sum r^2 (DESIGN B4) | "robust": sum Huber(r)
    seed: int


@dataclass
class Observations:
    K: np.ndarray
    depths: np.ndarray                     # (T,H,W)
    normals: np.ndarray                    # (T,H,W,3) hệ camera
    flows: list                            # T-1 phần tử (fw (H,W,2), valid (H,W)): t -> t+1
    flows_bw: list                         # T-1 phần tử (bw (H,W,2), valid (H,W)): t+1 -> t (gán nhãn frame cuối)
    tracks_cam: np.ndarray | None = None   # (T,N,3) hệ camera
    tracks_vis: np.ndarray | None = None   # (T,N)
    tracks_label: np.ndarray | None = None # (N,)


@dataclass
class Layout:
    T: int
    joint_ids: list
    types: dict
    cam_off: int = 0
    jp_off: dict = field(default_factory=dict)   # nhãn -> offset tham số khớp
    q_off: dict = field(default_factory=dict)    # nhãn -> offset q (T-1 giá trị, bỏ t_fix)
    n: int = 0


def make_layout(T: int, joints: dict[int, Joint], optimize_cameras: bool) -> Layout:
    L = Layout(T=T, joint_ids=sorted(joints), types={k: j.type for k, j in joints.items()})
    n = 6 * (T - 1) if optimize_cameras else 0
    for k in L.joint_ids:
        jt = L.types[k]
        if jt == STATIC:
            continue
        L.jp_off[k] = n
        n += 4 if jt == REVOLUTE else 2
        L.q_off[k] = n
        n += T - 1
    L.n = n
    return L


class Problem:
    def __init__(self, obs: Observations, cams0: np.ndarray, joints0: dict[int, Joint], labels: np.ndarray, cfg: FGConfig):
        self.obs, self.cfg = obs, cfg
        self.cams0 = cams0
        self.joints0 = joints0
        self.T = len(cams0)
        self.L = make_layout(self.T, joints0, cfg.optimize_cameras)
        self.basis = {k: _basis(j.axis) for k, j in joints0.items()}
        self._build_samples(labels)
        self._build_sparsity()

    # ---------- giải mã tham số ----------
    def cameras(self, x):
        C = self.cams0.copy()
        if self.cfg.optimize_cameras:
            for t in range(1, self.T):
                C[t] = _exp_se3(x[6 * (t - 1): 6 * t]) @ self.cams0[t]
        return C

    def joint(self, x, k) -> Joint:
        j0 = self.joints0[k]
        jt = self.L.types[k]
        if jt == STATIC:
            return Joint(STATIC, j0.axis, j0.pivot, np.zeros(self.T), child=k)
        o = self.L.jp_off[k]
        e1, e2 = self.basis[k]
        u = j0.axis + x[o] * e1 + x[o + 1] * e2
        u = u / np.linalg.norm(u)
        p = j0.pivot + (x[o + 2] * e1 + x[o + 3] * e2 if jt == REVOLUTE else 0)
        q = np.empty(self.T)
        qo = self.L.q_off[k]
        free = [t for t in range(self.T) if t != self.cfg.t_fix]
        q[free] = x[qo: qo + self.T - 1]
        q[self.cfg.t_fix] = j0.q[self.cfg.t_fix]
        return Joint(jt, u, p, q, child=k, name=j0.name)

    def x0(self):
        x = np.zeros(self.L.n)
        free = [t for t in range(self.T) if t != self.cfg.t_fix]
        for k in self.L.q_off:
            x[self.L.q_off[k]: self.L.q_off[k] + self.T - 1] = self.joints0[k].q[free]
        return x

    def q_index(self, k, t):
        if k not in self.L.q_off or t == self.cfg.t_fix:
            return None
        return self.L.q_off[k] + (t if t < self.cfg.t_fix else t - 1)

    # ---------- mẫu quan sát ----------
    def _build_samples(self, labels):
        rng = np.random.default_rng(self.cfg.seed)
        K = self.obs.K
        self.fs = []   # (t, k, X0 (n,3) cam t, target uv (n,2), Y (n,3) cam t+1, nrm (n,3))
        for t in range(self.T - 1):
            fw, valid = self.obs.flows[t]
            D0, D1 = self.obs.depths[t], self.obs.depths[t + 1]
            for k in [BG, BASE] + self.L.joint_ids:   # nền (BG) đứng yên: ràng buộc chính cho camera
                v, u = np.nonzero((labels[t] == k) & valid & (D0 > 0))
                if len(u) == 0:
                    continue
                if len(u) > self.cfg.n_flow_per_pair_label:
                    s = rng.choice(len(u), self.cfg.n_flow_per_pair_label, replace=False)
                    u, v = u[s], v[s]
                uv = np.stack([u, v], -1).astype(float)
                tgt = uv + fw[v, u]
                d1, ins = sample_nearest(D1, tgt)
                nr, _ = sample_nearest(self.obs.normals[t + 1].reshape(D1.shape + (3,)), tgt)
                ok = ins & (d1 > 0)
                X0 = backproject_pixels(uv[ok], D0[v[ok], u[ok]], K)
                Y = backproject_pixels(tgt[ok], d1[ok], K)
                self.fs.append((t, k, X0, tgt[ok], Y, nr[ok]))
        self.ts = []   # (k, t0, t1, idx track, X t0 cam, X t1 cam)
        if self.cfg.use_track and self.obs.tracks_cam is not None:
            Xc, vis, lab = self.obs.tracks_cam, self.obs.tracks_vis, self.obs.tracks_label
            for k in [BASE] + self.L.joint_ids:
                ids = np.nonzero(lab == k)[0]
                if len(ids) == 0:
                    continue
                first = np.argmax(vis[:, ids], axis=0)
                for t0 in np.unique(first):
                    sel = ids[first == t0]
                    for t1 in range(self.T):
                        if t1 == t0:
                            continue
                        m = sel[vis[t1, sel]]
                        if len(m):
                            self.ts.append((k, int(t0), t1, m, Xc[t0, m], Xc[t1, m]))

    def _part_A(self, j: Joint | None, t_from: int, t_to: int):
        if j is None or j.type == STATIC:
            return np.eye(4)
        return joint_transform(j.type, j.axis, j.pivot, j.q[t_to] - j.q[t_from])

    # ---------- residual ----------
    def residuals(self, x, split: bool = False):
        cfg, K = self.cfg, self.obs.K
        C = self.cameras(x)
        J = {k: self.joint(x, k) for k in self.L.joint_ids}
        out = {"flow": [], "depth": [], "track": [], "smooth": []}
        for (t, k, X0, tgt, Y, nr) in self.fs:
            M = C[t + 1] @ self._part_A(J.get(k), t, t + 1) @ inv_T(C[t])
            X1 = apply_T(M, X0)
            if cfg.use_flow:
                uv, _ = project(X1, K)
                out["flow"].append(((uv - tgt) / cfg.sigma_flow_px).ravel())
            if cfg.use_depth:
                out["depth"].append(np.einsum("ij,ij->i", nr, X1 - Y) / cfg.sigma_depth_m)
        for (k, t0, t1, ids, Xa, Xb) in self.ts:
            M = C[t1] @ self._part_A(J.get(k), t0, t1) @ inv_T(C[t0])
            out["track"].append(((apply_T(M, Xa) - Xb) / cfg.sigma_track_m).ravel())
        if cfg.use_smooth:
            for k, j in J.items():
                if j.type != STATIC and self.T >= 3:
                    out["smooth"].append(np.sqrt(cfg.smooth_lambda) * (j.q[2:] - 2 * j.q[1:-1] + j.q[:-2]))
        if split:
            return {key: (np.concatenate(v) if v else np.zeros(0)) for key, v in out.items()}
        return np.concatenate([np.concatenate(v) for v in out.values() if v])

    # ---------- sparsity ----------
    def _cols(self, k, ts):
        cols = []
        if self.cfg.optimize_cameras:
            for t in ts:
                if t >= 1:
                    cols += list(range(6 * (t - 1), 6 * t))
        if k in self.L.jp_off:
            o = self.L.jp_off[k]
            cols += list(range(o, o + (4 if self.L.types[k] == REVOLUTE else 2)))
            for t in ts:
                qi = self.q_index(k, t)
                if qi is not None:
                    cols.append(qi)
        return cols

    def _build_sparsity(self):
        # thứ tự hàng phải khớp residuals(): flow (mọi block), depth (mọi block), track, smooth
        rows = []
        cfg = self.cfg
        if cfg.use_flow:
            for (t, k, X0, *_ ) in self.fs:
                rows += [self._cols(k, [t, t + 1])] * (2 * len(X0))
        if cfg.use_depth:
            for (t, k, X0, *_ ) in self.fs:
                rows += [self._cols(k, [t, t + 1])] * len(X0)
        for (k, t0, t1, ids, *_ ) in self.ts:
            rows += [self._cols(k, [t0, t1])] * (3 * len(ids))
        if cfg.use_smooth:
            for k in self.L.joint_ids:
                if self.L.types[k] != STATIC and self.T >= 3:
                    for t in range(1, self.T - 1):
                        rows.append([qi for qi in (self.q_index(k, t - 1), self.q_index(k, t), self.q_index(k, t + 1)) if qi is not None])
        S = lil_matrix((len(rows), self.L.n), dtype=np.int8)
        for i, c in enumerate(rows):
            if c:
                S[i, c] = 1
        self.S = S

    def solve(self):
        x0 = self.x0()
        r0 = self.residuals(x0)
        assert len(r0) == self.S.shape[0], (len(r0), self.S.shape)
        if self.L.n == 0:
            return x0, None
        res = least_squares(self.residuals, x0, jac_sparsity=self.S, loss="huber", f_scale=self.cfg.huber,
                            method="trf", x_scale="jac", max_nfev=self.cfg.max_nfev)
        return res.x, res


def relabel(obs: Observations, cams: np.ndarray, joints: dict[int, Joint], labels: np.ndarray, thresh_px: float,
            margin_px: float) -> np.ndarray:
    """Gán lại nhãn pixel vật (1..254) theo part có residual flow nhỏ nhất.

    Frame 0..T-2 dùng flow tiến t -> t+1; frame T-1 dùng flow ngược T-1 -> T-2 (không có flow tiến).
    Pixel mà các giả thuyết không phân biệt được (chênh < margin_px) giữ nhãn cũ.
    """
    K = obs.K
    new = labels.copy()
    T = len(cams)
    hyps = [BASE] + sorted(joints)

    def assign(t_src: int, t_dst: int, flow: np.ndarray, valid: np.ndarray) -> None:
        obj = (labels[t_src] >= BASE) & (labels[t_src] < IGNORE) & valid & (obs.depths[t_src] > 0)
        v, u = np.nonzero(obj)
        if len(u) == 0:
            return
        uv = np.stack([u, v], -1).astype(float)
        X0 = backproject_pixels(uv, obs.depths[t_src][v, u], K)
        tgt = uv + flow[v, u]
        errs = []
        for k in hyps:
            j = joints.get(k)
            A = np.eye(4) if (j is None or j.type == STATIC) else joint_transform(j.type, j.axis, j.pivot, j.q[t_dst] - j.q[t_src])
            M = cams[t_dst] @ A @ inv_T(cams[t_src])
            p, _ = project(apply_T(M, X0), K)
            errs.append(np.linalg.norm(p - tgt, axis=1))
        E = np.stack(errs)
        best = np.argmin(E, 0)
        ok = E[best, np.arange(len(u))] < thresh_px
        second = np.sort(E, 0)[1] if len(hyps) > 1 else np.full(len(u), np.inf)
        ok &= second - E[best, np.arange(len(u))] > margin_px
        new[t_src][v[ok], u[ok]] = np.array(hyps)[best[ok]]

    for t in range(T - 1):
        assign(t, t + 1, *obs.flows[t])
    assign(T - 1, T - 2, *obs.flows_bw[T - 2])
    return new


def bic(res_split: dict, n_params_joint: int) -> tuple[float, int]:
    r = np.concatenate([v for v in res_split.values() if len(v)])
    N = len(r)
    return float((r ** 2).sum() + n_params_joint * np.log(max(N, 1))), N


def k_params(jtype: str, T: int) -> int:
    return {STATIC: 0, REVOLUTE: 4 + T, PRISMATIC: 2 + T}[jtype]


def joint_covariance(prob: Problem, res, k: int) -> dict:
    """(J^T J)^-1 trên block trục (+pivot). Trả độ lệch chuẩn xấp xỉ (rad, m)."""
    if res is None or k not in prob.L.jp_off:
        return {}
    Jm = res.jac.toarray() if hasattr(res.jac, "toarray") else res.jac
    H = Jm.T @ Jm
    try:
        cov = np.linalg.inv(H + 1e-12 * np.eye(len(H)))
    except np.linalg.LinAlgError:
        return {"singular": True}
    o = prob.L.jp_off[k]
    out = {"axis_std_rad": float(np.sqrt(max(np.linalg.eigvalsh(cov[o:o + 2, o:o + 2]).max(), 0)))}
    if prob.L.types[k] == REVOLUTE:
        out["pivot_std_m"] = float(np.sqrt(max(np.linalg.eigvalsh(cov[o + 2:o + 4, o + 2:o + 4]).max(), 0)))
    return out


def optimize(obs: Observations, cams0: np.ndarray, joints0: dict[int, Joint], labels0: np.ndarray, cfg: FGConfig,
             n_outer: int = 3) -> tuple[np.ndarray, dict[int, Joint], np.ndarray, dict]:
    """Xen kẽ tối ưu liên tục và gán lại nhãn. Trả (cams, joints, labels, info)."""
    cams, joints, labels = cams0, dict(joints0), labels0
    info = {"outer": []}
    prob, res = None, None
    for it in range(n_outer):
        prob = Problem(obs, cams, joints, labels, cfg)
        x, res = prob.solve()
        cams = prob.cameras(x)
        joints = {k: prob.joint(x, k) for k in prob.L.joint_ids}
        rs = prob.residuals(x, split=True)
        info["outer"].append({k: float(np.sqrt(np.mean(v ** 2))) if len(v) else None for k, v in rs.items()})
        if it < n_outer - 1:
            labels = relabel(obs, cams, joints, labels, cfg.relabel_px, cfg.relabel_margin_px)
    # nhãn trả về phải ứng với tham số cuối (vòng cuối của vòng lặp dùng nhãn tính từ tham số vòng trước)
    labels = relabel(obs, cams, joints, labels, cfg.relabel_px, cfg.relabel_margin_px)
    info["covariance"] = {k: joint_covariance(prob, res, k) for k in joints}
    for k, c in info["covariance"].items():
        joints[k].extra["covariance"] = c
        joints[k].extra["low_observability"] = bool(c.get("axis_std_rad", 0) > cfg.low_obs_axis_rad
                                                    or c.get("pivot_std_m", 0) > cfg.low_obs_pivot_m)
    return cams, joints, labels, info


def select_joint_types(obs: Observations, cams0: np.ndarray, inits: dict[int, dict[str, Joint]], labels0: np.ndarray,
                       cfg: FGConfig, types=(STATIC, REVOLUTE, PRISMATIC)) -> tuple[dict[int, Joint], dict]:
    """Với mỗi part: tối ưu từng loại khớp (part khác giữ loại tốt nhất hiện tại), chọn BIC nhỏ nhất."""
    current = {k: v[REVOLUTE] if v["_best_init"] == REVOLUTE else v[PRISMATIC] for k, v in inits.items()}
    report = {}
    T = len(cams0)
    for k, hyps in inits.items():
        scores = {}
        for jt in types:
            j0 = hyps.get(jt) if jt != STATIC else Joint(STATIC, hyps[REVOLUTE].axis, hyps[REVOLUTE].pivot, np.zeros(T), child=k)
            trial = dict(current)
            trial[k] = j0
            prob = Problem(obs, cams0, trial, labels0, cfg)
            x, res = prob.solve()
            b, N = bic(prob.residuals(x, split=True), k_params(jt, T))
            scores[jt] = {"bic_sq": b, "N": N}
            if res is not None:
                scores[jt]["bic_robust"] = float(2 * res.cost + k_params(jt, T) * np.log(max(N, 1)))
            scores[jt]["bic"] = scores[jt]["bic_robust"] if (cfg.bic_cost == "robust" and res is not None) else b
        best = min(scores, key=lambda s: scores[s]["bic"])
        report[k] = {"scores": scores, "selected": best}
        current[k] = hyps[best] if best != STATIC else Joint(STATIC, hyps[REVOLUTE].axis, hyps[REVOLUTE].pivot, np.zeros(T), child=k)
    return current, report
