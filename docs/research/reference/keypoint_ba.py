"""Refine camera extrinsics with (noisy, confidence-weighted) 2D body keypoints. Gauge: ref camera fixed;
scale/drift: soft prior pulling extrinsics toward the board calibration (sigma_rot, sigma_t)."""
import numpy as np, cv2, time
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from multicam_calib import rotate, project, to_T, from_T, inv_T, rot_angle_deg

def triangulate_dlt(P_list, uv_norm, w):
    """P_list: C x (3x4) [R|t]; uv_norm: C x N x 2 undistorted normalised coords; w: C x N weights (0 = missing)."""
    C, N = w.shape; X = np.zeros((N, 3))
    for i in range(N):
        A = []
        for c in range(C):
            if w[c, i] <= 0: continue
            P = P_list[c]; x, y = uv_norm[c, i]
            A.append(w[c, i] * (x * P[2] - P[0])); A.append(w[c, i] * (y * P[2] - P[1]))
        if len(A) >= 4:
            X[i] = (lambda V: V[-1, :3] / V[-1, 3])(np.linalg.svd(np.array(A))[2])
        else: X[i] = np.nan
    return X

def _kp_ba(T_c_ref, K, D, uv, w, X0, ref, prior_sigma_rot_deg, prior_sigma_t, max_nfev):
    """One linear-loss BA pass. uv: C x N x 2, w: C x N weights (0 = unused), X0: N x 3 initial points."""
    C, N, _ = uv.shape
    cams = [c for c in range(C) if c != ref]; nc = len(cams)
    obs_c, obs_p = np.nonzero(w > 0)
    sw = np.sqrt(w[obs_c, obs_p])[:, None]
    Kn = np.asarray(K)[obs_c]; Dn = np.asarray([np.ravel(d)[:5] for d in D])[obs_c]
    e0 = np.hstack([np.hstack(from_T(T_c_ref[c])) for c in cams])
    prior_scale = np.tile(np.r_[[np.radians(prior_sigma_rot_deg)] * 3, [prior_sigma_t] * 3], nc)
    x0 = np.hstack([e0, X0.ravel()])
    def fun(x):
        cp = np.zeros((C, 6)); cp[cams] = x[:6 * nc].reshape(nc, 6)
        X = x[6 * nc:].reshape(N, 3)
        Xc = rotate(X[obs_p], cp[obs_c, :3]) + cp[obs_c, 3:]
        r = ((project(Xc, Kn, Dn) - uv[obs_c, obs_p]) * sw).ravel()
        return np.hstack([r, (x[:6 * nc] - e0) / prior_scale])     # prior: 1 sigma == 1 px-equivalent
    m = 2 * len(obs_c); A = lil_matrix((m + 6 * nc, len(x0)), dtype=np.int8)
    ci = np.array([cams.index(c) if c != ref else -1 for c in range(C)])[obs_c]; has = ci >= 0
    for r in (2 * np.arange(len(obs_c)), 2 * np.arange(len(obs_c)) + 1):
        for k in range(6): A[r[has], 6 * ci[has] + k] = 1
        for k in range(3): A[r, 6 * nc + 3 * obs_p + k] = 1
    for k in range(6 * nc): A[m + k, k] = 1
    # NOTE: loss='linear' on purpose. Measured on this problem: loss='huber' stopped on ftol=1e-6 with the camera
    # block unchanged, and with ftol=1e-10 crawled to max_nfev=100 still 0.29 deg off; linear + explicit rejection
    # (caller) converges in <=6 nfev per pass. Robustness comes from the rejection loop, as in aniposelib.
    res = least_squares(fun, x0, jac_sparsity=A, x_scale='jac', loss='linear', method='trf', tr_solver='lsmr',
                        tr_options={'atol': 1e-10, 'btol': 1e-10}, ftol=1e-6, max_nfev=max_nfev)
    cp = np.zeros((C, 6)); cp[cams] = res.x[:6 * nc].reshape(nc, 6)
    Ts = [to_T(cp[c, :3], cp[c, 3:]) for c in range(C)]
    X = res.x[6 * nc:].reshape(N, 3)
    # unweighted per-observation reprojection error, C x N (nan where unused)
    err = np.full((C, N), np.nan)
    Xc = rotate(X[obs_p], cp[obs_c, :3]) + cp[obs_c, 3:]
    err[obs_c, obs_p] = np.linalg.norm(project(Xc, Kn, Dn) - uv[obs_c, obs_p], axis=1)
    return Ts, X, err, res

def refine_with_keypoints(T_c_ref, K, D, uv, conf, ref=0, conf_min=0.5, prior_sigma_rot_deg=1.0, prior_sigma_t=0.05,
                          thresholds_px=(20.0, 10.0, 6.0), max_nfev=30):
    """uv: C x N x 2 pixel keypoints (frames x joints flattened), conf: C x N in [0,1] (0 = missing).
    Unknowns: 6 per non-ref camera + 3 per 3D point. Residuals: sqrt(conf)*(proj - uv) [px] + soft prior
    tying extrinsics to the board calibration (also fixes the scale gauge). Robustness: anipose-style
    iterative outlier rejection with a shrinking pixel threshold, linear loss inside each pass."""
    C, N, _ = uv.shape
    w = np.where(conf >= conf_min, conf, 0.0)
    Ts = T_c_ref
    for i in range(len(thresholds_px) + 1):
        uvn = np.stack([cv2.undistortPoints(uv[c].reshape(-1, 1, 2).astype(np.float64), K[c], D[c]).reshape(-1, 2) for c in range(C)])
        X0 = triangulate_dlt([T[:3] for T in Ts], uvn, w)          # re-triangulate with current extrinsics
        good = np.isfinite(X0).all(1) & ((w > 0).sum(0) >= 2)
        Ts, X, err, res = _kp_ba(Ts, K, D, uv[:, good], w[:, good], X0[good], ref, prior_sigma_rot_deg, prior_sigma_t, max_nfev)
        if i < len(thresholds_px):                                   # drop outliers for the next pass
            e = np.full((C, N), np.inf); e[:, good] = np.nan_to_num(err, nan=np.inf)
            w = np.where(e < thresholds_px[i], w, 0.0)
    return Ts, res

if __name__ == "__main__":
    rng = np.random.default_rng(5)
    W, H = 1280, 720; C = 3
    def look_at(Cw, tgt, up=np.array([0, 0, 1.0])):
        z = tgt - Cw; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
        T = np.eye(4); T[:3, :3] = np.stack([x, y, z]); T[:3, 3] = -T[:3, :3] @ Cw; return T
    T_gt = [look_at(np.array([3 * np.cos(a), 3 * np.sin(a), 2.0]), np.array([0, 0, 1.0])) for a in 2 * np.pi * np.arange(C) / C]
    K = [np.array([[1000., 0, 640], [0, 1000., 360], [0, 0, 1]]) for _ in range(C)]
    D = [np.array([0.1, -0.2, 0, 0, 0.05]) for _ in range(C)]
    # "body": 600 frames x 26 joints, person wandering in a 2x2 m area, joints spread 0..1.8 m high
    F, J = 600, 26
    root = np.cumsum(rng.normal(0, 0.02, (F, 3)), 0) * [1, 1, 0]; root = np.clip(root, -1, 1)
    offs = rng.uniform([-0.3, -0.3, 0.0], [0.3, 0.3, 1.8], (J, 3))
    Xw = (root[:, None, :] + offs[None] + rng.normal(0, 0.05, (F, J, 3))).reshape(-1, 3)
    N = len(Xw); uv = np.zeros((C, N, 2)); conf = np.zeros((C, N))
    for c in range(C):
        p, _ = cv2.projectPoints(Xw, cv2.Rodrigues(T_gt[c][:3, :3])[0], T_gt[c][:3, 3], K[c], D[c]); p = p.reshape(-1, 2)
        conf[c] = np.clip(rng.normal(0.85, 0.12, N), 0, 1)
        sigma = 1.0 + 4.0 * (1 - conf[c])                       # lower confidence -> noisier (px)
        uv[c] = p + rng.normal(0, 1, (N, 2)) * sigma[:, None]
        out = rng.random(N) < 0.03; uv[c, out] += rng.uniform(-60, 60, (out.sum(), 2))   # 3% gross errors (left/right swaps etc.)
        conf[c, (p[:, 0] < 0) | (p[:, 0] > W) | (p[:, 1] < 0) | (p[:, 1] > H)] = 0
    # board calibration with an error: express everything relative to camera 0 (ref)
    T_rel_gt = [T @ inv_T(T_gt[0]) for T in T_gt]
    T_init = [T_rel_gt[0]]
    for c in range(1, C):
        dR = cv2.Rodrigues(rng.normal(0, np.radians(0.4), 3))[0]; T = T_rel_gt[c].copy()
        T[:3, :3] = dR @ T[:3, :3]; T[:3, 3] += rng.normal(0, 0.015, 3); T_init.append(T)
    def err(Ts):
        return [(round(rot_angle_deg(Ts[c][:3, :3], T_rel_gt[c][:3, :3]), 3), round(1000 * np.linalg.norm(inv_T(Ts[c])[:3, 3] - inv_T(T_rel_gt[c])[:3, 3]), 1)) for c in range(1, C)]
    print("before: (rot deg, centre mm) per cam:", err(T_init))
    t0 = time.time(); T_ref, res = refine_with_keypoints(T_init, K, D, uv, conf)
    print(f"after keypoint BA ({res.x.size} params, nfev {res.nfev}, {time.time()-t0:.1f}s):", err(T_ref))
