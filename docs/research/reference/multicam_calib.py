"""
Multi-camera extrinsic calibration from synchronized ChArUco observations.
Pipeline: per-view solvePnP -> pairwise robust relative poses -> max spanning tree from ref cam
          -> global bundle adjustment (scipy least_squares, sparse Jacobian, Huber) -> Z-up world from floor board.
Conventions: T_a_b = 4x4 transform taking points in frame b to frame a:  X_a = R X_b + t.
             Camera extrinsic (OpenCV): X_cam = R_c X_ref + t_c  (i.e. T_cam_ref).
"""
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
from scipy.spatial.transform import Rotation as Rot

# ---------- small SE(3) helpers ----------
def to_T(rvec, tvec):
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3))[0]; T[:3, 3] = np.ravel(tvec); return T
def from_T(T):
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()
def inv_T(T):
    Ti = np.eye(4); Ti[:3, :3] = T[:3, :3].T; Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]; return Ti
def rot_angle_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))

# ---------- robust averaging of a set of rigid transforms ----------
def robust_mean_T(Ts, rot_thresh_deg=2.0, trans_thresh=0.05, iters=3):
    """Ts: list of 4x4. Rotation: chordal L2 mean (scipy Rotation.mean) re-estimated on inliers;
    translation: component-wise median, then mean of inliers. Returns (T_mean, inlier_mask)."""
    Ts = np.asarray(Ts)
    R = Rot.from_matrix(Ts[:, :3, :3]); t = Ts[:, :3, 3]
    # init: geodesic-median-ish start = rotation with smallest sum of distances to the others (medoid)
    q = R.as_quat()
    d = np.arccos(np.clip(np.abs(q @ q.T), -1, 1)) * 2
    Rm = R[int(np.argmin(d.sum(1)))]; tm = np.median(t, 0)
    inl = np.ones(len(Ts), bool)
    for _ in range(iters):
        ang = np.degrees((Rm.inv() * R).magnitude())
        dt = np.linalg.norm(t - tm, axis=1)
        # adaptive thresholds: max(fixed floor, 3*1.4826*MAD)
        ra = max(rot_thresh_deg, 3 * 1.4826 * np.median(ang)); rt = max(trans_thresh, 3 * 1.4826 * np.median(dt))
        inl = (ang < ra) & (dt < rt)
        if inl.sum() < 1: inl[:] = True
        Rm = R[inl].mean(); tm = t[inl].mean(0)
    T = np.eye(4); T[:3, :3] = Rm.as_matrix(); T[:3, 3] = tm
    return T, inl

# ---------- step 1: per-view board poses ----------
def board_poses(obs, K, D, min_corners=6, max_rms=2.0):
    """obs[c][f] = (objp (N,3), imgp (N,2)) or None.  Returns pose[c][f] = 4x4 T_cam_board or None."""
    poses = []
    for c in range(len(obs)):
        pc = []
        for o in obs[c]:
            if o is None or len(o[0]) < min_corners: pc.append(None); continue
            objp, imgp = o
            ok, rv, tv = cv2.solvePnP(objp, imgp, K[c], D[c], flags=cv2.SOLVEPNP_IPPE)
            if not ok: pc.append(None); continue
            rv, tv = cv2.solvePnPRefineLM(objp, imgp, K[c], D[c], rv, tv)
            pr, _ = cv2.projectPoints(objp, rv, tv, K[c], D[c])
            rms = np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - imgp) ** 2, 1)))
            pc.append(to_T(rv, tv) if rms < max_rms else None)
        poses.append(pc)
    return poses

# ---------- step 2+3: pairwise relative poses + spanning tree ----------
def initial_extrinsics(poses, ref=0):
    C, F = len(poses), len(poses[0])
    rel, count = {}, np.zeros((C, C))
    for a in range(C):
        for b in range(a + 1, C):
            Ts = [poses[b][f] @ inv_T(poses[a][f]) for f in range(F)
                  if poses[a][f] is not None and poses[b][f] is not None]          # T_b_a per frame
            if len(Ts) >= 3:
                T_ba, inl = robust_mean_T(Ts)
                rel[(a, b)] = T_ba; rel[(b, a)] = inv_T(T_ba)
                count[a, b] = count[b, a] = inl.sum()
    # maximum spanning tree on #inlier co-observations  (MST of 1/count)
    W = np.where(count > 0, 1.0 / np.maximum(count, 1e-9), 0)
    mst = minimum_spanning_tree(csr_matrix(W)); mst = mst + mst.T
    order, pred = breadth_first_order(mst, ref, directed=False, return_predecessors=True)
    if len(order) < C:
        raise RuntimeError(f"camera graph not connected; reachable from ref: {sorted(order)}")
    T_c_ref = [None] * C; T_c_ref[ref] = np.eye(4)
    for c in order[1:]:
        p = pred[c]
        T_c_ref[c] = rel[(p, c)] @ T_c_ref[p]           # T_c_p * T_p_ref
    return T_c_ref, count

def initial_board_poses(poses, T_c_ref):
    """T_ref_board per frame = robust mean over cameras of inv(T_c_ref) T_c_board."""
    C, F = len(poses), len(poses[0]); out = []
    for f in range(F):
        cand = [inv_T(T_c_ref[c]) @ poses[c][f] for c in range(C) if poses[c][f] is not None]
        out.append(None if not cand else (cand[0] if len(cand) == 1 else robust_mean_T(cand)[0]))
    return out

# ---------- step 4: bundle adjustment ----------
def rotate(points, rvecs):
    """Rodrigues-rotate points (N,3) by per-row rotation vectors (N,3) (vectorised)."""
    theta = np.linalg.norm(rvecs, axis=1)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        k = np.where(theta > 1e-12, rvecs / theta, 0.0)
    cos, sin = np.cos(theta), np.sin(theta)
    dot = np.sum(points * k, axis=1)[:, None]
    return cos * points + sin * np.cross(k, points) + dot * (1 - cos) * k

def project(Xc, K, D):
    """OpenCV pinhole + (k1,k2,p1,p2,k3) distortion; Xc (N,3) camera coords; K (N,3,3) or (3,3); D (N,5)."""
    x = Xc[:, 0] / Xc[:, 2]; y = Xc[:, 1] / Xc[:, 2]
    k1, k2, p1, p2, k3 = D.T
    r2 = x * x + y * y
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([K[:, 0, 0] * xd + K[:, 0, 1] * yd + K[:, 0, 2], K[:, 1, 1] * yd + K[:, 1, 2]], 1)

def bundle_adjust(obs, K, D, T_c_ref, T_ref_b, ref=0, loss='huber', f_scale=1.0,
                  refine_intrinsics=False, max_nfev=200, verbose=0):
    """Optimise extrinsics of all cameras except `ref` (gauge fix) + 6-DoF pose of every used board frame
    (+ optionally per-camera fx, fy, cx, cy, k1, k2).
    Residual per observed corner (pixels):  project_c( R_c (R_f P_j + t_f) + t_c ) - u_obs.
    Unknown vector x = [cam blocks (6 each, cams != ref)] + [intrinsic blocks (6 each, all cams, optional)] + [board blocks (6 each)].
    """
    C = len(obs); F = len(obs[0])
    frames = [f for f in range(F) if T_ref_b[f] is not None]
    fidx = {f: i for i, f in enumerate(frames)}
    cams = [c for c in range(C) if c != ref]
    cam_i, frm_i, P, U = [], [], [], []
    for c in range(C):
        for f in frames:
            o = obs[c][f]
            if o is None: continue
            n = len(o[0]); cam_i += [c] * n; frm_i += [fidx[f]] * n; P.append(o[0]); U.append(o[1])
    cam_i = np.array(cam_i); frm_i = np.array(frm_i); P = np.vstack(P).astype(float); U = np.vstack(U).astype(float)
    K0 = np.asarray(K, float); D0 = np.asarray([np.ravel(d)[:5] for d in D], float)
    nc, nf, nobs = len(cams), len(frames), len(cam_i)
    ni = C if refine_intrinsics else 0
    intr0 = np.column_stack([K0[:, 0, 0], K0[:, 1, 1], K0[:, 0, 2], K0[:, 1, 2], D0[:, 0], D0[:, 1]])
    x0 = np.hstack([np.hstack(from_T(T_c_ref[c])) for c in cams] + ([intr0.ravel()] if ni else [])
                   + [np.hstack(from_T(T_ref_b[f])) for f in frames])
    o_int, o_brd = 6 * nc, 6 * nc + 6 * ni

    def unpack(x):
        cp = np.zeros((C, 6)); cp[cams] = x[:o_int].reshape(nc, 6)          # ref cam stays identity
        Kc, Dc = K0.copy(), D0.copy()
        if ni:
            it = x[o_int:o_brd].reshape(C, 6)
            Kc[:, 0, 0], Kc[:, 1, 1], Kc[:, 0, 2], Kc[:, 1, 2] = it[:, 0], it[:, 1], it[:, 2], it[:, 3]
            Dc[:, 0], Dc[:, 1] = it[:, 4], it[:, 5]
        return cp, Kc, Dc, x[o_brd:].reshape(nf, 6)

    def fun(x):
        cp, Kc, Dc, bp = unpack(x)
        Xr = rotate(P, bp[frm_i, :3]) + bp[frm_i, 3:]          # board -> ref
        Xc = rotate(Xr, cp[cam_i, :3]) + cp[cam_i, 3:]         # ref -> cam
        return (project(Xc, Kc[cam_i], Dc[cam_i]) - U).ravel()

    # Jacobian sparsity: residual rows (2 per obs) x parameter columns
    A = lil_matrix((2 * nobs, len(x0)), dtype=np.int8)
    ci = np.array([cams.index(c) if c != ref else -1 for c in range(C)])[cam_i]
    has = ci >= 0
    for r in (2 * np.arange(nobs), 2 * np.arange(nobs) + 1):
        for k in range(6):
            A[r[has], 6 * ci[has] + k] = 1
            if ni: A[r, o_int + 6 * cam_i + k] = 1
            A[r, o_brd + 6 * frm_i + k] = 1
    r0 = fun(x0)
    # NOTE: tight lsmr tolerances matter a lot: with the defaults (atol=btol=1e-6) a Huber BA crawled to max_nfev
    res = least_squares(fun, x0, jac_sparsity=A, x_scale='jac', loss=loss, f_scale=f_scale, method='trf',
                        tr_solver='lsmr', tr_options={'atol': 1e-12, 'btol': 1e-12},
                        ftol=1e-8, xtol=1e-8, max_nfev=max_nfev, verbose=verbose)
    cp, Kc, Dc, bp = unpack(res.x)
    T_c_ref_new = [to_T(cp[c, :3], cp[c, 3:]) for c in range(C)]
    T_ref_b_new = [None] * F
    for f in frames: T_ref_b_new[f] = to_T(bp[fidx[f], :3], bp[fidx[f], 3:])
    rms = lambda r: np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2)
    return T_c_ref_new, T_ref_b_new, dict(rms_before=rms(r0), rms_after=rms(res.fun), nfev=res.nfev, nobs=nobs,
                                          nparams=len(x0), status=res.status, residuals=res.fun.reshape(-1, 2),
                                          K=Kc, D=Dc, frames=frames)

def reject_outliers(obs, residuals, frames, k_sigma=3.0, floor_px=2.0, min_corners=4):
    """Drop corners whose BA residual norm > max(floor_px, k_sigma*1.4826*median). Order matches bundle_adjust."""
    r = np.linalg.norm(residuals, axis=1); thr = max(floor_px, k_sigma * 1.4826 * np.median(r))
    k = 0; out = [[None] * len(obs[0]) for _ in obs]
    for c in range(len(obs)):
        for f in frames:
            o = obs[c][f]
            if o is None: continue
            n = len(o[0]); good = r[k:k + n] < thr; k += n
            if good.sum() >= min_corners: out[c][f] = (o[0][good], o[1][good])
    return out, thr, int((r >= thr).sum())

# ---------- step 5: world frame from a board lying on the floor ----------
R_ZUP_FROM_BOARD = np.diag([1.0, -1.0, -1.0])   # board frame: X right, Y down the rows, Z into the board/floor.
def world_from_floor_board(T_ref_floorboard, origin_offset_board=(0, 0, 0)):
    """Returns T_world_ref with world: origin at board point `origin_offset_board` (board coords, metres),
    X = board +X (along squaresX/columns), Y = board -Y, Z = up (out of the printed face)."""
    T_w_b = np.eye(4); T_w_b[:3, :3] = R_ZUP_FROM_BOARD
    T_w_b[:3, 3] = -R_ZUP_FROM_BOARD @ np.asarray(origin_offset_board, float)
    return T_w_b @ inv_T(T_ref_floorboard)
