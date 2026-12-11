# kifive research: ChArUco multi-camera calibration (OpenCV/Python) and Camera2 locking for mocap

Legend: **[V]** = VERIFIED (by running code here, or by reading the primary source named next to it).
**[U]** = UNVERIFIED (from memory or inference; treat as a hint). **[D]** = derived by me from [V] statements
and checked numerically where noted.

Test environment for Part A (each API was run, not just read):
`opencv-contrib-python` 4.10.0.84, 4.11.0.86, 4.12.0.88, 4.13.0.92, 4.14.0.94, 5.1.0.95 (5.1.0.95 is the
newest on PyPI as of 2026-12-11), numpy 2.2/2.5, scipy 1.18.1, Python 3.13.
Part B sources: AOSP `frameworks/base` main (CameraCharacteristics.java, CaptureRequest.java, CaptureResult.java,
CameraMetadata.java, OutputConfiguration.java, StreamConfigurationMap.java, CameraDevice.java, Image.java,
ImageReader.java, ImageFormat.java), `system/media/camera/docs/metadata_definitions.xml`,
`frameworks/av/.../device3/DistortionMapper.cpp`, CTS CameraITS utilities, and the SDK
`platform-37.2_r02/data/api-versions.xml` (API levels). These javadocs are the same text as developer.android.com.
docs.opencv.org was not reachable from this sandbox (DNS blocked), so OpenCV facts come from running the wheels,
their docstrings and `.pyi` stubs, and the OpenCV `5.x` headers/apps on raw.githubusercontent.com.

---------------------------------------------------------------------------------------------------------------

## 0. Most important findings

1. **Some OpenCV versions put ChArUco corners in the wrong place by +0.5 px in x and y**: 4.10, 4.11, 4.12 and 4.13
   [V, measured: corner minus ground truth = (+0.5004, +0.5004) px on a flat generated board]. **4.14.0 and 5.x are
   correct** (offset 7e-5 px). The fix is opencv/opencv PR #28380, "Fix ~0.5px systematic offset in
   CharucoDetector subpixel refinement", closed 2026-01-28 [V, title from the GitHub search API]. **Pin
   `opencv-contrib-python>=4.14`**, or subtract 0.5 from `charucoCorners` on older versions. If you calibrate
   intrinsics with the biased detector, the principal point mostly absorbs the offset, but mixing biased corners
   with intrinsics from somewhere else (for example Camera2) gives a constant 0.5 px error.
2. **OpenCV 5.x changes some APIs** [V]:
   - `detectBoard` returns `(N,2)` / `(N,)` arrays instead of `(N,1,2)` / `(N,1)`. With no markers found it returns
     `markerIds == []` instead of `None`.
   - `cv2.undistortPointsIter` is gone. Use `cv2.undistortPoints(..., criteria=...)`.
   - The legacy contrib functions `aruco.interpolateCornersCharuco`, `aruco.estimatePoseCharucoBoard` and
     `aruco.calibrateCameraCharuco` are gone. They still exist in 4.x contrib, but don't use them.
   - **The integer values of `SOLVEPNP_*` changed**: `SOLVEPNP_IPPE` is 6 in 4.x and 4 in 5.x. Always use the names.
   - 5.x adds `cv2.calibrateMultiview`. On our synthetic partial-view data it diverged (RMS 6.7e18), so don't rely
     on it.
   Write code that handles both: `np.asarray(x).reshape(-1,2)`, `.ravel()`, and check `is None or len()==0`.
3. **Legacy-pattern mismatch fails silently** [V]: on a board with an even number of rows, the wrong
   `setLegacyPattern` value still detects all 15 markers but returns 0 ChArUco corners. **Use an odd row count
   (5x7) and the problem cannot happen.** The calib.io boards use the legacy layout [V, OpenCV 5.1 docstring].
4. **With scipy's sparse (`lsmr`) solver the Huber bundle adjustment crawls unless you tighten the lsmr tolerances**
   [V]. With default `tr_options` it hit `max_nfev=200` without converging (relative error 0.17 deg / 9 mm). With
   `tr_options={'atol':1e-12,'btol':1e-12}` it converged in 46 nfev, ~1 s, to 0.04 deg / 1.9 mm.
   For **keypoint** BA (tens of thousands of 3D-point unknowns), Huber with `x_scale='jac'` did not move the cameras
   at all. Linear loss plus explicit iterative outlier rejection works, which is also what aniposelib does.
5. **Accurate intrinsics matter far more than the extrinsic solver** [V, synthetic]:
   - Errors of 2 % in f, 6 px in cx and 0.03 in k1 gave 66-72 mm camera-position errors and 23 mm triangulation
     error.
   - With exact intrinsics: camera positions within 0.5-3 mm and 0.01-0.06 deg, triangulation error ~2 mm.
6. **Camera2 distortion is stored in a different order from OpenCV** [V, CTS ITS + AOSP DistortionMapper].
   `LENS_DISTORTION` is `[k1,k2,k3,p1,p2]`, OpenCV wants `[k1,k2,p1,p2,k3]` = `[d0,d1,d3,d4,d2]`.
   `LENS_INTRINSIC_CALIBRATION` is in **pre-correction active-array pixels, with the pixel centre at +0.5**. OpenCV
   puts the pixel centre at 0, so subtract 0.5 after scaling (section B6, numerically checked).
7. **Camera2 has no 60 fps "high speed" path for YUV ImageReaders** [V]. Constrained high-speed sessions accept only
   preview or encoder surfaces. 60 fps needs a regular session, `(60,60)` in
   `CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES`, and `getOutputMinFrameDuration(YUV_420_888, size) <= 16,666,667 ns`.
8. **`Image.getTimestamp()` is the start of exposure of the first row** in the
   `SENSOR_INFO_TIMESTAMP_SOURCE` time base [V].
   - REALTIME means the same base as `SystemClock.elapsedRealtimeNanos()`.
   - This does **not** hold if the ImageReader has the `USAGE_VIDEO_ENCODE` flag: the timestamp is then MONOTONIC /
     uptime-based.
   - API 33+ `OutputConfiguration.setTimestampBase()` lets you force the base.
   - For mocap, use mid-exposure: `t = ts + exposure/2 + skew*(row/H)`.

---------------------------------------------------------------------------------------------------------------

# PART A: OpenCV ChArUco calibration (Python)

## A1. Exact API (4.10 to 5.1). Every call below was run.

### Dictionary, board, constants
```python
import cv2, numpy as np
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)        # [V] DICT_4X4_50 == 0, DICT_5X5_100 == 5, DICT_6X6_250 == 10
board = cv2.aruco.CharucoBoard((5, 7), 0.115, 0.08625, d)            # [V] size=(squaresX=cols, squaresY=rows), metres
# full signature [V .pyi 4.10/4.12/5.1]: CharucoBoard(size, squareLength: float, markerLength: float, dictionary, ids=None)
board.setLegacyPattern(False)   # [V] default False. getLegacyPattern() -> bool
board.getChessboardSize()       # [V] (5, 7)
board.getSquareLength(), board.getMarkerLength()   # [V] float32-rounded: 0.11500000208616257 ...
board.getIds()                  # [V] marker ids 0..16 for 5x7 (floor(35/2) = 17 markers, on the white squares)
board.getObjPoints()            # [V] list of (4,3) marker corners: TL, TR, BR, BL; markers row by row, left to right
board.getRightBottomCorner()    # [V] (0.5, 0.7, 0.0) for 5x7 @ 0.1 m
board.checkCharucoCornersCollinear(ids)  # [V] True means unusable for PnP/calibration (always True for <= 2 ids)
```
**Board coordinate frame** [V, printed `getChessboardCorners()` and detected markers on `generateImage`]:
- Origin is the **outer top-left corner of the board** as drawn by `generateImage`.
- **+X runs to the right** along the columns (squaresX). **+Y runs down** along the rows (squaresY). Z = 0 on the board
  plane.
- Because the frame is right-handed, **+Z points into the board**, away from a viewer looking at the printed side.
- `getChessboardCorners()` returns `ndarray (N,3) float32`, `N = (squaresX-1)*(squaresY-1)` (5x7 gives 24). The first
  corner is `[sq, sq, 0]`. Corners are ordered row-major: **ChArUco id = row*(squaresX-1) + col**, starting at the
  top-left inner corner.
- For 5x7, the top-left square is black. Marker 0 sits in square (col 1, row 0).

### Legacy pattern (boards made before OpenCV 4.6, calib.io boards) [V]
- With an **even** row count (`size.height`), the legacy layout starts with a **white** square at top-left. The
  current layout starts with a black square. With odd rows the two layouts are identical.
- Measured on a 5x6 board: matching setting gives 15 markers and 20 corners. Wrong setting gives 15 markers and
  **0 corners**. The only trace is a `CV_LOG_DEBUG` message (OpenCV 5.1 docstring of `setLegacyPattern`).

### Printing image
```python
img = board.generateImage(outSize=(W_px, H_px), marginSize=0, borderBits=1)   # [V] -> uint8 (H_px, W_px)
# signature [V]: generateImage(outSize[, img[, marginSize[, borderBits]]]) -> img. The board is centred and keeps
# its proportions inside outSize, so set outSize = (cols*sq_px + 2*m, rows*sq_px + 2*m) for exact integer squares.
```

### Detector
```python
cp = cv2.aruco.CharucoParameters()        # [V] fields: cameraMatrix=None, distCoeffs=None, minMarkers=2,
                                          #     tryRefineMarkers=False, checkMarkers=True (checkMarkers: 4.12+; absent in 4.10/4.11)
dp = cv2.aruco.DetectorParameters()       # [V] defaults (4.12): adaptiveThreshWinSizeMin=3, Max=23, Step=10,
                                          #   adaptiveThreshConstant=7, minMarkerPerimeterRate=0.03, maxMarkerPerimeterRate=4.0,
                                          #   polygonalApproxAccuracyRate=0.03, minCornerDistanceRate=0.05, minDistanceToBorder=3,
                                          #   minMarkerDistanceRate=0.125, cornerRefinementMethod=0 (NONE), cornerRefinementWinSize=5,
                                          #   relativeCornerRefinmentWinSize=0.3, cornerRefinementMaxIterations=30,
                                          #   cornerRefinementMinAccuracy=0.1, markerBorderBits=1, perspectiveRemovePixelPerCell=4,
                                          #   perspectiveRemoveIgnoredMarginPerCell=0.13, maxErroneousBitsInBorderRate=0.35,
                                          #   minOtsuStdDev=5.0, errorCorrectionRate=0.6, detectInvertedMarker=False,
                                          #   useAruco3Detection=False. 5.1 adds validBitIdThreshold.
rp = cv2.aruco.RefineParameters()         # [V] RefineParameters(minRepDistance=10.0, errorCorrectionRate=3.0, checkAllOrders=True)
det = cv2.aruco.CharucoDetector(board, cp, dp, rp)   # [V] all three param args optional
charucoCorners, charucoIds, markerCorners, markerIds = det.detectBoard(gray)   # [V] return order
```
Return types [V]:

| | 4.10-4.14 | 5.1 |
|---|---|---|
| charucoCorners | `(N,1,2) float32` or `None` | `(N,2) float32` or `None` |
| charucoIds | `(N,1) int32` or `None` | `(N,) int32` or `None` |
| markerCorners | tuple of `(1,4,2) float32` | same |
| markerIds | `(M,1) int32` or `None` | `(M,)`, or `[]` when nothing is found |

- `detectBoard` also accepts precomputed `markerCorners`/`markerIds`.
- If `cp.cameraMatrix` and `cp.distCoeffs` are set, corner interpolation uses an approximate pose instead of a local
  homography [V docstring].
- `CORNER_REFINE_*` values [V]: NONE=0, SUBPIX=1, CONTOUR=2, APRILTAG=3. ChArUco corners are always refined with
  cornerSubPix internally. The marker refinement setting did not change ChArUco corner accuracy in our tests.

**Minimum size in the image** [V, `minsize2.py`: 5x7 board, blur sigma 0.8, noise sigma 4, average of 6 trials; numbers are corners found out of 24]:

| params | 16 px/sq, 0 deg | 20 px, 0 deg | 25 px, 0 deg | 25 px, 45 deg | 30 px, 45 deg | 30 px, 60 deg | 40 px, 60 deg |
|---|---|---|---|---|---|---|---|
| 5.1 defaults | 13 | 15 | 17 | 8 | 22 | 1 | 24 |
| 5.1 tuned* | 20 | 23 | 24 | 24 | 24 | 7 | 24 |
| 4.12 defaults | 23 | 20 | 20 | 18 | 24 | 8 | 24 |
| 4.12 tuned* | 23 | 23 | 24 | 24 | 24 | 12 | 24 |

\*tuned: `dp.adaptiveThreshWinSizeMin=3; dp.adaptiveThreshWinSizeMax=53; dp.adaptiveThreshWinSizeStep=4;
dp.perspectiveRemovePixelPerCell=8; dp.perspectiveRemoveIgnoredMarginPerCell=0.2; cp.tryRefineMarkers=True`.

Rule of thumb: **at least 30 px per square along the foreshortened direction at the farthest working distance**, so
`square_m >= 30 * Z / f_px`. Use the tuned parameters. The 5.1 defaults detect less than 4.12 on tiny or blurry
boards.

### Matching points, calibration and pose
```python
objp, imgp = board.matchImagePoints(charucoCorners, charucoIds)   # [V] -> (N,1,3) f32, (N,1,2) f32 (5.1: (N,3), (N,2))
rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_list, img_list, (W, H), None, None, flags=0)   # [V] works with either shape
rms, K, dist, rvecs, tvecs, stdInt, stdExt, perView = cv2.calibrateCameraExtended(obj_list, img_list, (W, H), None, None)  # [V]
ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=cv2.SOLVEPNP_IPPE)      # [V] planar targets, >= 4 points
rvec, tvec = cv2.solvePnPRefineLM(objp, imgp, K, dist, rvec, tvec)              # [V]
n, rvecs, tvecs, errs = cv2.solvePnPGeneric(objp, imgp, K, dist, flags=cv2.SOLVEPNP_IPPE)  # [V] both IPPE solutions + reproj errors
```
Constants [V]:
- `CALIB_USE_INTRINSIC_GUESS=1`, `CALIB_FIX_ASPECT_RATIO=2`, `CALIB_FIX_PRINCIPAL_POINT=4`,
  `CALIB_ZERO_TANGENT_DIST=8`, `CALIB_FIX_K3=128`, `CALIB_RATIONAL_MODEL=16384` (same in 4.x and 5.x).
- `SOLVEPNP_*` differ between versions. 4.12: ITERATIVE 0, EPNP 1, P3P 2, DLS 3, UPNP 4, AP3P 5, IPPE 6, IPPE_SQUARE 7,
  SQPNP 8. 5.1: ITERATIVE 0, EPNP 1, P3P 2, AP3P 3, IPPE 4, IPPE_SQUARE 5, SQPNP 6.

**Synthetic verification** (`synth_detect.py`). Board 5x7, sq 0.10 m, DICT_4X4_50. Rendered by exact ray casting
through K = [1000, 1000, 645, 355] with distortion [0.12, -0.25, 0.0008, -0.0005, 0.10] at 1280x720, board at
0.8-1.6 m, tilt up to about 40 deg, Gaussian blur 1.2 px, noise 3 levels. 40 views, 22 corners per view on
average. All views detected [V]:

| | 4.10 / 4.12 | 5.1 |
|---|---|---|
| mean corner error vs ground truth | 0.694 px (the +0.5 px bias) | **0.068 px** |
| calibrateCamera default (5 coeffs) | rms 0.104; fx 999.3, cx 645.1, cy 355.3; dist [0.1201 -0.2504 0.0008 -0.0006 0.1000] | rms 0.094; fx 999.4, cx 644.8, cy 354.9; dist [0.1207 -0.2546 0.0008 -0.0005 0.1096] |
| CALIB_FIX_K3 | same rms; k1, k2 biased (0.1165, -0.2138) because the true k3 is not 0 | same pattern |
| CALIB_RATIONAL_MODEL | same rms, **meaningless coefficients** (k3 about 80, k6 about 78): overparameterised | same |
| solvePnP IPPE + RefineLM | rot error mean 0.033 deg (max 0.12), translation 0.83 mm | 0.028 deg, 0.62 mm |

Recommendations for phone main cameras:
- Use the default 5-coefficient model when the views cover the image corners. Otherwise use `CALIB_FIX_K3`.
- Avoid `CALIB_RATIONAL_MODEL` unless you have many well-spread views and a wide lens.
- Reject views where `checkCharucoCornersCollinear` is True or the corner count is below 6.
- 20-40 views is enough [V for the synthetic case].

Robust per-frame helper (works on 4.x and 5.x):
```python
def detect_charuco(det, board, gray, min_corners=6):
    cc, ci, mc, mi = det.detectBoard(gray)
    if ci is None or len(ci) < min_corners:
        return None
    cc = np.asarray(cc, np.float32).reshape(-1, 2); ci = np.asarray(ci, np.int32).ravel()
    if cv2.__version__ < "4.14":            # +0.5 px bias of 4.10-4.13 (PR #28380). Compare versions properly in real code.
        cc = cc - 0.5
    if board.checkCharucoCornersCollinear(ci):
        return None
    objp, imgp = board.matchImagePoints(cc, ci)
    return ci, objp.reshape(-1, 3), imgp.reshape(-1, 2)
```

## A2. Multi-camera extrinsics pipeline (verified on synthetic data)

### Formulation [D, implemented and run]
- Notation: `T_a_b` is a 4x4 transform taking points from frame b to frame a: `X_a = R X_b + t`. A camera extrinsic is
  OpenCV's `T_cam_ref` (`X_cam = R_c X_ref + t_c`). Board pose in camera c at frame f, from solvePnP:
  `T_c_bf = [R(rvec)|tvec]`.
- **Step 1, per-view poses**: solvePnP with IPPE, then RefineLM. Keep a view if it has 6 or more corners and RMS
  below 2 px.
- **Step 2, pairwise relative poses**: for each frame f seen by cameras a and b, compute
  `T_b_a^(f) = T_b_bf * inv(T_a_bf)`.
  - Robust mean of each pair: start from the rotation medoid and the component-wise median translation.
  - Mark inliers with `angle < max(2 deg, 3*1.4826*MAD)` and `|dt| < max(5 cm, 3*1.4826*MAD)`.
  - Recompute with `scipy.spatial.transform.Rotation.mean()` (chordal L2 mean) and the mean translation of the
    inliers. Iterate 3 times.
- **Step 3, spanning tree**: edge weight is the number of inlier co-observations. Build the **maximum spanning tree**
  with `minimum_spanning_tree(1/count)`, then BFS from the reference camera (`breadth_first_order`, which returns
  predecessors). Compose `T_c_ref = T_c_p * T_p_ref`. This is the same idea as aniposelib
  (`get_calibration_graph`: greedy max-count tree; `find_calibration_pairs`: DFS from cam 0; `get_transform`:
  cluster then mean) [V, read aniposelib-0.8.0 `utils.py`].
- **Step 4, board-pose initialisation**: `T_ref_bf` is the robust mean over cameras of `inv(T_c_ref) * T_c_bf`.
- **Step 5, bundle adjustment** with `scipy.optimize.least_squares`:
  - Unknowns: x = [6 per camera except ref (rvec, t)] + [6 per board frame] (+ optionally 6 intrinsics per camera:
    fx, fy, cx, cy, k1, k2).
  - Gauge: the ref camera is fixed at identity. Metric scale comes from the board geometry.
  - Residual per observed corner j (pixels): `r = project_c( R_c (R_f P_j + t_f) + t_c ) - u_obs`.
  - Jacobian sparsity: each of the 2 rows per observation is non-zero in the 6 columns of camera c (if c is not ref),
    the 6 columns of frame f, and the 6 intrinsics columns of camera c if enabled.
  - Solver call: `least_squares(fun, x0, jac_sparsity=A, x_scale='jac', loss='huber', f_scale=1.0 (px), method='trf',
    tr_solver='lsmr', tr_options={'atol':1e-12,'btol':1e-12}, ftol=1e-8, xtol=1e-8)`.
  - **The tight lsmr tolerances are essential** [V]. Equivalent alternative [V]: two passes with `loss='linear'`, and
    between them reject corners with residual above `max(2 px, 3*1.4826*median)`. That took 0.4-1 s and gave the
    same accuracy.
- **Step 6, world frame** (A3): from a board lying on the floor.

### Code (complete; run as `mc/multicam_calib.py`)
```python
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
from scipy.spatial.transform import Rotation as Rot

def to_T(rvec, tvec):
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3))[0]; T[:3, 3] = np.ravel(tvec); return T
def from_T(T):
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()
def inv_T(T):
    Ti = np.eye(4); Ti[:3, :3] = T[:3, :3].T; Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]; return Ti
def rot_angle_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))

def robust_mean_T(Ts, rot_thresh_deg=2.0, trans_thresh=0.05, iters=3):
    """Robust average of 4x4 rigid transforms -> (T_mean, inlier_mask)."""
    Ts = np.asarray(Ts)
    R = Rot.from_matrix(Ts[:, :3, :3]); t = Ts[:, :3, 3]
    q = R.as_quat()
    d = np.arccos(np.clip(np.abs(q @ q.T), -1, 1)) * 2
    Rm = R[int(np.argmin(d.sum(1)))]; tm = np.median(t, 0)                    # medoid / median start
    inl = np.ones(len(Ts), bool)
    for _ in range(iters):
        ang = np.degrees((Rm.inv() * R).magnitude())
        dt = np.linalg.norm(t - tm, axis=1)
        ra = max(rot_thresh_deg, 3 * 1.4826 * np.median(ang)); rt = max(trans_thresh, 3 * 1.4826 * np.median(dt))
        inl = (ang < ra) & (dt < rt)
        if inl.sum() < 1: inl[:] = True
        Rm = R[inl].mean(); tm = t[inl].mean(0)                                  # chordal L2 mean of inliers
    T = np.eye(4); T[:3, :3] = Rm.as_matrix(); T[:3, 3] = tm
    return T, inl

def board_poses(obs, K, D, min_corners=6, max_rms=2.0):
    """obs[c][f] = (objp (N,3), imgp (N,2)) or None  ->  pose[c][f] = T_cam_board (4x4) or None."""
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
    W = np.where(count > 0, 1.0 / np.maximum(count, 1e-9), 0)                    # max spanning tree on counts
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
    C, F = len(poses), len(poses[0]); out = []
    for f in range(F):
        cand = [inv_T(T_c_ref[c]) @ poses[c][f] for c in range(C) if poses[c][f] is not None]
        out.append(None if not cand else (cand[0] if len(cand) == 1 else robust_mean_T(cand)[0]))
    return out

def rotate(points, rvecs):
    """Rodrigues-rotate points (N,3) by per-row rotation vectors (N,3), vectorised."""
    theta = np.linalg.norm(rvecs, axis=1)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        k = np.where(theta > 1e-12, rvecs / theta, 0.0)
    cos, sin = np.cos(theta), np.sin(theta)
    dot = np.sum(points * k, axis=1)[:, None]
    return cos * points + sin * np.cross(k, points) + dot * (1 - cos) * k

def project(Xc, K, D):
    """OpenCV pinhole + [k1,k2,p1,p2,k3]; Xc (N,3) camera coords; K (N,3,3); D (N,5). Matches cv2.projectPoints to 1e-13 px [V]."""
    x = Xc[:, 0] / Xc[:, 2]; y = Xc[:, 1] / Xc[:, 2]
    k1, k2, p1, p2, k3 = D.T
    r2 = x * x + y * y
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([K[:, 0, 0] * xd + K[:, 0, 1] * yd + K[:, 0, 2], K[:, 1, 1] * yd + K[:, 1, 2]], 1)

def bundle_adjust(obs, K, D, T_c_ref, T_ref_b, ref=0, loss='huber', f_scale=1.0,
                  refine_intrinsics=False, max_nfev=200, verbose=0):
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
        cp = np.zeros((C, 6)); cp[cams] = x[:o_int].reshape(nc, 6)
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

    A = lil_matrix((2 * nobs, len(x0)), dtype=np.int8)
    ci = np.array([cams.index(c) if c != ref else -1 for c in range(C)])[cam_i]
    has = ci >= 0
    for r in (2 * np.arange(nobs), 2 * np.arange(nobs) + 1):
        for k in range(6):
            A[r[has], 6 * ci[has] + k] = 1
            if ni: A[r, o_int + 6 * cam_i + k] = 1
            A[r, o_brd + 6 * frm_i + k] = 1
    r0 = fun(x0)
    res = least_squares(fun, x0, jac_sparsity=A, x_scale='jac', loss=loss, f_scale=f_scale, method='trf',
                        tr_solver='lsmr', tr_options={'atol': 1e-12, 'btol': 1e-12},   # <- essential (see A2 results)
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
    r = np.linalg.norm(residuals, axis=1); thr = max(floor_px, k_sigma * 1.4826 * np.median(r))
    k = 0; out = [[None] * len(obs[0]) for _ in obs]
    for c in range(len(obs)):
        for f in frames:
            o = obs[c][f]
            if o is None: continue
            n = len(o[0]); good = r[k:k + n] < thr; k += n
            if good.sum() >= min_corners: out[c][f] = (o[0][good], o[1][good])
    return out, thr, int((r >= thr).sum())

R_ZUP_FROM_BOARD = np.diag([1.0, -1.0, -1.0])   # board: X right, Y down rows, Z into board/floor -> Z up
def world_from_floor_board(T_ref_floorboard, origin_offset_board=(0, 0, 0)):
    """T_world_ref. World: origin at board point origin_offset_board (board coords, m), X = board +X,
    Y = board -Y, Z = up out of the printed face (right-handed, Z-up)."""
    T_w_b = np.eye(4); T_w_b[:3, :3] = R_ZUP_FROM_BOARD
    T_w_b[:3, 3] = -R_ZUP_FROM_BOARD @ np.asarray(origin_offset_board, float)
    return T_w_b @ inv_T(T_ref_floorboard)

# usage
# poses = board_poses(obs, K, D); T_c_ref, count = initial_extrinsics(poses, ref=0)
# T_ref_b = initial_board_poses(poses, T_c_ref)
# T_c_ref, T_ref_b, info = bundle_adjust(obs, K, D, T_c_ref, T_ref_b)              # Huber
# --or-- a = bundle_adjust(..., loss='linear'); obs2,_,_ = reject_outliers(obs, a[2]['residuals'], a[2]['frames'])
#        T_c_ref, T_ref_b, info = bundle_adjust(obs2, K, D, a[0], a[1], loss='linear')
# T_w_ref = world_from_floor_board(robust_mean_T([T_ref_b[f] for f in floor_frames])[0], (cols*sq/2, rows*sq/2, 0))
# T_cam_world[c] = T_c_ref[c] @ inv_T(T_w_ref)
```

### Synthetic test and achieved accuracy [V, `mc/test_multicam.py`]
Setup:
- Cameras on a 3 m circle, 2.0 +/- 0.2 m high, looking at (0,0,1). f 900-1100 px, 1280x720, real distortion.
- Board 5x7, 0.12 m squares, waved through a 2x2x1.3 m volume, 150 frames. A board view counts only if the board
  faces the camera at less than 70 deg and is inside the image.
- Corner noise sigma 0.5 px, 10 % corner dropout, **2 % gross outliers of 5-20 px**.
- The first 20 frames are a static board on the floor at the world origin.
- "World" errors are after fixing the Z-up world frame from the floor board. "Triangulation" is the DLT error on 500
  random points in the volume, with 0.5 px noise in the test points.

| scenario | cam rotation error (world) | cam centre error | relative to cam0 | triangulation mean / 95 % |
|---|---|---|---|---|
| 3 cams, init (spanning tree only) | 0.02-0.08 deg | 2.5-3.8 mm | 0.06-0.11 deg, 3-6.6 mm | 2.36 / 4.29 mm |
| 3 cams, **BA Huber** (684 params, 121 nfev, 2.8 s) | **0.012-0.047 deg** | **0.6-2.3 mm** | 0.04 deg, 1.4-3.0 mm | **2.05 / 3.71 mm** |
| 3 cams, two-stage linear BA (0.67 s) | 0.012-0.049 deg | 0.5-1.9 mm | 0.03-0.05 deg, 1.5-2.1 mm | 2.12 / 3.83 mm |
| 4 cams (OpenCV 5.1), BA Huber (726 params, 3.9 s) | 0.03-0.058 deg | 1.8-3.1 mm | 0.02-0.04 deg, 1.4-2.6 mm | 1.81 / 3.22 mm |
| 3 cams, **one** floor frame instead of 20 | about 0.11 deg common to all cameras | 3-7 mm | (unchanged) | 2.7-3.5 mm |
| intrinsics wrong (f +2 %, cx +6 px, k1 +0.03), extrinsics only | 0.31-0.43 deg | **66-72 mm** | 0.3 deg, 117-129 mm | **22.9 / 34.6 mm** |
| same, `refine_intrinsics=True` (fx, fy, cx, cy, k1, k2 per cam; hits 200 nfev) | 0.08-0.15 deg | 2.6-10 mm | | 7.2 mm (3 cams) / 3.1 mm (4 cams) |
| default lsmr tolerances (first run, 1 floor frame) | hits max_nfev=200, 4.5 s | | 0.09-0.17 deg, 3.5-9 mm | vs 0.003-0.04 deg, 1-1.9 mm when tight |

Takeaways:
- Calibrate intrinsics per phone and per locked mode carefully: same resolution, focus, zoom, OIS off and distortion
  correction off as at runtime (B5).
- Average many frames of the static floor board (FreeMoCap picks the lowest-velocity frame, see A3).
- If you refine intrinsics in BA, allow a higher `max_nfev`.
- The plain spanning-tree initialisation is already 3-7 mm and BA reaches about 1-3 mm in this synthetic case.
  Real-world numbers will be worse: rolling shutter, imperfect sync, board flatness.

**Sync between phones matters for a moving board** [D]: a board moving at 0.5 m/s with an 8 ms (half-frame) time
offset moves 4 mm. Pair frames by hub-synchronised timestamps (|dt| < 2 ms), move the board slowly, or use a
"stop and hold" procedure. Reject frames where the board velocity, estimated from consecutive per-camera poses, is
high.

### OpenCV 5.x `cv2.calibrateMultiview` (alternative, not recommended for now)
- Signature [V 5.1]:
  `calibrateMultiview(objPoints, imagePoints, imageSize, detectionMask, models, Ks, distortions, Rs, Ts[, flagsForIntrinsics[, flags[, criteria]]]) -> retval, Ks, distortions, Rs, Ts`.
  There is also `calibrateMultiviewExtended(...)`, which also returns `initializationPairs, rvecs0, tvecs0, perFrameErrors`.
- Argument shapes:
  - `imagePoints`: NUM_CAMERAS x NUM_FRAMES x NUM_POINTS x 2. Use -1 for unseen points, and an empty array for an
    unseen frame (that is what the official app `apps/multiview-calibration/multiview_calibration.py` does).
  - `detectionMask`: uint8 C x F.
  - `models`: uint8. `CALIB_MODEL_PINHOLE=0`, `CALIB_MODEL_FISHEYE=1`.
  - `flags` may include `CALIB_USE_INTRINSIC_GUESS=1`, `CALIB_USE_EXTRINSIC_GUESS=4194304`, `CALIB_STEREO_REGISTRATION`.
  - Output `Rs` came back as 3x1 rvecs, although the header says 3x3.
- Our attempt on the same 3-camera synthetic data (fixed intrinsics, partial views) **diverged** (RMS 6.7e18). This
  may have been misuse. It has no robust loss. Use the scipy pipeline above.

## A3. Refining extrinsics with body keypoints, and setting the world frame

### What existing tools do
- **anipose / aniposelib 0.8.0** [V, read `cameras.py`]:
  - `CameraGroup.calibrate_rows(all_rows, board, ...)` does `initCameraMatrix2D`, then per-camera board poses, then
    `get_initial_extrinsics` (max spanning tree on co-detection counts), then `bundle_adjust_iter`.
  - `bundle_adjust_iter(p2ds, extra=None, n_iters=6, start_mu=15, end_mu=1, max_nfev=200, ftol=1e-4, n_samp_iter=200, n_samp_full=1000, error_threshold=0.3, only_extrinsics=False)`:
    - Inputs: `p2ds` shape (C, N, 2), NaN = missing.
    - Each iteration resamples points, triangulates, and keeps points with error below mu. mu shrinks exponentially
      from 15 to 1 px (inspired by "Fast Global Registration").
    - Then it calls `bundle_adjust(..., loss='linear')`, which runs `least_squares(..., jac_sparsity, x_scale='jac',
      loss, f_scale=threshold, method='trf', tr_solver='lsmr')`.
  - BA unknowns are camera params plus a free 3D point per observation. Board poses are only a *soft* constraint:
    `errors_obj = 2*(p3d - transform(objp, rvec, tvec))/min_scale`.
  - Since `extra=None` accepts arbitrary correspondences, **body keypoints can be fed directly** as `p2ds` (C x N x 2
    with NaN). That is the anipose way to refine extrinsics with keypoints.
- **Pose2Sim 0.10.51** [V, `calibration.py`]:
  - The extrinsics methods are `'scene'` (click known 3D points), `'chess_static'` / `'charuco_static'` (one board
    image per camera, `board_position='vertical'|'horizontal'`, independent `solvePnP` per camera, objp in m), and
    `'charuco'` / `'keypoints'`.
  - **`'charuco'` (moving board) and `'keypoints'` both `raise NotImplementedError`.** The config says "Coming soon".
  - It can also import calibrations from caliscope, qualisys, optitrack, vicon, nokov, opencap, easymocap, biocv,
    anipose and freemocap.
- **FreeMoCap 1.8.2** [V, read the wheel]:
  - Calibration is aniposelib-based (`freemocap_anipose.py`).
  - Boards: `7x5 Charuco` (7 by 5 squares, DICT_4X4_250, marker = 0.8 of the square) and `5x3 Charuco`. The GUI
    default square size is 39 mm, and you enter the measured printed size.
  - **"Use charuco as groundplane"** (`set_charuco_board_as_groundplane`):
    1. Triangulate the charuco corners.
    2. Find a still frame where all three required corners are visible and the maximum corner velocity is below
       1 mm/s (`find_still_frame`, `max_allowed_velocity=1.0`).
    3. Origin = corner 0. x_hat = corner `(cols-1)*(rows-2)` minus origin, y_hat = corner `cols-2` minus origin
       (cols, rows = squares). z = x cross y. Re-orthogonalise y = z cross x.
    4. Rebase all extrinsics: `t_new = R_i @ origin + t_i`, `R_new = R_i @ [x y z]`.
  - It has no keypoint-based refinement.

### Recommended kifive keypoint refinement [V on synthetic data, `mc/keypoint_ba.py`]
- When: after the board calibration, optional and periodic (for example, phones nudged during a session).
- Unknowns: 6 per non-reference camera plus 3 per (frame, joint) 3D point.
- Residuals:
  - `sqrt(conf) * (project(X) - uv)` in px, for observations with conf >= 0.5.
  - **Plus a soft prior on the extrinsics** pulling toward the board calibration:
    `(x_cam - x_board) / sigma` with sigma = 1 deg and 5 cm, one sigma counted as one pixel. The prior also pins
    the 7th gauge (scale), which keypoints cannot fix.
- Solver: **`loss='linear'` with anipose-style iterative rejection**:
  1. Triangulate, then BA.
  2. Drop observations with error above 20 px. Re-triangulate, BA.
  3. Drop above 10 px. Re-triangulate, BA.
  4. Drop above 6 px. Re-triangulate, BA.
- Use `x_scale='jac'`, `tr_solver='lsmr'`, `tr_options={'atol':1e-10,'btol':1e-10}`, `ftol=1e-6`, `max_nfev=30`.
- Result:
  - Data: 3 cams, 600 frames x 26 joints. Per-keypoint noise of 1-5 px that grows as confidence drops. 3 % gross
    errors of up to 60 px (for example left/right swaps). Starting extrinsics off by about 0.3 deg / 43-55 mm.
  - After refinement: **0.046 deg / 5.4 mm and 0.013 deg / 6.0 mm**. 43.9k parameters, 4.6 s.
  - With `loss='huber'` and `x_scale='jac'` the camera block **did not move** (ftol stop) or crawled (100 nfev, still
    0.29 deg). Don't use Huber here.
```python
def triangulate_dlt(P_list, uv_norm, w):
    C, N = w.shape; X = np.zeros((N, 3))
    for i in range(N):
        A = []
        for c in range(C):
            if w[c, i] <= 0: continue
            P = P_list[c]; x, y = uv_norm[c, i]
            A.append(w[c, i] * (x * P[2] - P[0])); A.append(w[c, i] * (y * P[2] - P[1]))
        X[i] = (lambda V: V[-1, :3] / V[-1, 3])(np.linalg.svd(np.array(A))[2]) if len(A) >= 4 else np.nan
    return X

def _kp_ba(T_c_ref, K, D, uv, w, X0, ref, prior_sigma_rot_deg, prior_sigma_t, max_nfev):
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
        return np.hstack([r, (x[:6 * nc] - e0) / prior_scale])
    m = 2 * len(obs_c); A = lil_matrix((m + 6 * nc, len(x0)), dtype=np.int8)
    ci = np.array([cams.index(c) if c != ref else -1 for c in range(C)])[obs_c]; has = ci >= 0
    for r in (2 * np.arange(len(obs_c)), 2 * np.arange(len(obs_c)) + 1):
        for k in range(6): A[r[has], 6 * ci[has] + k] = 1
        for k in range(3): A[r, 6 * nc + 3 * obs_p + k] = 1
    for k in range(6 * nc): A[m + k, k] = 1
    res = least_squares(fun, x0, jac_sparsity=A, x_scale='jac', loss='linear', method='trf', tr_solver='lsmr',
                        tr_options={'atol': 1e-10, 'btol': 1e-10}, ftol=1e-6, max_nfev=max_nfev)
    cp = np.zeros((C, 6)); cp[cams] = res.x[:6 * nc].reshape(nc, 6)
    X = res.x[6 * nc:].reshape(N, 3)
    err = np.full((C, N), np.nan)
    Xc = rotate(X[obs_p], cp[obs_c, :3]) + cp[obs_c, 3:]
    err[obs_c, obs_p] = np.linalg.norm(project(Xc, Kn, Dn) - uv[obs_c, obs_p], axis=1)
    return [to_T(cp[c, :3], cp[c, 3:]) for c in range(C)], X, err, res

def refine_with_keypoints(T_c_ref, K, D, uv, conf, ref=0, conf_min=0.5, prior_sigma_rot_deg=1.0, prior_sigma_t=0.05,
                          thresholds_px=(20.0, 10.0, 6.0), max_nfev=30):
    """uv: C x N x 2 px (all frames x joints flattened, same N order in every camera), conf: C x N (0 = missing)."""
    C, N, _ = uv.shape
    w = np.where(conf >= conf_min, conf, 0.0)
    Ts = T_c_ref
    for i in range(len(thresholds_px) + 1):
        uvn = np.stack([cv2.undistortPoints(uv[c].reshape(-1, 1, 2).astype(np.float64), K[c], D[c]).reshape(-1, 2) for c in range(C)])
        X0 = triangulate_dlt([T[:3] for T in Ts], uvn, w)
        good = np.isfinite(X0).all(1) & ((w > 0).sum(0) >= 2)
        Ts, X, err, res = _kp_ba(Ts, K, D, uv[:, good], w[:, good], X0[good], ref, prior_sigma_rot_deg, prior_sigma_t, max_nfev)
        if i < len(thresholds_px):
            e = np.full((C, N), np.inf); e[:, good] = np.nan_to_num(err, nan=np.inf)
            w = np.where(e < thresholds_px[i], w, 0.0)
    return Ts, res
```
Practical notes:
- Use only well-localised joints (body, wrists, ankles, face corners). Skip fingers.
- Use only frames where 3 or more cameras see the joint.
- Subsample to about 10k points.
- Keypoints have about 1-5 px noise versus 0.1-0.5 px for the board, so don't let them override a good board
  calibration. Hence the prior. Check the change against the board-only result.

### World frame (Z-up), scale, origin [V convention, D math, verified in the synthetic test]
- **Scale**: use metres for `squareLength` and `markerLength`. Every pose and extrinsic is then in metres. Measure the
  printed square with calipers and use the measured value, because printers scale by about 0.5-1 % [U]. Keypoint-only
  calibration has no scale, so keep the board, or a known distance, in the loop.
- **Floor board**: lay the board flat, printed side up, and record about 1-2 s with all phones. Average `T_ref_board`
  over the still frames, or pick the lowest-velocity frame as FreeMoCap does. The board +Z axis then points **into
  the floor**. The Z-up world is
  `R_world_board = diag(1, -1, -1)`: X_w = board +X (along the 5-square edge), Y_w = -board Y, Z_w = up.
  Origin = board centre `(cols*sq/2, rows*sq/2, 0)` in board coordinates.
- Formula: `T_world_ref = T_world_board * inv(T_ref_board)`, then `T_cam_world = T_cam_ref * inv(T_world_ref)`. See
  `world_from_floor_board()` above. Point the board X edge where the actor will face (for example +X = forward).
- The output is right-handed Z-up in metres. Unreal is left-handed Z-up in centimetres: (x, -y, z) * 100. That
  conversion belongs to the Unreal side (outside this topic) [U].

## A4. Printable board

Recommendations [D from the detection-size measurements above, plus standard practice]:
- **5x7 squares (odd row count, so no legacy ambiguity), DICT_4X4_50.** The board needs only 17 markers. A 4x4
  dictionary has the biggest cells for a given marker size, which is best at distance. The 50-marker dictionary gives
  fewer false IDs.
- Marker size = 0.75 x square.
- Size by `square >= 30 px * Z / f_px`. A 1280x720 phone stream at about 65 deg HFOV has f of about 1000 px [U]. At
  Z = 4 m that means **square of 0.12 m or more**. At 1080p (f about 1500 px) it means 0.08 m.
- **A1 (594x841 mm): 5x7 with 115 mm squares** (575x805 mm). Room-scale extrinsics up to about 3.5-4 m at 720p.
- **A0 (841x1189 mm): 5x7 with 160 mm squares** (0.8x1.12 m). Up to about 5 m.
- **A3: 5x7 with 55 mm squares.** For intrinsics at 0.5-1.5 m only. You can also calibrate intrinsics with the big
  board by moving the phone closer.
- Mount the print on a rigid flat panel (foam board or dibond), matte, no lamination glare. Flatness errors go
  straight into the extrinsics.

Exact-DPI generator [V: the outputs were re-detected 24/24 and the PDF MediaBox equals the paper size]:
```python
import cv2, numpy as np
from PIL import Image
def make_charuco_print(cols=5, rows=7, square_mm=115.0, marker_ratio=0.75, dict_id=cv2.aruco.DICT_4X4_50,
                       paper_mm=(594, 841), dpi=300, out="charuco"):
    px_per_mm = dpi / 25.4
    sq_px = int(round(square_mm * px_per_mm))             # integer px per square -> no resampling
    square_mm_true = sq_px / px_per_mm                    # use THIS (or the caliper-measured value) as squareLength
    page_w, page_h = int(round(paper_mm[0] * px_per_mm)), int(round(paper_mm[1] * px_per_mm))
    bw, bh = cols * sq_px, rows * sq_px
    assert bw <= page_w and bh <= page_h
    board = cv2.aruco.CharucoBoard((cols, rows), square_mm_true / 1000, marker_ratio * square_mm_true / 1000,
                                   cv2.aruco.getPredefinedDictionary(dict_id))
    img = board.generateImage((bw, bh), marginSize=0, borderBits=1)
    page = np.full((page_h, page_w), 255, np.uint8)
    y0, x0 = (page_h - bh) // 2, (page_w - bw) // 2
    page[y0:y0 + bh, x0:x0 + bw] = img
    Image.fromarray(page).save(out + ".png", dpi=(dpi, dpi))
    Image.fromarray(page).save(out + ".pdf", resolution=dpi)   # PDF page = pixels/dpi inches -> print at 100 % / "actual size"
    return board, square_mm_true
```
Measured outputs [V]:
- A1, 5x7, 115 mm at 300 dpi: true square 114.977 mm, page 7016x9933 px, MediaBox 594.0x841.0 mm.
- A0, 160 mm at 200 dpi: 160.020 mm, MediaBox 841x1189 mm.
- A3, 55 mm at 300 dpi: 55.033 mm.
- PNG files are about 0.1 MB, PDFs about 1.2 MB.

Put the board definition on the print (dims, dictionary, legacy=False) so the hub config matches.

---------------------------------------------------------------------------------------------------------------

# PART B: Android Camera2, locking a phone camera for mocap

API levels below are [V] from the SDK `platform-37.2_r02/data/api-versions.xml`. Enum integers are [V] from
`CameraMetadata.java`.

## B5. Keys, values, semantics

### Timestamps
- `CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE` (API 21, `Integer`) [V]:
  - `SENSOR_INFO_TIMESTAMP_SOURCE_UNKNOWN = 0`: monotonic ns, comparable only within one camera, "roughly in the same
    timebase as `SystemClock.uptimeMillis`". Not comparable with sensors or other cameras.
  - `SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME = 1`: same timebase as `SystemClock.elapsedRealtimeNanos()` (API 17),
    so you can compare against any `elapsedRealtimeNanos` reading on the phone.
  - elapsedRealtime and uptime only diverge while the device sleeps.
  - kifive (implemented after this research): with an UNKNOWN source the app shifts every sensor timestamp
    to the elapsedRealtime base itself (`t + elapsedRealtimeNanos() - nanoTime()`, re-measured every second)
    and sets FRAME flag bit3 TS_CONVERTED; the hub drops frames with impossible capture times
    (`docs/SPEC.md` 2.2).
- `CaptureResult.SENSOR_TIMESTAMP` (API 21, `Long`, ns) [V]: "Time at start of exposure of first row of the image
  sensor active array". It is identical in all buffers of the same capture.
- `Image.getTimestamp()` (ns) [V]: depends on the source. For camera outputs it is set by the output's timestamp base.
- `OutputConfiguration.setTimestampBase(int)` (API 33) [V]:
  - `TIMESTAMP_BASE_DEFAULT = 0`. For a plain ImageReader this means SENSOR. For SurfaceView it means
    CHOREOGRAPHER_SYNCED. For MediaCodec, MediaRecorder, or an **ImageReader with `HardwareBuffer.USAGE_VIDEO_ENCODE`**
    it means MONOTONIC (uptime).
  - `TIMESTAMP_BASE_SENSOR = 1`: matches `onCaptureStarted` / `SENSOR_TIMESTAMP`.
  - `TIMESTAMP_BASE_MONOTONIC = 2`.
  - `TIMESTAMP_BASE_REALTIME = 3`: elapsedRealtime base, but only UNKNOWN-grade accuracy if the source is UNKNOWN.
  - `TIMESTAMP_BASE_CHOREOGRAPHER_SYNCED = 4`.
  - **For kifive: plain YUV ImageReader, base SENSOR or default. Then `image.timestamp == SENSOR_TIMESTAMP`.** Send
    `timestampSource` to the hub.
- Readout timestamps (API 34) [V]: `CameraCharacteristics.SENSOR_READOUT_TIMESTAMP` (`NOT_SUPPORTED=0`, `HARDWARE=1`),
  `CaptureCallback.onReadoutStarted`, `OutputConfiguration.setReadoutTimestampEnabled(boolean)`. Readout = start of
  exposure + exposure + a constant offset. Not needed if you use exposure-start timestamps.
- `CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW` (API 21, ns) [V]: time from the exposure start of the first row to that
  of the row after the last row of the active array, which is about the readout time. It may be reported for the full
  array even in cropped or binned modes: "scale this value by N/H".
- **Mocap time of a keypoint at sensor row y_s** [D]: `t = SENSOR_TIMESTAMP + EXPOSURE_TIME/2 + SKEW * (y_s / H_active)`.
  Map the YUV row to the sensor row with the crop mapping in B6. Using `y_s = H/2` for the whole frame is a fine first
  approximation.

### Focus
- `CaptureRequest.CONTROL_AF_MODE` (API 21): `CONTROL_AF_MODE_OFF = 0` (AUTO=1, MACRO=2, CONTINUOUS_VIDEO=3,
  CONTINUOUS_PICTURE=4, EDOF=5). Check `CONTROL_AF_AVAILABLE_MODES` [V].
  - The doc says that when `CONTROL_AE_MODE` is OFF, AF behaviour is device dependent: "set AF mode to OFF when AE is
    OFF" [V].
- `CaptureRequest.LENS_FOCUS_DISTANCE` (API 21, `Float`) [V]:
  - Units per `LENS_INFO_FOCUS_DISTANCE_CALIBRATION` (API 21): `UNCALIBRATED=0`, `APPROXIMATE=1`, `CALIBRATED=2`.
  - **APPROXIMATE and CALIBRATED use diopters (1/m)**: 0.0 = infinity, larger = closer. **UNCALIBRATED** units are
    arbitrary, but 0 is still farthest and `LENS_INFO_MINIMUM_FOCUS_DISTANCE` is nearest.
  - The value is clamped to `[0, LENS_INFO_MINIMUM_FOCUS_DISTANCE]`. A minimum focus distance of 0 means fixed focus.
  - It can take several frames to apply. Watch `CaptureResult.LENS_STATE` (STATIONARY / MOVING).
  - The key is "FULL" capability: manual focus needs `MANUAL_SENSOR`. LEGACY devices support only 0.
  - `LENS_INFO_HYPERFOCAL_DISTANCE` is reported when the calibration is APPROXIMATE or CALIBRATED.
  - For a 2-5 m volume, use about 0.3-0.4 diopters (2.5-3.3 m) or the hyperfocal distance [D].
  - **Focus changes focal length (breathing)** [U], so keep the same value at intrinsic-calibration time and at
    capture time.

### Stabilisation, distortion correction, zoom (all change geometry per frame, so turn them off)
- `LENS_OPTICAL_STABILIZATION_MODE` (API 21): `OFF=0`, `ON=1`. Check `LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION`. It
  may take several frames to switch, and the result metadata shows the actual mode [V].
- `CONTROL_VIDEO_STABILIZATION_MODE` (API 21): `OFF=0`, `ON=1`, `PREVIEW_STABILIZATION=2` (API 33). It can modify the
  crop region. It is often a session parameter, so set it through `SessionConfiguration.setSessionParameters` [V].
- `DISTORTION_CORRECTION_MODE` (**API 28**): `OFF=0`, `FAST=1`, `HIGH_QUALITY=2`. Check
  `DISTORTION_CORRECTION_AVAILABLE_MODES` (API 28). Devices that don't support it list only OFF [V].
  - **On by default on supporting devices.** It applies to YUV, JPEG and DEPTH16, not RAW.
  - With **OFF**, crop region and other metadata coordinates are in `SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE`.
    Otherwise they are in `SENSOR_INFO_ACTIVE_ARRAY_SIZE`.
  - **Set OFF** for a well-defined geometry that matches `LENS_INTRINSIC_CALIBRATION` and `LENS_DISTORTION`. Then
    calibrate the distortion yourself (A1).
- `CONTROL_ZOOM_RATIO` (**API 30**, `Float`): range from `CONTROL_ZOOM_RATIO_RANGE` (API 30). Defaults to 1.0 if not
  set. With zoomRatio != 1, `SCALER_CROP_REGION` may only letterbox or pillarbox [V].
  - On physical streams of a logical camera, the physical result has zoomRatio 1.0 and the crop region shows that
    camera's zoom [V].
  - `CONTROL_SETTINGS_OVERRIDE` (API 34, `OFF=0`, `ZOOM=1`) exists for faster zoom. Don't use it.

### Frame rate (60 fps)
- `CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE` (API 21, `Range<Integer>`). It only constrains AE. Use one of
  `CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES` (`Range<Integer>[]`) [V].
  - Real max fps = `min(range.upper, 1/max(stream min durations))`.
  - It is typically a session parameter: pass it in `SessionConfiguration.setSessionParameters()` (API 28) [V].
  - **Use (60,60)** for a constant rate.
- `StreamConfigurationMap.getOutputMinFrameDuration(int format, Size size)` returns ns. 0 means unknown (possible
  without MANUAL_SENSOR). It is the minimum frame duration when only that stream is configured with processing at
  OFF/FAST. With several streams, the maximum applies [V].
- 60 fps check:
  `ranges.any{it.lower==60 && it.upper==60} && sizes(YUV_420_888).contains(size) && minDur(YUV_420_888,size) <= 16_666_667`.
  Do this for 1280x720 and 1920x1080.
- **Constrained high-speed sessions (120 fps and up) accept only SurfaceView, SurfaceTexture or encoder surfaces, at
  most 2, from `getHighSpeedVideoSizes`. ImageReader YUV is not allowed** [V, CameraDevice.java]. The doc also says a
  regular session may use high fps if `CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES` lists it.

### Exposure, white balance
- **Manual exposure** requires capability `REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR = 1` [V]:
  - `CONTROL_MODE = CONTROL_MODE_AUTO (1)` (OFF=0 would also disable AWB), `CONTROL_AE_MODE = CONTROL_AE_MODE_OFF (0)`
    (`ON=1`).
  - `SENSOR_EXPOSURE_TIME` (`Long`, **ns**, range `SENSOR_INFO_EXPOSURE_TIME_RANGE`; the sensor shortens to the
    nearest possible value).
  - `SENSOR_SENSITIVITY` (`Integer`, ISO, range `SENSOR_INFO_SENSITIVITY_RANGE`; gain below
    `SENSOR_MAX_ANALOG_SENSITIVITY` is analog-only).
  - `SENSOR_FRAME_DURATION` (`Long`, ns, from start of readout to start of the next readout since Android 13; capped
    at `max(duration, exposure + overhead)`).
  - These three only take effect when `CONTROL_AE_MODE` or `CONTROL_MODE` is OFF. With AE OFF, **you must set the
    frame duration yourself** (16,666,667 ns for 60 fps) [V].
  - API 36 adds `CONTROL_AE_PRIORITY_MODE` (`OFF=0`, `SENSOR_SENSITIVITY_PRIORITY=1`,
    `SENSOR_EXPOSURE_TIME_PRIORITY=2`). It lets AE keep running with a fixed exposure time [V].
- **AE lock** (`CONTROL_AE_LOCK`, Boolean, API 21; `CONTROL_AE_LOCK_AVAILABLE`) works on all devices. AE keeps its
  latest values [V].
  - Settings in flight may still change after locking. The doc's procedure for switching to manual: lock AE, wait for
    a result with AE locked (`CONTROL_AE_STATE == LOCKED`), copy `SENSOR_EXPOSURE_TIME` and `SENSOR_SENSITIVITY` from
    that result into a manual request.
  - Exposure compensation changes still apply while locked.
- **Mocap choice**: short exposure against motion blur, 1-4 ms [U]. Keep exposure x ISO equal to the AE result's
  product (for example AE 16 ms @ ISO 200 becomes 2 ms @ ISO 1600). Watch for rolling-shutter flicker banding under
  50/60 Hz lights [U].
- `CONTROL_AWB_LOCK` (Boolean, API 21; `CONTROL_AWB_LOCK_AVAILABLE`). Only meaningful with `CONTROL_AWB_MODE_AUTO (1)`.
  Same lock procedure as AE [V].

### Logical multi-camera and physical camera choice
- `REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA = 11` (API 28) [V].
  - `CameraCharacteristics.getPhysicalCameraIds(): Set<String>` (API 28). On API 29+ a physical id may be hidden from
    `getCameraIdList()`, but you can still query `getCameraCharacteristics(physicalId)`. If it is listed, you can open
    it standalone.
  - `OutputConfiguration.setPhysicalCameraId(String?)` (API 28) must be called before the session is created. `null`
    means a logical stream.
  - Whether a physical-stream combination is supported can be queried with `isSessionConfigurationSupported`.
  - The physical cameras of a logical camera must report `LENS_POSE_REFERENCE`, `LENS_POSE_ROTATION`,
    `LENS_POSE_TRANSLATION`, `LENS_INTRINSIC_CALIBRATION` and `LENS_DISTORTION`.
  - `LOGICAL_MULTI_CAMERA_SENSOR_SYNC_TYPE` (API 28): `APPROXIMATE` / `CALIBRATED`.
- **Why zoom ratio 1.0 can still switch lenses** [V]: `CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID` (API 29)
  documents that the device "may choose to switch between the physical cameras when application changes FOCAL_LENGTH
  or SCALER_CROP_REGION". If the key is unavailable, "the camera device implementation may still switch between
  different active physical cameras based on use case".
  - The zoom ratio only defines the field of view. The HAL picks the lens [V]. Examples from memory [U]: macro or
    close-focus switching to the ultrawide, low-light fallbacks, and a min zoom below 1.0 (ultrawide) making 1.0
    hand-off-capable.
  - **kifive**:
    1. Prefer opening the main *physical* camera id directly, if it is in `getCameraIdList()`.
    2. Otherwise open the logical camera and pin the stream with `setPhysicalCameraId(mainId)`. Choose the main id by
       `LENS_INFO_AVAILABLE_FOCAL_LENGTHS` closest to the logical default.
    3. Log `LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID` and `SCALER_CROP_REGION` every frame, and invalidate the
       calibration if either changes.
  - Physical-specific request keys: `CameraDevice.createCaptureRequest(template, Set<String> physicalIds)` plus
    `CaptureRequest.Builder.setPhysicalCameraKey(key, value, physicalId)` (API 28) [U on behaviour].

### Kotlin (compiled against `android.jar` API 37.2 with Kotlin 2.1, so the API surface is [V]; runtime behaviour [U])
```kotlin
package kifive.camera
import android.graphics.ImageFormat
import android.graphics.Rect
import android.hardware.camera2.*
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.util.Range
import android.util.Size
import java.util.concurrent.Executor

data class LockedCameraInfo(val cameraId: String, val physicalId: String?, val size: Size, val fps: Int,
    val timestampRealtime: Boolean, val intrinsics: FloatArray?, val distortion: FloatArray?,
    val preCorrectionArray: Rect?, val activeArray: Rect?)

object MocapCamera {
    private fun has(c: CameraCharacteristics, cap: Int) =
        c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.contains(cap) == true

    fun supportsFps(c: CameraCharacteristics, size: Size, fps: Int): Boolean {
        val ranges: Array<Range<Int>> = c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES) ?: return false
        if (ranges.none { it.lower == fps && it.upper == fps }) return false
        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return false
        if (map.getOutputSizes(ImageFormat.YUV_420_888)?.none { it == size } != false) return false
        val minDurNs = map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, size)    // 0 = unknown
        return minDurNs == 0L || minDurNs <= 1_000_000_000L / fps
    }

    fun mainPhysicalId(cm: CameraManager, logicalId: String): String? {
        val c = cm.getCameraCharacteristics(logicalId)
        if (!has(c, CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)) return null
        val f0 = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
        return c.physicalCameraIds.minByOrNull { pid ->
            val f = cm.getCameraCharacteristics(pid).get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
            if (f0 == null) 0f else kotlin.math.abs(f - f0)
        }
    }

    fun describe(cm: CameraManager, id: String, physicalId: String?, size: Size, fps: Int): LockedCameraInfo {
        val c = cm.getCameraCharacteristics(physicalId ?: id)
        return LockedCameraInfo(id, physicalId, size, fps,
            c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME,
            c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION),                                 // [fx, fy, cx, cy, s]
            if (Build.VERSION.SDK_INT >= 28) c.get(CameraCharacteristics.LENS_DISTORTION) else null,  // [k1, k2, k3, p1, p2]
            c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE),
            c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE))
    }

    fun lockForMocap(b: CaptureRequest.Builder, c: CameraCharacteristics, fps: Int, focusDiopters: Float,
                     exposureNs: Long?, iso: Int?) {
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        b.set(CaptureRequest.CONTROL_CAPTURE_INTENT, CameraMetadata.CONTROL_CAPTURE_INTENT_VIDEO_RECORD)
        b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(fps, fps))
        val minFocus = c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        if (minFocus > 0f && c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)?.contains(CameraMetadata.CONTROL_AF_MODE_OFF) == true) {
            b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
            b.set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDiopters.coerceIn(0f, minFocus))
        }
        if (c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF) == true)
            b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        if (Build.VERSION.SDK_INT >= 28 && c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)
                ?.contains(CameraMetadata.DISTORTION_CORRECTION_MODE_OFF) == true)
            b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
        if (Build.VERSION.SDK_INT >= 30 && c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) != null)
            b.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f)
        if (exposureNs != null && iso != null && has(c, CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR)) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposureNs)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
            b.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / fps)
        } else b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
        b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
    }
    fun lockAeAwb(b: CaptureRequest.Builder) { b.set(CaptureRequest.CONTROL_AE_LOCK, true); b.set(CaptureRequest.CONTROL_AWB_LOCK, true) }

    fun createSession(device: CameraDevice, reader: ImageReader, physicalId: String?, sessionParams: CaptureRequest,
                      executor: Executor, cb: CameraCaptureSession.StateCallback) {
        val oc = OutputConfiguration(reader.surface)
        if (physicalId != null) oc.setPhysicalCameraId(physicalId)
        if (Build.VERSION.SDK_INT >= 33) oc.setTimestampBase(OutputConfiguration.TIMESTAMP_BASE_SENSOR)
        val sc = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, listOf(oc), executor, cb)
        sc.setSessionParameters(sessionParams)
        device.createCaptureSession(sc)
    }

    val resultCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, res: TotalCaptureResult) {
            val ts = res.get(CaptureResult.SENSOR_TIMESTAMP)            // == Image.getTimestamp() (base SENSOR)
            val exp = res.get(CaptureResult.SENSOR_EXPOSURE_TIME)
            val skew = res.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)
            val activePhys = if (Build.VERSION.SDK_INT >= 29) res.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) else null
            val crop = res.get(CaptureResult.SCALER_CROP_REGION)          // needed for intrinsics mapping (B6)
            val focus = res.get(CaptureResult.LENS_FOCUS_DISTANCE)
            // also check: LENS_STATE, LENS_OPTICAL_STABILIZATION_MODE, CONTROL_VIDEO_STABILIZATION_MODE, DISTORTION_CORRECTION_MODE
        }
    }
    fun newReader(size: Size, handler: Handler, onImage: (ImageReader) -> Unit): ImageReader =
        ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 4)
            .also { it.setOnImageAvailableListener({ r -> onImage(r) }, handler) }
}
```
Locking sequence [D]:
1. Open the camera and pick the size and 60 fps with `supportsFps`.
2. Build the session with session params (fps range, stabilization OFF).
3. Stream with AE and AWB on for about 1 s.
4. Lock AE and AWB, or switch to manual exposure (copy ISO from the result and scale it for a short exposure). Set AF
   OFF, the focus distance, OIS OFF, distortion correction OFF and zoom 1.0.
5. Wait for results confirming `LENS_STATE == STATIONARY` and the requested modes.
6. Send the `LockedCameraInfo` and per-frame (`ts`, exposure, skew) to the hub.

## B6. `LENS_INTRINSIC_CALIBRATION` and `LENS_DISTORTION`: semantics and conversion to OpenCV for an ImageReader buffer

- `LENS_INTRINSIC_CALIBRATION` (CameraCharacteristics API 23; also a per-frame CaptureResult key, API 23):
  `float[5] = [f_x, f_y, c_x, c_y, s]`.
  - `K = [[f_x, s, c_x],[0, f_y, c_y],[0, 0, 1]]`.
  - **Units: pixels in the `SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE` coordinate system**, with (0,0) at the
    top-left of that rectangle. "the center of pixel (x,y) is located at coordinate (x + 0.5, y + 0.5)".
  - Apply the pose and intrinsics, then `LENS_DISTORTION`, then shift into `activeArraySize` coordinates for processed
    (non-RAW) outputs [V].
  - It may be null. It is required on physical cameras of a logical multi-camera.
  - CTS ITS checks that it is within 20 % of `pixel_w*focal/sensor_w` [V].
- `LENS_DISTORTION` (**API 28**; replaces `LENS_RADIAL_DISTORTION` API 23, deprecated in 28 because "inconsistently
  defined", with 6 coefficients and a different normalisation, so don't use it) [V]:
  `float[5] = [kappa_1, kappa_2, kappa_3, kappa_4, kappa_5]` with
  `x_c = x_i(1+k1 r^2+k2 r^4+k3 r^6) + k4(2 x_i y_i) + k5(r^2+2x_i^2)`, `y_c = y_i(...) + k5(2 x_i y_i) + k4(r^2+2y_i^2)`.
  - `[x_i,y_i]` is the ideal (corrected) coordinate and `[x_c,y_c]` is where to sample the raw image. **This is the
    same direction as OpenCV's projection model.**
  - Normalisation, from AOSP `DistortionMapper.cpp`: `y = (y_px - c_y)/f_y`, `x = (x_px - c_x - s*y)/f_x` [V].
  - **OpenCV `distCoeffs` = `[k1, k2, p1, p2, k3]` = `[d[0], d[1], d[3], d[4], d[2]]`**. This is exactly what CTS
    `camera_properties_utils.get_distortion_matrix()` returns [V].
- Coordinate systems and crop:
  - With `DISTORTION_CORRECTION_MODE == OFF`, YUV output pixels come from the pre-correction array and
    `SCALER_CROP_REGION` is in pre-correction coordinates [V].
  - Each output stream takes the crop region and crops it further, *centred*, to its own aspect ratio (letterbox if the
    output is wider, pillarbox if it is narrower), then scales [V, `SCALER_CROP_REGION` doc example: active
    2000x1500, crop (0,0,2000,1500), 1280x720 stream source = (0,187,2000,1312)].
  - CTS ITS `undo_zoom()` [V] implements exactly this inverse: `sensor_x = crop.left + off_x + yuv_x/zoom`.
  - With correction ON, the framework maps between the arrays only by **linear scaling**, and `c_x` in active-array
    coordinates is `c_x - (active.left - precorr.left)` [V DistortionMapper].
- **Conversion to an OpenCV K for an `out_w x out_h` buffer** [D, numerically checked]. Projecting with
  `cv2.projectPoints` and the result equals the Android model mapped through the ITS inverse within 1.7e-13 px:
```python
def camera2_to_opencv(intr, lens_dist, crop, out_w, out_h):
    """intr=[fx,fy,cx,cy,s] (LENS_INTRINSIC_CALIBRATION), lens_dist=[k1,k2,k3,p1,p2] (LENS_DISTORTION) or None,
    crop=(left,top,right,bottom) = CaptureResult.SCALER_CROP_REGION in pre-correction coords
    (DISTORTION_CORRECTION_MODE OFF; with no zoom it equals (0,0,precorr.width,precorr.height))."""
    fx, fy, cx, cy, s = intr
    l, t, r, b = crop; cw, ch = r - l, b - t
    a = out_w / out_h
    if a > cw / ch: scale = out_w / cw; ox = l; oy = t + (ch - cw / a) / 2      # letterbox (e.g. 16:9 from 4:3)
    else:           scale = out_h / ch; oy = t; ox = l + (cw - ch * a) / 2      # pillarbox
    K = np.array([[fx * scale, s * scale, (cx - ox) * scale - 0.5],             # -0.5: Android pixel centre is +0.5
                  [0, fy * scale, (cy - oy) * scale - 0.5],
                  [0, 0, 1.0]])
    dist = None if lens_dist is None else np.array([lens_dist[0], lens_dist[1], lens_dist[3], lens_dist[4], lens_dist[2]])
    return K, dist   # distortion is in normalised coords, so it does not change with scale or crop
```
  Example: 4032x3024 array, 1280x720 output gives scale 0.31746 and oy = 378.
- Caveat [V doc]: "the camera device will treat different camera sensor output sizes (potentially with in-sensor crop)
  as the same crop of activeArraySize". Real ISPs may bin or crop in ways this model hides, and the values can be
  APPROXIMATE or null [U]. **Use the Camera2 K only as an initial guess or a sanity check. The ChArUco calibration at
  the exact runtime mode is authoritative.**

## B7. YUV_420_888 access, fast affine sampling, ImageReader at 60 fps

Facts [V, ImageFormat.java / Image.java / ImageReader.java]:
- `ImageFormat.YUV_420_888 = 0x23`. A generic 4:2:0 format, "planar or semiplanar ... (but not fully interleaved)".
  `getPlanes()` returns **[0]=Y, [1]=U (Cb), [2]=V (Cr)**.
  - **Y pixelStride is always 1.**
  - **U and V have the same rowStride and pixelStride**, which may be 1 (I420-like) or 2 (NV12 or NV21-like).
  - `rowStride` (bytes between rows) is always > 0 and may be greater than the width (padding).
  - Each plane's `getBuffer()` is a *direct* ByteBuffer.
  - `Image.getCropRect()` gives the valid region in the largest plane.
- Pitfalls:
  - Never assume `rowStride == width` [V].
  - Never assume U/V order or interleaving: use each plane's own buffer and strides [V].
  - With pixelStride 2 on Qualcomm, the V and U planes are usually views of one NV21 buffer (V buffer = U buffer
    minus 1 byte) [U].
  - The last chroma row is often **one byte shorter** than `rowStride*h/2`. Don't bulk-copy `rowStride*rows` bytes
    [U, common report; our test emulates it].
  - `ByteBuffer.get(i)` returns a signed byte, so use `and 0xFF`.
  - Colour range is not specified by the API. Camera YUV is usually BT.601 full range (JFIF) [U]. OpenCV's
    `COLOR_YUV2RGB_NV21` uses limited range.
- `ImageReader.newInstance(w, h, ImageFormat.YUV_420_888, maxImages)` (API 19) [V]:
  - When `maxImages` images are acquired, the reader blocks new frames (and the camera's buffer queue).
  - `acquireLatestImage()` acquires everything available and closes all but the newest. It needs
    `maxImages - currentlyAcquired >= 2` to actually discard.
  - It throws `IllegalStateException` once maxImages are held without `close()`.
  - `acquireNextImage()` causes "ever-increasing delay, followed by a complete stall" if misused.
- **60 fps recipe** [D]:
  - Use `maxImages = 3-4`.
  - Run `onImageAvailable` on a dedicated HandlerThread and call `acquireLatestImage()`.
  - **Immediately sample the 192x256 crop (code below, about 1 ms on a desktop JVM, a few ms on a phone [U]) and
    `image.close()`.**
  - Hand the float tensor to the NPU thread (double-buffer the tensors).
  - Keep `image.timestamp` with the tensor.
  - Don't set `USAGE_VIDEO_ENCODE` on the reader, because it changes the timestamp base.
- Affine sampler [V: compiled with Kotlin 2.1 and run on a JVM against an emulated NV21 frame (rowStride 1344 for
  width 1280, pixelStride 2, short last row)]:
  - Matches an independent numpy reference to a mean abs diff of 0.014/255. Differences occur only at chroma-block
    boundaries, from float accumulation.
  - With swapped U/V the diff would be 44.6.
  - Against `cvtColor(NV21)+warpAffine` (limited range) the mean diff is 1.57.
  - 1.08 ms per 192x256 crop on the desktop JVM.
```kotlin
import java.nio.ByteBuffer
import kotlin.math.floor
/** inv = dst->src affine, 6 floats [m00 m01 m02 m10 m11 m12] (= cv2.invertAffineTransform(M) of the warpAffine matrix M),
 *  OpenCV pixel-centre convention. Output planar CHW float (R,G,B planes), (v - mean[c]) / std[c]. */
object YuvAffineSampler {
    fun sample(yBuf: ByteBuffer, yRowStride: Int, uBuf: ByteBuffer, vBuf: ByteBuffer, uvRowStride: Int, uvPixelStride: Int,
               srcW: Int, srcH: Int, inv: FloatArray, outW: Int, outH: Int, out: FloatArray,
               mean: FloatArray, std: FloatArray, fullRange: Boolean = true, pad: Float = 0f) {
        val plane = outW * outH
        val isR = 1f / std[0]; val isG = 1f / std[1]; val isB = 1f / std[2]
        val maxX = srcW - 1; val maxY = srcH - 1
        val cMaxX = (srcW - 1) shr 1; val cMaxY = (srcH - 1) shr 1
        var o = 0
        for (yd in 0 until outH) {
            var xs = inv[1] * yd + inv[2]; var ys = inv[4] * yd + inv[5]
            for (xd in 0 until outW) {
                var r: Float; var g: Float; var b: Float
                if (xs < -0.5f || ys < -0.5f || xs > maxX + 0.5f || ys > maxY + 0.5f) { r = pad; g = pad; b = pad }
                else {
                    val fx = floor(xs); val fy = floor(ys); val ax = xs - fx; val ay = ys - fy
                    var x0 = fx.toInt(); var y0 = fy.toInt(); var x1 = x0 + 1; var y1 = y0 + 1
                    if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0; if (x1 > maxX) x1 = maxX; if (y1 > maxY) y1 = maxY
                    if (x0 > maxX) x0 = maxX; if (y0 > maxY) y0 = maxY
                    val r0 = y0 * yRowStride; val r1 = y1 * yRowStride
                    val p00 = yBuf.get(r0 + x0).toInt() and 0xFF; val p01 = yBuf.get(r0 + x1).toInt() and 0xFF
                    val p10 = yBuf.get(r1 + x0).toInt() and 0xFF; val p11 = yBuf.get(r1 + x1).toInt() and 0xFF
                    val top = p00 + (p01 - p00) * ax; val bot = p10 + (p11 - p10) * ax
                    var yy = top + (bot - top) * ay                                    // bilinear luma
                    var xi = (xs + 0.5f).toInt(); var yi = (ys + 0.5f).toInt()
                    if (xi > maxX) xi = maxX; if (yi > maxY) yi = maxY
                    var cx = xi shr 1; var cy = yi shr 1
                    if (cx > cMaxX) cx = cMaxX; if (cy > cMaxY) cy = cMaxY
                    val ci = cy * uvRowStride + cx * uvPixelStride                     // nearest 2x2 chroma
                    val u = (uBuf.get(ci).toInt() and 0xFF) - 128f; val v = (vBuf.get(ci).toInt() and 0xFF) - 128f
                    if (fullRange) { r = yy + 1.402f * v; g = yy - 0.344136f * u - 0.714136f * v; b = yy + 1.772f * u }
                    else { yy = 1.164f * (yy - 16f); r = yy + 1.596f * v; g = yy - 0.391f * u - 0.813f * v; b = yy + 2.018f * u }
                    r = r.coerceIn(0f, 255f); g = g.coerceIn(0f, 255f); b = b.coerceIn(0f, 255f)
                }
                out[o] = (r - mean[0]) * isR; out[plane + o] = (g - mean[1]) * isG; out[2 * plane + o] = (b - mean[2]) * isB
                o++; xs += inv[0]; ys += inv[3]
            }
        }
    }
}
// Android call site:
// val p = image.planes
// YuvAffineSampler.sample(p[0].buffer, p[0].rowStride, p[1].buffer, p[2].buffer, p[1].rowStride, p[1].pixelStride,
//                         image.width, image.height, inv, 192, 256, tensor, MEAN, STD); image.close()
```
- Order the output R, G, B (or B, G, R) and set mean/std to match what the RTMW ONNX export expects. That belongs to
  the RTMW topic. rtmlib's RTMPose uses mean (123.675, 116.28, 103.53) and std (58.395, 57.12, 57.375) [U here].
- Keypoints from the network are in crop pixels. Map them back to full-frame YUV pixels with the forward affine `M`,
  then to calibrated pixels. If you calibrated intrinsics on the same YUV stream, no further mapping is needed.

---------------------------------------------------------------------------------------------------------------

## Not verified, or verified only partly
- docs.opencv.org could not be reached (DNS blocked here). OpenCV facts come from running the wheels, docstrings,
  `.pyi` stubs and the 5.x header and app from raw.githubusercontent.com.
- PR #28380 is known only from the GitHub search API (title, closed date). Which release first shipped it was
  inferred from measurement: biased in 4.13.0.92, fixed in 4.14.0.94.
- `cv2.calibrateMultiview` (5.x) diverged in our test. It could be misuse, so this is not a verdict on the function.
- All accuracy numbers are synthetic: ideal pinhole plus Brown distortion, global shutter, perfect sync, flat board.
  Expect worse on real phones.
- Camera2 runtime behaviour was not tested on a device. Unverified: how phones actually honour
  DISTORTION_CORRECTION OFF and OIS OFF, lens switching at zoom 1.0 (macro or low light), and real ISP crop/scale
  geometry versus the documented model.
- Typical values from memory, not checked: rolling-shutter skew, f of about 1000 px at 720p, the colour range of
  camera YUV, the 1-byte-short chroma buffer and the NV21 aliasing on Qualcomm.
- `setPhysicalCameraKey` and physical-request behaviour were not exercised. The Kotlin code compiles against API 37.2
  `android.jar` but was not run on Android.
- Phone timing of the YUV sampler is unknown (1.08 ms is desktop JVM).

## Files produced (scratchpad, reproducible)
- `docs/research/reference/synth_detect.py`: ChArUco render, detect, calibrate, PnP.
  Run with any venv: `calibwork/{v410,v411,v412,v413,v414,venv(5.1)}`.
- `docs/research/reference/flat.py`: the 0.5 px bias test.
- `docs/research/reference/minsize2.py`: detection size limits.
- `docs/research/reference/multicam_calib.py`, `test_multicam.py`, `keypoint_ba.py`,
  `test_cvmulti.py`.
- `docs/research/reference/make_board.py`, and `boards/*.png|pdf` (A1, A0, A3 boards).
- `docs/research/reference/camera2_k.py`: Camera2 to OpenCV K conversion plus check.
- `docs/research/reference/YuvAffineSampler.kt`, `MocapCamera.kt`, `test_yuv.py`.
  Compile with `kt/lib` (Kotlin 2.1.0 embeddable compiler from Maven Central) and
  `calibwork/android/sdk/android-37.2/android.jar`.
- `docs/research/reference/android/*.java|xml|cpp`: the AOSP sources quoted above.
