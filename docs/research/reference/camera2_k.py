import numpy as np, cv2
def camera2_to_opencv(intr, lens_dist, crop, out_w, out_h):
    """intr = LENS_INTRINSIC_CALIBRATION [fx, fy, cx, cy, s] (pre-correction active array px, pixel-centre at +0.5)
    lens_dist = LENS_DISTORTION [k1, k2, k3, p1, p2] (Android order) or None
    crop = SCALER_CROP_REGION from the CaptureResult (left, top, right, bottom) in the SAME coordinate system
           (pre-correction array when DISTORTION_CORRECTION_MODE == OFF).  Use the full pre-correction array
           rect expressed as (0, 0, w, h) if no crop/zoom is applied.
    Returns K (3x3) and dist [k1, k2, p1, p2, k3] for an out_w x out_h ImageReader buffer, OpenCV convention."""
    fx, fy, cx, cy, s = intr
    l, t, r, b = crop; cw, ch = r - l, b - t
    out_aspect = out_w / out_h
    if out_aspect > cw / ch:          # output wider than crop -> letterbox: full crop width, crop top/bottom
        scale = out_w / cw; ox = l; oy = t + (ch - cw / out_aspect) / 2
    else:                             # output narrower -> pillarbox
        scale = out_h / ch; oy = t; ox = l + (cw - ch * out_aspect) / 2
    K = np.array([[fx * scale, s * scale, (cx - ox) * scale - 0.5],
                  [0, fy * scale, (cy - oy) * scale - 0.5],
                  [0, 0, 1.0]])
    dist = None if lens_dist is None else np.array([lens_dist[0], lens_dist[1], lens_dist[3], lens_dist[4], lens_dist[2]])
    return K, dist

if __name__ == "__main__":
    rng = np.random.default_rng(3)
    # hypothetical 4:3 sensor, pre-correction array 4032x3024, crop = full array, 1280x720 output (letterbox)
    intr = [3050.0, 3048.0, 2010.3, 1515.8, 0.0]; ld = [0.08, -0.21, 0.11, 0.0011, -0.0007]
    crop = (0, 0, 4032, 3024); W, H = 1280, 720
    K, D = camera2_to_opencv(intr, ld, crop, W, H)
    X = np.column_stack([rng.uniform(-1, 1, 200), rng.uniform(-0.5, 0.5, 200), rng.uniform(2, 4, 200)])
    # Android model in sensor coords (AOSP DistortionMapper::mapCorrectedToRawImpl): normalise, distort, back to px
    xw, yw = X[:, 0] / X[:, 2], X[:, 1] / X[:, 2]
    k = ld; r2 = xw * xw + yw * yw; F = 1 + k[0] * r2 + k[1] * r2 ** 2 + k[2] * r2 ** 3
    xc = xw * F + k[3] * 2 * xw * yw + k[4] * (r2 + 2 * xw * xw)
    yc = yw * F + k[4] * 2 * xw * yw + k[3] * (r2 + 2 * yw * yw)
    Xs = intr[0] * xc + intr[4] * yc + intr[2]; Ys = intr[1] * yc + intr[3]       # Android continuous coords
    # CTS ITS undo_zoom(): sensor = cr.left + off + yuv/zoom  (yuv in continuous/edge coords) -> invert, then -0.5 for OpenCV
    zoom = W / 4032; offy = (3024 - 4032 / (W / H)) / 2
    u_cts = (Xs - 0) * zoom - 0.5; v_cts = (Ys - 0 - offy) * zoom - 0.5
    uv, _ = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, D)
    print("K=\n", np.round(K, 3), "\ndist(OpenCV order)=", D)
    print("max |cv2.projectPoints(K_yuv, dist) - android model mapped via ITS undo_zoom| =", np.abs(uv.reshape(-1, 2) - np.column_stack([u_cts, v_cts])).max(), "px")
