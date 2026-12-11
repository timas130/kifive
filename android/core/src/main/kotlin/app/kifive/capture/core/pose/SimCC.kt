package app.kifive.capture.core.pose

/**
 * SimCC decoding (SPEC 4.7 step 6), identical to `kifive_hub.pose2d.decode_simcc`.
 *
 * Per keypoint and axis: `i = argmax` (first index on ties), `c = value[i]`; if refining and
 * `0 < i < n-1` and `den = l - 2c + r < 0` (`l`, `r` = neighbours, double precision) then
 * `d = clamp(0.5 (l - r) / den, -0.5, 0.5)` (vertex of the parabola through `(-1,l) (0,c)
 * (1,r)`), else `d = 0`; location in model-input pixels `(i + d) / split_ratio`.
 * `conf = 0.5 (max_x + max_y)`; keypoints with `conf <= 0` are invalid: location (-1, -1),
 * conf 0 (as mmpose).
 */
class SimccResult(val numKpts: Int) {
    /** `numKpts x 2` locations (x, y) in model-input pixels. */
    val locs = DoubleArray(2 * numKpts)
    val conf = DoubleArray(numKpts)
    val argmaxX = IntArray(numKpts)
    val argmaxY = IntArray(numKpts)
}

object SimCC {
    /**
     * Decode `simcc_x` (`k x wx`, row-major, batch dim dropped) and `simcc_y` (`k x wy`).
     * Writes into [out] (allocated when null) and returns it.
     */
    fun decode(
        simccX: FloatArray, wx: Int, simccY: FloatArray, wy: Int, k: Int,
        splitRatio: Double = 2.0, refine: Boolean = true, out: SimccResult? = null,
    ): SimccResult {
        require(simccX.size >= k * wx && simccY.size >= k * wy) { "SimCC arrays too small" }
        val r = if (out != null && out.numKpts == k) out else SimccResult(k)
        for (j in 0 until k) {
            val ix = argmax(simccX, j * wx, wx)
            val iy = argmax(simccY, j * wy, wy)
            val mx = simccX[j * wx + ix].toDouble()
            val my = simccY[j * wy + iy].toDouble()
            val px = ix + offset(simccX, j * wx, wx, ix, refine)
            val py = iy + offset(simccY, j * wy, wy, iy, refine)
            val conf = 0.5 * (mx + my)
            r.argmaxX[j] = ix
            r.argmaxY[j] = iy
            if (conf > 0.0) {
                r.locs[2 * j] = px / splitRatio
                r.locs[2 * j + 1] = py / splitRatio
                r.conf[j] = conf
            } else {
                r.locs[2 * j] = -1.0
                r.locs[2 * j + 1] = -1.0
                r.conf[j] = 0.0
            }
        }
        return r
    }

    /** First index of the maximum of `a[off until off+n]` (NaN never wins). */
    fun argmax(a: FloatArray, off: Int, n: Int): Int {
        var best = 0
        var bv = a[off]
        for (i in 1 until n) {
            val v = a[off + i]
            if (v > bv || (bv.isNaN() && !v.isNaN())) {
                bv = v
                best = i
            }
        }
        return best
    }

    private fun offset(a: FloatArray, off: Int, n: Int, i: Int, refine: Boolean): Double {
        if (!refine || n < 3 || i <= 0 || i >= n - 1) return 0.0
        val c = a[off + i].toDouble()
        val l = a[off + i - 1].toDouble()
        val r = a[off + i + 1].toDouble()
        val den = l - 2.0 * c + r
        if (!(den < 0.0)) return 0.0
        val d = 0.5 * (l - r) / den
        return if (d < -0.5) -0.5 else if (d > 0.5) 0.5 else d
    }
}
