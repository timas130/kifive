package app.kifive.capture.core.pose

import app.kifive.capture.core.geometry.Affine2
import app.kifive.capture.core.geometry.Geometry
import app.kifive.capture.core.geometry.PersonBox

/**
 * Raw detector output: `n` rows of `dets` (x1, y1, x2, y2, score in letterbox pixels; mmdeploy
 * pads with all-zero rows) and `labels`. Arrays may be longer than `n` (reused buffers).
 */
class DetectorOutput(val dets: FloatArray, val labels: LongArray, val n: Int) {
    init {
        require(dets.size >= 5 * n && labels.size >= n) { "detector arrays too small" }
    }
}

/** A kept detection: the person box in image coordinates and its row in the detector output. */
data class Candidate(val box: PersonBox, val row: Int)

/** Detector output decoding and box choice (SPEC 4.7 step 4), as `kifive_hub.pose2d`. */
object Detections {

    /**
     * Keep rows with `label == personLabel` and `score >= scoreThreshold` and map them into the
     * image: each box's 4 corners `(x1,y1) (x2,y1) (x2,y2) (x1,y2)` go through [lbInv]; the result
     * is the upright-frame ([uprightDeg]) bounding rectangle of the mapped corners. Order is
     * preserved.
     */
    fun decode(
        out: DetectorOutput, lbInv: Affine2, uprightDeg: Double,
        scoreThreshold: Double = 0.3, personLabel: Long = 0,
    ): List<Candidate> {
        val res = ArrayList<Candidate>()
        val xs = DoubleArray(4)
        val ys = DoubleArray(4)
        for (i in 0 until out.n) {
            val score = out.dets[5 * i + 4].toDouble()
            if (out.labels[i] != personLabel || !(score >= scoreThreshold)) continue
            val x1 = out.dets[5 * i].toDouble()
            val y1 = out.dets[5 * i + 1].toDouble()
            val x2 = out.dets[5 * i + 2].toDouble()
            val y2 = out.dets[5 * i + 3].toDouble()
            val cx = doubleArrayOf(x1, x2, x2, x1)
            val cy = doubleArrayOf(y1, y1, y2, y2)
            for (c in 0 until 4) {
                xs[c] = lbInv.x(cx[c], cy[c])
                ys[c] = lbInv.y(cx[c], cy[c])
            }
            res += Candidate(PersonBox.fromPoints(xs, ys, 4, uprightDeg, 0.0, score, PersonBox.Source.DETECTOR), i)
        }
        return res
    }

    /** Value used to rank candidates: `score * (0.5 + 0.5 * IoU(prev))`, or `score` without a previous box. */
    fun value(c: PersonBox, prevBounds: DoubleArray?): Double =
        if (prevBounds == null) c.score else c.score * (0.5 + 0.5 * Geometry.iou(c.bounds(), prevBounds))

    /** Index (into [candidates]) of the best candidate (first wins ties), or null if empty. */
    fun select(candidates: List<Candidate>, prevBounds: DoubleArray?): Int? {
        var best: Int? = null
        var bestVal = Double.NEGATIVE_INFINITY
        for ((i, c) in candidates.withIndex()) {
            val v = value(c.box, prevBounds)
            if (v > bestVal) {
                best = i
                bestVal = v
            }
        }
        return best
    }
}

/** The keypoint tracker (SPEC 4.7 step 3). */
object Tracker {
    /**
     * The person box for the next frame from this frame's keypoints (`numKpts x 3` x, y, conf),
     * or null: keypoints `0 until min(23, numKpts)` with `conf >= minConf` (at least [minCount]),
     * their upright-frame bounding rectangle with each side pushed out by [expand] x the extent,
     * score = mean conf of the used points. Degenerate boxes (non-finite or < 1 px) are rejected.
     */
    fun trackedBox(
        kpts: DoubleArray, numKpts: Int, uprightDeg: Double,
        minConf: Double = 0.3, minCount: Int = 6, expand: Double = 0.10,
    ): PersonBox? {
        val n = minOf(app.kifive.capture.core.layout.Layouts.TRACK_KPT_COUNT, numKpts)
        val xs = DoubleArray(n)
        val ys = DoubleArray(n)
        var cnt = 0
        var sum = 0.0
        for (i in 0 until n) {
            val c = kpts[3 * i + 2]
            if (c >= minConf) {
                xs[cnt] = kpts[3 * i]
                ys[cnt] = kpts[3 * i + 1]
                sum += c
                cnt++
            }
        }
        if (cnt < minCount) return null
        val box = PersonBox.fromPoints(xs, ys, cnt, uprightDeg, expand, sum / cnt, PersonBox.Source.TRACKER)
        if (!box.w.isFinite() || !box.h.isFinite() || maxOf(box.w, box.h) < 1.0) return null
        return box
    }
}
