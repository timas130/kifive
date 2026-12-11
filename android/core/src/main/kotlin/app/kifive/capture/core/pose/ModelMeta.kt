package app.kifive.capture.core.pose

import app.kifive.capture.core.json.Json
import app.kifive.capture.core.json.double
import app.kifive.capture.core.json.doubles
import app.kifive.capture.core.json.int
import app.kifive.capture.core.json.long
import app.kifive.capture.core.json.obj
import app.kifive.capture.core.json.str

/**
 * A model catalogue entry, `meta.json` (SPEC 5.2). Everything model specific (input size,
 * mean/std, colour order, layout) comes from here, so the phone code is generic over top-down
 * SimCC models.
 */
data class ModelMeta(
    val id: String,
    val name: String,
    val layoutId: Int,
    val numKpts: Int,
    val pose: PoseMeta,
    val det: DetMeta?,
    /** "fp32" (default) or "a16w8" (QDQ model for HTP v68). */
    val precision: String,
    /** The fp32 model a quantized variant was made from. */
    val baseId: String?,
    /** The parsed JSON object (unknown keys preserved). */
    val raw: Map<String, Any?>,
) {
    val isQuantized: Boolean get() = precision != "fp32"

    data class PoseMeta(
        val file: String,
        val sha256: String?,
        val size: Long?,
        val inputW: Int,
        val inputH: Int,
        val simccSplitRatio: Double,
        val mean: DoubleArray,
        val std: DoubleArray,
        val rgb: Boolean,
        val bboxPadding: Double,
    )

    data class DetMeta(
        val file: String,
        val sha256: String?,
        val size: Long?,
        val type: String,
        val inputW: Int,
        val inputH: Int,
        val rgb: Boolean,
        val padValue: Double,
        val scoreThreshold: Double,
        val personLabel: Long,
    )

    companion object {
        val IMAGENET_MEAN = doubleArrayOf(123.675, 116.28, 103.53)
        val IMAGENET_STD = doubleArrayOf(58.395, 57.12, 57.375)

        /** Parse `meta.json` text; throws [IllegalArgumentException] when required keys are missing. */
        fun parse(text: String): ModelMeta {
            val m = Json.parseObjectOrNull(text) ?: throw IllegalArgumentException("meta.json is not a JSON object")
            return fromJson(m)
        }

        fun fromJson(m: Map<String, Any?>): ModelMeta {
            val id = m.str("id") ?: throw IllegalArgumentException("meta.json: missing id")
            val p = m.obj("pose") ?: throw IllegalArgumentException("meta.json: missing pose")
            val pose = PoseMeta(
                file = p.str("file") ?: "pose.onnx",
                sha256 = p.str("sha256"),
                size = p.long("size"),
                inputW = p.int("input_w") ?: throw IllegalArgumentException("meta.json: missing pose.input_w"),
                inputH = p.int("input_h") ?: throw IllegalArgumentException("meta.json: missing pose.input_h"),
                simccSplitRatio = p.double("simcc_split_ratio") ?: 2.0,
                mean = p.doubles("mean")?.takeIf { it.size == 3 } ?: IMAGENET_MEAN,
                std = p.doubles("std")?.takeIf { it.size == 3 } ?: IMAGENET_STD,
                rgb = (p.str("color") ?: "RGB").uppercase() == "RGB",
                bboxPadding = p.double("bbox_padding") ?: 1.25,
            )
            val d = m.obj("det")
            val det = d?.let {
                DetMeta(
                    file = it.str("file") ?: "det.onnx",
                    sha256 = it.str("sha256"),
                    size = it.long("size"),
                    type = it.str("type") ?: "yolox_end2end",
                    inputW = it.int("input_w") ?: 416,
                    inputH = it.int("input_h") ?: 416,
                    rgb = (it.str("color") ?: "BGR").uppercase() == "RGB",
                    padValue = it.double("pad_value") ?: 114.0,
                    scoreThreshold = it.double("score_threshold") ?: 0.3,
                    personLabel = it.long("person_label") ?: 0L,
                )
            }
            val layoutId = m.int("layout_id") ?: 1
            return ModelMeta(
                id = id,
                name = m.str("name") ?: id,
                layoutId = layoutId,
                numKpts = m.int("num_kpts") ?: throw IllegalArgumentException("meta.json: missing num_kpts"),
                pose = pose,
                det = det,
                precision = m.str("precision") ?: "fp32",
                baseId = m.str("base_id"),
                raw = m,
            )
        }

        /** `(base_id, precision)` of a model id (`rtmw-m-256-a16w8` -> `rtmw-m-256`, `a16w8`). */
        fun splitVariantId(modelId: String): Pair<String, String> {
            for (p in listOf("a16w8")) {
                val suffix = "-$p"
                if (modelId.endsWith(suffix) && modelId.length > suffix.length) return modelId.dropLast(suffix.length) to p
            }
            return modelId to "fp32"
        }
    }
}
