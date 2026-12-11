package app.kifive.capture.core.pose

/**
 * Snapdragon HTP facts for model selection (docs/research/ort-qnn-android.md 4.5): fp32 graphs
 * run as fp16 on the HTP, so SoCs without fp16 on the HTP (v68: Snapdragon 888 / 778G; the v73
 * Snapdragon 7 Gen 4) cannot compile fp32 RTMW and need a QDQ (a16w8) model.
 */
object HtpSoc {
    private val ARCH = mapOf(
        "SM8350" to 68, "SM7325" to 68, "SM8325" to 68, "SC8280X" to 68,
        "SM8450" to 69, "SM8475" to 69,
        "SM8550" to 73, "SM8635" to 73, "SM7675" to 73, "SM7750" to 73, "SC8380XP" to 73,
        "SM8650" to 75,
        "SM8750" to 79,
        "SM8850" to 81, "SC8480XP" to 81, "SC8440XP" to 81,
    )

    /** HTP without fp16 beyond the v68 parts: Snapdragon 7 Gen 4 (AI Hub: no fp16). */
    private val NO_FP16 = setOf("SM7750")

    /** Hexagon HTP architecture (68, 69, 73, ...) of a `Build.SOC_MODEL`, or null when unknown. */
    fun arch(soc: String): Int? = ARCH[soc.uppercase()]

    /** True when fp32 graphs cannot be compiled for this SoC's HTP (no fp16 support). */
    fun needsQuantized(soc: String): Boolean = arch(soc) == 68 || soc.uppercase() in NO_FP16
}

/** Choice between a model and its quantized (`<id>-a16w8`) variant (SPEC 5.2 variant ids). */
object ModelVariants {
    /** The id of a quantized variant of fp32 model [requested] among [available], or null. */
    fun quantizedOf(requested: String, available: List<ModelMeta>): String? {
        val (base, precision) = ModelMeta.splitVariantId(requested)
        if (precision != "fp32") return null
        return available.firstOrNull { it.isQuantized && (it.baseId == base || ModelMeta.splitVariantId(it.id).first == base) }?.id
    }

    /** The id to load for [requested]: its quantized variant when [wantQuantized] and one exists, else [requested]. */
    fun choose(requested: String, available: List<ModelMeta>, wantQuantized: Boolean): String =
        if (wantQuantized) quantizedOf(requested, available) ?: requested else requested

    /**
     * Load a model, falling back to its quantized variant when the fp32 model does not run on
     * the NPU: [load] creates the fp32 runner (it may throw, or fall back to the CPU itself),
     * [onNpu] tells whether a runner runs on the NPU, [loadQuantized] creates the quantized
     * variant's runner (null = no variant). The variant is kept only if it runs on the NPU;
     * otherwise the fp32 result stands (its CPU runner, or its exception).
     */
    fun <R : AutoCloseable> withQuantizedFallback(load: () -> R, onNpu: (R) -> Boolean, loadQuantized: () -> R?): R {
        var error: Throwable? = null
        val first = try {
            load()
        } catch (e: Exception) {
            error = e
            null
        }
        if (first != null && onNpu(first)) return first
        val q = try {
            loadQuantized()
        } catch (_: Exception) {
            null
        }
        if (q != null && onNpu(q)) {
            first?.close()
            return q
        }
        q?.close()
        return first ?: throw error!!
    }
}
