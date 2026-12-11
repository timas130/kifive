package app.kifive.capture.inference

import android.os.Build

/**
 * Snapdragon SoC facts for model selection (docs/research/ort-qnn-android.md 4.5).
 * fp32 graphs run as fp16 on HTP v69 and newer; HTP v68 (Snapdragon 888 / 778G) has no fp16
 * unit, fp32 RTMW does not compile there and a QDQ (a16w8) model is needed.
 */
object SocInfo {
    /** `Build.SOC_MODEL`, e.g. "SM8650" (API 31+). */
    val socModel: String get() = Build.SOC_MODEL

    val socManufacturer: String get() = Build.SOC_MANUFACTURER

    /** True on Qualcomm SoCs ("QTI" on Android 12+). */
    val isQualcomm: Boolean
        get() = socManufacturer.equals("QTI", ignoreCase = true) || socManufacturer.equals("Qualcomm", ignoreCase = true)

    private val ARCH = mapOf(
        "SM8350" to 68, "SM7325" to 68, "SM8325" to 68, "SC8280X" to 68,
        "SM8450" to 69, "SM8475" to 69,
        "SM8550" to 73, "SM8635" to 73, "SM7675" to 73, "SC8380XP" to 73,
        "SM8650" to 75,
        "SM8750" to 79,
        "SM8850" to 81, "SC8480XP" to 81, "SC8440XP" to 81,
    )

    /** Hexagon HTP architecture version (68, 69, 73, ...) or null when unknown. */
    fun htpArch(soc: String = socModel): Int? = ARCH[soc.uppercase()]

    /** True when fp32 graphs cannot be compiled for the NPU (HTP v68). */
    fun needsQuantizedModel(soc: String = socModel): Boolean = htpArch(soc) == 68

    fun describe(): String {
        val a = htpArch()
        return if (a != null) "$socModel (HTP v$a)" else "$socModel ($socManufacturer)"
    }
}
