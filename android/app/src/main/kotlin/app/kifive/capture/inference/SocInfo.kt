package app.kifive.capture.inference

import android.os.Build
import app.kifive.capture.core.pose.HtpSoc

/**
 * Snapdragon SoC facts for model selection (docs/research/ort-qnn-android.md 4.5, table in
 * [HtpSoc]): fp32 graphs run as fp16 on the HTP; SoCs without fp16 on the HTP (v68: Snapdragon
 * 888 / 778G, and the Snapdragon 7 Gen 4) cannot compile fp32 RTMW and need a QDQ (a16w8) model.
 */
object SocInfo {
    /** `Build.SOC_MODEL`, e.g. "SM8650" (API 31+); "unknown" when the vendor left `ro.soc.model` empty. */
    val socModel: String get() = Build.SOC_MODEL

    val socManufacturer: String get() = Build.SOC_MANUFACTURER

    /** True on Qualcomm SoCs ("QTI" on Android 12+). */
    val isQualcomm: Boolean
        get() = socManufacturer.equals("QTI", ignoreCase = true) || socManufacturer.equals("Qualcomm", ignoreCase = true)

    /**
     * False only for a SoC known to be from another vendor; an empty / "unknown" `ro.soc.*` leaves
     * the decision to the QNN EP's NPU device enumeration.
     */
    val mayHaveQnnNpu: Boolean
        get() = isQualcomm || socManufacturer.isBlank() || socManufacturer.equals(Build.UNKNOWN, ignoreCase = true)

    /** Hexagon HTP architecture version (68, 69, 73, ...) or null when unknown. */
    fun htpArch(soc: String = socModel): Int? = HtpSoc.arch(soc)

    /** True when fp32 graphs cannot be compiled for the NPU (no fp16 on the HTP). */
    fun needsQuantizedModel(soc: String = socModel): Boolean = HtpSoc.needsQuantized(soc)

    fun describe(): String {
        val a = htpArch()
        return if (a != null) "$socModel (HTP v$a)" else "$socModel ($socManufacturer)"
    }
}
