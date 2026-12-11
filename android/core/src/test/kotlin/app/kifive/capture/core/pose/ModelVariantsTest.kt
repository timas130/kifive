package app.kifive.capture.core.pose

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ModelVariantsTest {
    private fun meta(id: String, precision: String = "fp32", base: String? = null) = ModelMeta.fromJson(
        mapOf(
            "id" to id, "num_kpts" to 133, "precision" to precision, "base_id" to base,
            "pose" to mapOf("input_w" to 192, "input_h" to 256),
        ),
    )

    @Test
    fun socTable() {
        assertEquals(68, HtpSoc.arch("SM8350"))
        assertEquals(75, HtpSoc.arch("sm8650"))
        assertNull(HtpSoc.arch("unknown"))
        assertTrue(HtpSoc.needsQuantized("SM8350"))  // 888, v68
        assertTrue(HtpSoc.needsQuantized("SM7325"))  // 778G, v68
        assertTrue(HtpSoc.needsQuantized("SM7750"))  // 7 Gen 4, v73 without fp16
        assertFalse(HtpSoc.needsQuantized("SM8550"))
        assertFalse(HtpSoc.needsQuantized("unknown"))
    }

    @Test
    fun variantChoice() {
        val all = listOf(meta("rtmw-m-256"), meta("rtmw-m-256-a16w8", "a16w8", "rtmw-m-256"), meta("rtmw-l-256"))
        assertEquals("rtmw-m-256-a16w8", ModelVariants.quantizedOf("rtmw-m-256", all))
        assertNull(ModelVariants.quantizedOf("rtmw-l-256", all))
        assertNull(ModelVariants.quantizedOf("rtmw-m-256-a16w8", all)) // already a variant
        assertEquals("rtmw-m-256-a16w8", ModelVariants.choose("rtmw-m-256", all, wantQuantized = true))
        assertEquals("rtmw-m-256", ModelVariants.choose("rtmw-m-256", all, wantQuantized = false))
        assertEquals("rtmw-l-256", ModelVariants.choose("rtmw-l-256", all, wantQuantized = true))
        // a variant found by id alone (no base_id in its meta.json)
        assertEquals("x-a16w8", ModelVariants.quantizedOf("x", listOf(meta("x-a16w8", "a16w8"))))
    }

    private class Runner(val name: String, val npu: Boolean) : AutoCloseable {
        var closed = false
        override fun close() {
            closed = true
        }
    }

    @Test
    fun quantizedFallbackWhenFp32FailsOnTheNpu() {
        // fp32 runs on the NPU: the variant is never loaded
        val fp32Npu = Runner("fp32", npu = true)
        var loadedQuant = false
        assertSame(fp32Npu, ModelVariants.withQuantizedFallback({ fp32Npu }, { it.npu }, { loadedQuant = true; null }))
        assertFalse(loadedQuant)

        // fp32 fell back to the CPU, the a16w8 variant compiles on the NPU: the variant wins
        val fp32Cpu = Runner("fp32", npu = false)
        val quant = Runner("a16w8", npu = true)
        assertSame(quant, ModelVariants.withQuantizedFallback({ fp32Cpu }, { it.npu }, { quant }))
        assertTrue(fp32Cpu.closed)

        // the variant also misses the NPU: keep the fp32 CPU runner, close the variant
        val fp32Cpu2 = Runner("fp32", npu = false)
        val quantCpu = Runner("a16w8", npu = false)
        assertSame(fp32Cpu2, ModelVariants.withQuantizedFallback({ fp32Cpu2 }, { it.npu }, { quantCpu }))
        assertTrue(quantCpu.closed)
        assertFalse(fp32Cpu2.closed)

        // no variant / the variant fails to load: the fp32 result stands
        val fp32Cpu3 = Runner("fp32", npu = false)
        assertSame(fp32Cpu3, ModelVariants.withQuantizedFallback({ fp32Cpu3 }, { it.npu }, { throw IllegalStateException("download failed") }))

        // QNN only (no CPU fallback): fp32 throws, the variant rescues it; otherwise the fp32 error
        val q2 = Runner("a16w8", npu = true)
        assertSame(q2, ModelVariants.withQuantizedFallback<Runner>({ throw IllegalStateException("MEM_ALLOC") }, { it.npu }, { q2 }))
        val e = assertThrows(IllegalStateException::class.java) {
            ModelVariants.withQuantizedFallback<Runner>({ throw IllegalStateException("MEM_ALLOC") }, { it.npu }, { null })
        }
        assertEquals("MEM_ALLOC", e.message)
    }
}
