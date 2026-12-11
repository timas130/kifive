package app.kifive.capture.core.json

import java.math.BigDecimal

/**
 * Minimal, dependency-free JSON for the KFV1 control messages (SPEC 4.3/4.4/4.6).
 *
 * Values are plain Kotlin objects:
 * `null`, [Boolean], [String], [Long] (integer literals that fit), [Double] (other numbers),
 * [List]`<Any?>` and [Map]`<String, Any?>` (insertion ordered).
 *
 * [stringify] writes compact JSON with **sorted keys and no whitespace**, exactly like the hub's
 * `json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False)`, so packets built
 * from the same object are byte-identical in Python and Kotlin (checked against the golden
 * HELLO vector). Doubles are printed like Python's `repr(float)` (`1.0`, `0.35`, `1e-05`,
 * `1e+16`); non-finite doubles become `null` (they are not valid JSON).
 */
object Json {

    class ParseException(message: String, val position: Int) : RuntimeException("$message at offset $position")

    // ---------------------------------------------------------------------------------------
    // Parsing
    // ---------------------------------------------------------------------------------------

    /** Parse a complete JSON text. Throws [ParseException] on malformed input or trailing data. */
    fun parse(text: String): Any? {
        val p = Parser(text)
        p.skipWs()
        val v = p.value(0)
        p.skipWs()
        if (p.pos != text.length) throw ParseException("trailing characters", p.pos)
        return v
    }

    /** Parse a JSON object; returns null if the text is not valid JSON or not an object. */
    fun parseObjectOrNull(text: String): Map<String, Any?>? = try {
        @Suppress("UNCHECKED_CAST")
        parse(text) as? Map<String, Any?>
    } catch (e: ParseException) {
        null
    }

    private const val MAX_DEPTH = 64

    private class Parser(val s: String) {
        var pos = 0

        fun skipWs() {
            while (pos < s.length) {
                val c = s[pos]
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') pos++ else break
            }
        }

        fun value(depth: Int): Any? {
            if (depth > MAX_DEPTH) throw ParseException("nesting too deep", pos)
            if (pos >= s.length) throw ParseException("unexpected end", pos)
            return when (val c = s[pos]) {
                '{' -> obj(depth)
                '[' -> arr(depth)
                '"' -> str()
                't' -> literal("true", true)
                'f' -> literal("false", false)
                'n' -> literal("null", null)
                else -> if (c == '-' || c in '0'..'9') num() else throw ParseException("unexpected '$c'", pos)
            }
        }

        private fun literal(word: String, v: Any?): Any? {
            if (!s.startsWith(word, pos)) throw ParseException("invalid literal", pos)
            pos += word.length
            return v
        }

        private fun obj(depth: Int): Map<String, Any?> {
            pos++ // {
            val m = LinkedHashMap<String, Any?>()
            skipWs()
            if (pos < s.length && s[pos] == '}') {
                pos++; return m
            }
            while (true) {
                skipWs()
                if (pos >= s.length || s[pos] != '"') throw ParseException("expected key", pos)
                val k = str()
                skipWs()
                if (pos >= s.length || s[pos] != ':') throw ParseException("expected ':'", pos)
                pos++
                skipWs()
                m[k] = value(depth + 1)
                skipWs()
                if (pos >= s.length) throw ParseException("unterminated object", pos)
                when (s[pos]) {
                    ',' -> pos++
                    '}' -> { pos++; return m }
                    else -> throw ParseException("expected ',' or '}'", pos)
                }
            }
        }

        private fun arr(depth: Int): List<Any?> {
            pos++ // [
            val l = ArrayList<Any?>()
            skipWs()
            if (pos < s.length && s[pos] == ']') {
                pos++; return l
            }
            while (true) {
                skipWs()
                l.add(value(depth + 1))
                skipWs()
                if (pos >= s.length) throw ParseException("unterminated array", pos)
                when (s[pos]) {
                    ',' -> pos++
                    ']' -> { pos++; return l }
                    else -> throw ParseException("expected ',' or ']'", pos)
                }
            }
        }

        private fun str(): String {
            pos++ // opening quote
            val sb = StringBuilder()
            while (true) {
                if (pos >= s.length) throw ParseException("unterminated string", pos)
                val c = s[pos++]
                when {
                    c == '"' -> return sb.toString()
                    c == '\\' -> {
                        if (pos >= s.length) throw ParseException("bad escape", pos)
                        when (val e = s[pos++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                if (pos + 4 > s.length) throw ParseException("bad \\u escape", pos)
                                val code = s.substring(pos, pos + 4).toIntOrNull(16)
                                    ?: throw ParseException("bad \\u escape", pos)
                                sb.append(code.toChar())
                                pos += 4
                            }
                            else -> throw ParseException("bad escape '\\$e'", pos - 1)
                        }
                    }
                    c < ' ' -> throw ParseException("control character in string", pos - 1)
                    else -> sb.append(c)
                }
            }
        }

        private fun num(): Any {
            val start = pos
            if (s[pos] == '-') pos++
            if (pos >= s.length) throw ParseException("bad number", start)
            if (s[pos] == '0') {
                pos++
            } else if (s[pos] in '1'..'9') {
                while (pos < s.length && s[pos] in '0'..'9') pos++
            } else throw ParseException("bad number", start)
            var integral = true
            if (pos < s.length && s[pos] == '.') {
                integral = false
                pos++
                val d0 = pos
                while (pos < s.length && s[pos] in '0'..'9') pos++
                if (pos == d0) throw ParseException("bad fraction", start)
            }
            if (pos < s.length && (s[pos] == 'e' || s[pos] == 'E')) {
                integral = false
                pos++
                if (pos < s.length && (s[pos] == '+' || s[pos] == '-')) pos++
                val d0 = pos
                while (pos < s.length && s[pos] in '0'..'9') pos++
                if (pos == d0) throw ParseException("bad exponent", start)
            }
            val t = s.substring(start, pos)
            if (integral) t.toLongOrNull()?.let { return it }
            return t.toDouble()
        }
    }

    // ---------------------------------------------------------------------------------------
    // Writing
    // ---------------------------------------------------------------------------------------

    /** Compact JSON with sorted object keys (Python `sort_keys=True, separators=(",", ":")`). */
    fun stringify(value: Any?): String = StringBuilder().also { write(it, value) }.toString()

    /** UTF-8 bytes of [stringify]. */
    fun toBytes(value: Any?): ByteArray = stringify(value).toByteArray(Charsets.UTF_8)

    private fun write(sb: StringBuilder, v: Any?) {
        when (v) {
            null -> sb.append("null")
            is Boolean -> sb.append(if (v) "true" else "false")
            is String -> writeString(sb, v)
            is Int, is Long, is Short, is Byte -> sb.append((v as Number).toLong())
            is Double -> sb.append(formatDouble(v))
            is Float -> sb.append(formatDouble(v.toDouble()))
            is Number -> sb.append(formatDouble(v.toDouble()))
            is Map<*, *> -> {
                sb.append('{')
                val keys = v.keys.map { it.toString() }.sorted()
                var first = true
                for (k in keys) {
                    if (!first) sb.append(',')
                    first = false
                    writeString(sb, k)
                    sb.append(':')
                    write(sb, v[k])
                }
                sb.append('}')
            }
            is Iterable<*> -> {
                sb.append('[')
                var first = true
                for (e in v) {
                    if (!first) sb.append(',')
                    first = false
                    write(sb, e)
                }
                sb.append(']')
            }
            is DoubleArray -> write(sb, v.asList())
            is FloatArray -> write(sb, v.asList())
            is IntArray -> write(sb, v.asList())
            is LongArray -> write(sb, v.asList())
            is Array<*> -> write(sb, v.asList())
            else -> writeString(sb, v.toString())
        }
    }

    private fun writeString(sb: StringBuilder, s: String) {
        sb.append('"')
        for (c in s) {
            when (c) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                else -> if (c < ' ') sb.append(String.format("\\u%04x", c.code)) else sb.append(c)
            }
        }
        sb.append('"')
    }

    /**
     * Python `repr(float)` formatting: shortest round-trip digits, positional notation for
     * decimal exponents in [-4, 16), otherwise `d.ddde+XX` (two-digit minimum exponent).
     */
    fun formatDouble(d: Double): String {
        if (d.isNaN() || d.isInfinite()) return "null"
        if (d == 0.0) return if (1.0 / d < 0) "-0.0" else "0.0"
        // Java's Double.toString yields the shortest digits that round-trip (JDK 19+, and
        // close enough elsewhere); BigDecimal gives us the digits and the decimal exponent.
        val bd = BigDecimal(d.toString()).stripTrailingZeros()
        val neg = bd.signum() < 0
        val digits = bd.unscaledValue().abs().toString()
        // value = 0.d1d2d3... x 10^(exp10+1)  <=>  d1.d2d3... x 10^exp10
        val exp10 = digits.length - 1 - bd.scale()
        val sb = StringBuilder()
        if (neg) sb.append('-')
        if (exp10 in -4..15) {
            if (exp10 >= 0) {
                if (digits.length <= exp10 + 1) {
                    sb.append(digits)
                    repeat(exp10 + 1 - digits.length) { sb.append('0') }
                    sb.append(".0")
                } else {
                    sb.append(digits, 0, exp10 + 1).append('.').append(digits, exp10 + 1, digits.length)
                }
            } else {
                sb.append("0.")
                repeat(-exp10 - 1) { sb.append('0') }
                sb.append(digits)
            }
        } else {
            sb.append(digits[0])
            if (digits.length > 1) sb.append('.').append(digits, 1, digits.length)
            sb.append('e').append(if (exp10 < 0) '-' else '+')
            val e = kotlin.math.abs(exp10)
            if (e < 10) sb.append('0')
            sb.append(e)
        }
        return sb.toString()
    }
}

// -------------------------------------------------------------------------------------------
// Typed accessors for parsed objects (lenient: wrong types read as null)
// -------------------------------------------------------------------------------------------

/** Nested object at [key], or null. */
@Suppress("UNCHECKED_CAST")
fun Map<String, Any?>.obj(key: String): Map<String, Any?>? = this[key] as? Map<String, Any?>

fun Map<String, Any?>.str(key: String): String? = this[key] as? String

fun Map<String, Any?>.bool(key: String): Boolean? = this[key] as? Boolean

/** Number at [key] as Long (doubles are accepted when integral). */
fun Map<String, Any?>.long(key: String): Long? = when (val v = this[key]) {
    is Long -> v
    is Int -> v.toLong()
    is Double -> if (v.isFinite() && v == Math.floor(v) && kotlin.math.abs(v) < 9.0e18) v.toLong() else null
    else -> null
}

fun Map<String, Any?>.int(key: String): Int? = long(key)?.let {
    if (it in Int.MIN_VALUE..Int.MAX_VALUE) it.toInt() else null
}

fun Map<String, Any?>.double(key: String): Double? = (this[key] as? Number)?.toDouble()

/** List of numbers at [key] as DoubleArray, or null if absent / not all numbers. */
fun Map<String, Any?>.doubles(key: String): DoubleArray? {
    val l = this[key] as? List<*> ?: return null
    val out = DoubleArray(l.size)
    for (i in l.indices) out[i] = (l[i] as? Number)?.toDouble() ?: return null
    return out
}
