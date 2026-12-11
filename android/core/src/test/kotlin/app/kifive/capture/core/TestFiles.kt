package app.kifive.capture.core

import app.kifive.capture.core.json.Json
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Access to the shared golden files in `protocol/testvectors` (path passed by Gradle). */
object TestFiles {
    val root: File by lazy {
        val p = System.getProperty("kifive.testvectors")
            ?: error("system property kifive.testvectors not set (run the tests through Gradle)")
        File(p).also { require(it.isDirectory) { "test vector dir not found: $it" } }
    }

    val pose2dDir: File get() = File(root, "pose2d")

    fun bytes(rel: String): ByteArray = File(root, rel).readBytes()

    @Suppress("UNCHECKED_CAST")
    fun json(rel: String): Map<String, Any?> = Json.parse(File(root, rel).readText()) as Map<String, Any?>

    fun floats(rel: String): FloatArray {
        val b = ByteBuffer.wrap(bytes(rel)).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(b.remaining() / 4) { b.float }
    }
}

// ---- small accessors for parsed JSON ------------------------------------------------------

@Suppress("UNCHECKED_CAST")
fun Any?.m(): Map<String, Any?> = this as Map<String, Any?>

@Suppress("UNCHECKED_CAST")
fun Any?.l(): List<Any?> = this as List<Any?>

fun Any?.d(): Double = (this as Number).toDouble()

fun Any?.i(): Int = (this as Number).toInt()

fun Any?.dArr(): DoubleArray = l().map { it.d() }.toDoubleArray()

/** 2x3 nested list -> Array of rows. */
fun Any?.rows(): Array<DoubleArray> = l().map { it.dArr() }.toTypedArray()

fun Map<String, Any?>.at(path: String): Any? {
    var cur: Any? = this
    for (k in path.split('.')) cur = (cur as Map<*, *>)[k]
    return cur
}
