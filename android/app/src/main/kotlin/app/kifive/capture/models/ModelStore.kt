package app.kifive.capture.models

import android.content.Context
import android.util.Log
import app.kifive.capture.QuantPref
import app.kifive.capture.core.json.Json
import app.kifive.capture.core.pose.ModelMeta
import app.kifive.capture.inference.SocInfo
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.security.MessageDigest

/**
 * Local model store (SPEC 5.2):
 *
 * * `filesDir/models/<id>/` — models downloaded from the hub (`GET {http_base}/models/index.json`,
 *   then `GET {http_base}/models/<id>/<file>`), sha256-verified while streaming, written to a
 *   `<id>.part` directory and renamed into place, `meta.json` last.
 * * `getExternalFilesDir("models")/<id>/` — models pushed with adb
 *   (`adb push <dir> /sdcard/Android/data/app.kifive.capture/files/models/<id>`), each with its
 *   `meta.json`. They are sha256-verified once (result cached in `.verified`).
 *
 * Blocking I/O: call from a background thread.
 */
class ModelStore(context: Context) {
    val internalRoot: File = File(context.filesDir, "models").apply { mkdirs() }
    val externalRoot: File? = context.getExternalFilesDir("models")?.apply { mkdirs() }

    /** A model directory with a parsed meta.json. */
    data class LocalModel(val meta: ModelMeta, val dir: File, val source: Source) {
        enum class Source(val label: String) { DOWNLOADED("downloaded"), ADB("adb push") }

        val poseFile: File get() = File(dir, meta.pose.file)
        val detFile: File? get() = meta.det?.let { File(dir, it.file) }?.takeIf { it.isFile }

        /** Key for the QNN context cache: sha256 prefix, else size + mtime. */
        val cacheKey: String
            get() = meta.pose.sha256?.take(16)?.lowercase()
                ?: "s${poseFile.length()}t${poseFile.lastModified() / 1000}"
    }

    fun interface Progress {
        fun onProgress(stage: String, done: Long, total: Long)
    }

    /** All complete local models (adb-pushed ones win over downloaded ones with the same id). */
    fun listLocal(): List<LocalModel> {
        val out = LinkedHashMap<String, LocalModel>()
        for ((root, src) in listOf(internalRoot to LocalModel.Source.DOWNLOADED, externalRoot to LocalModel.Source.ADB)) {
            root ?: continue
            root.listFiles()?.filter { it.isDirectory && !it.name.endsWith(".part") }?.sortedBy { it.name }?.forEach { d ->
                val m = readComplete(d, src) ?: return@forEach
                out[m.meta.id] = m
            }
        }
        return out.values.toList()
    }

    fun find(id: String): LocalModel? = listLocal().firstOrNull { it.meta.id == id }

    private fun readComplete(dir: File, src: LocalModel.Source): LocalModel? {
        val mf = File(dir, "meta.json")
        if (!mf.isFile) return null
        val meta = try {
            ModelMeta.parse(mf.readText())
        } catch (e: Exception) {
            Log.w(TAG, "bad meta.json in $dir: ${e.message}")
            return null
        }
        val pose = File(dir, meta.pose.file)
        if (!pose.isFile) return null
        if (meta.pose.size != null && pose.length() != meta.pose.size) return null
        return LocalModel(meta, dir, src)
    }

    /**
     * Verify the sha256 of the model files against meta.json (skipped for files without a
     * recorded hash). The result is cached per (size, mtime) in `.verified`.
     */
    fun verify(m: LocalModel): Boolean {
        val marker = File(m.dir, ".verified")
        val files = listOfNotNull(
            m.meta.pose.sha256?.let { m.poseFile to it },
            m.meta.det?.sha256?.let { h -> m.detFile?.let { it to h } },
        )
        val sig = files.joinToString(";") { (f, _) -> "${f.name}:${f.length()}:${f.lastModified()}" }
        if (marker.isFile && marker.readText() == sig) return true
        for ((f, expected) in files) {
            val got = sha256(f)
            if (!got.equals(expected, ignoreCase = true)) {
                Log.w(TAG, "sha256 mismatch for ${f.path}: $got != $expected")
                return false
            }
        }
        marker.writeText(sig)
        return true
    }

    fun delete(id: String): Boolean {
        val d = File(internalRoot, id)
        return d.isDirectory && d.deleteRecursively()
    }

    // ---------------------------------------------------------------------------------------
    // hub downloads
    // ---------------------------------------------------------------------------------------

    /** `GET {httpBase}/models/index.json` -> the catalogue of models present on the hub. */
    fun fetchIndex(httpBase: String): List<ModelMeta> {
        val text = httpGetText("$httpBase/models/index.json")
        val root = Json.parseObjectOrNull(text) ?: throw IOException("index.json is not a JSON object")
        val list = root["models"] as? List<*> ?: throw IOException("index.json has no models list")
        return list.mapNotNull { m ->
            @Suppress("UNCHECKED_CAST")
            try {
                ModelMeta.fromJson(m as Map<String, Any?>)
            } catch (e: Exception) {
                Log.w(TAG, "skipping bad index entry: ${e.message}")
                null
            }
        }
    }

    /** Download a model from the hub into `filesDir/models/<id>/` (replacing an older copy). */
    fun download(httpBase: String, meta: ModelMeta, progress: Progress? = null): LocalModel {
        val id = meta.id
        require(ID_RE.matches(id)) { "invalid model id $id" }
        val part = File(internalRoot, "$id.part")
        part.deleteRecursively()
        part.mkdirs()
        try {
            val files = listOfNotNull(
                Triple(meta.pose.file, meta.pose.sha256, meta.pose.size),
                meta.det?.let { Triple(it.file, it.sha256, it.size) },
            )
            for ((name, sha, size) in files) {
                require(SAFE_FILE.matches(name)) { "invalid file name $name" }
                val url = "$httpBase/models/${enc(id)}/${enc(name)}"
                downloadFile(url, File(part, name), sha, size, progress)
            }
            // meta.json last (a directory without it is never listed)
            File(part, "meta.json").writeText(Json.stringify(meta.raw))
            val target = File(internalRoot, id)
            target.deleteRecursively()
            if (!part.renameTo(target)) throw IOException("cannot move $part to $target")
            val lm = LocalModel(meta, target, LocalModel.Source.DOWNLOADED)
            verify(lm) // writes the marker (hashes were checked while streaming)
            return lm
        } catch (e: Exception) {
            part.deleteRecursively()
            throw e
        }
    }

    private fun downloadFile(url: String, dest: File, sha256: String?, size: Long?, progress: Progress?) {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            connectTimeout = 5000
            readTimeout = 30000
            useCaches = false
        }
        try {
            if (conn.responseCode != 200) throw IOException("GET $url -> HTTP ${conn.responseCode}")
            val total = conn.contentLengthLong.takeIf { it > 0 } ?: size ?: -1L
            val md = MessageDigest.getInstance("SHA-256")
            var done = 0L
            var lastReport = 0L
            conn.inputStream.use { input ->
                dest.outputStream().use { out ->
                    val buf = ByteArray(1 shl 16)
                    while (true) {
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        md.update(buf, 0, n)
                        done += n
                        if (progress != null && done - lastReport > (1 shl 20)) {
                            lastReport = done
                            progress.onProgress(dest.name, done, total)
                        }
                    }
                }
            }
            progress?.onProgress(dest.name, done, total)
            if (size != null && done != size) throw IOException("${dest.name}: got $done bytes, expected $size")
            val got = md.digest().joinToString("") { "%02x".format(it) }
            if (sha256 != null && !got.equals(sha256, ignoreCase = true)) {
                throw IOException("${dest.name}: sha256 mismatch ($got != $sha256)")
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun httpGetText(url: String): String {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            connectTimeout = 5000
            readTimeout = 10000
            useCaches = false
        }
        try {
            if (conn.responseCode != 200) throw IOException("GET $url -> HTTP ${conn.responseCode}")
            return conn.inputStream.use { it.readBytes().toString(Charsets.UTF_8) }
        } finally {
            conn.disconnect()
        }
    }

    // ---------------------------------------------------------------------------------------
    // variant choice
    // ---------------------------------------------------------------------------------------

    /**
     * The model id to load for a requested id: a quantized `<base>-a16w8` variant (local or on
     * the hub) is preferred on HTP v68 SoCs, where fp32 graphs cannot be compiled (Auto), always
     * (Always), or never (Never). Explicitly requested variants are kept.
     */
    fun chooseVariant(requested: String, hubIndex: List<ModelMeta>, pref: QuantPref, soc: String = SocInfo.socModel): String {
        val (base, precision) = ModelMeta.splitVariantId(requested)
        if (precision != "fp32") return requested
        val wantQuant = when (pref) {
            QuantPref.NEVER -> false
            QuantPref.ALWAYS -> true
            QuantPref.AUTO -> SocInfo.needsQuantizedModel(soc)
        }
        if (!wantQuant) return requested
        val local = listLocal().map { it.meta }
        val candidates = (local + hubIndex).filter { it.isQuantized && (it.baseId == base || ModelMeta.splitVariantId(it.id).first == base) }
        return candidates.firstOrNull()?.id ?: requested
    }

    companion object {
        const val TAG = "kifive.models"
        private val ID_RE = Regex("^[a-z0-9][a-z0-9._-]{0,63}$")
        private val SAFE_FILE = Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

        private fun enc(s: String) = URLEncoder.encode(s, "UTF-8").replace("+", "%20")

        fun sha256(f: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            FileInputStream(f).use { input ->
                val buf = ByteArray(1 shl 16)
                while (true) {
                    val n = input.read(buf)
                    if (n < 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }
    }
}
