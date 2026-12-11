# ONNX Runtime + QNN (Hexagon HTP) EP on Android from Kotlin: implementation facts for kifive

Research date: 2026-12-11. Tags: **[V]** = VERIFIED (source named), **[U]** = UNVERIFIED (from memory, or inferred, or not tested on a device).
No physical Android device was available. Everything marked "compiled" was produced with the Linux x86_64 `onnxruntime-qnn` 2.9.0 wheel (QAIRT 2.53, HTP backend, offline/AOT prepare), which runs the same QNN EP and HTP graph-prepare code but does NOT execute on an NPU.

Primary sources downloaded and read (local copies are in `/tmp/claude-0/s/436055714718/scratchpad/dl/`):
- Maven Central: `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0` (.pom, .aar, -sources.jar, -javadoc.jar); `com.microsoft.onnxruntime:onnxruntime-android:1.30.0` (.aar, sources) and `1.32.0` (.aar, javap of classes.jar); `com.qualcomm.qti:onnxruntime-android-qnn:2.9.0` (.pom, .aar, sources, javadoc); `com.qualcomm.qti:qnn-runtime:2.42.0` and `2.53.0` (.aar).
- GitHub raw: `microsoft/onnxruntime` tags v1.29.0 / v1.30.0 (`onnxruntime/core/providers/qnn/*`, `core/session/utils.cc`, `core/platform/android/logging/android_log_sink.cc`, session/run config-key headers), `gh-pages` docs (`docs/execution-providers/QNN-ExecutionProvider.md`, `docs/tutorials/mobile/helpers/make-dynamic-shape-fixed.md`, `EP-Context-Design.md`, `Xnnpack-ExecutionProvider.md`, `NNAPI-ExecutionProvider.md`); `onnxruntime/onnxruntime-qnn` (the Qualcomm plugin EP repo: `docs/execution_providers/QNN-ExecutionProvider.md`, `java/**`, `onnxruntime/core/providers/qnn/**`, `soc_table.h`).
- PyPI: `onnxruntime` 1.30.0, `onnx` 1.23.2, `onnxruntime-qnn` 2.9.0 (used to actually compile RTMW), `qai-hub-models` 0.68.0 wheel (perf/numerics YAML for AI Hub numbers).
- onnxruntime.ai and huggingface.co were refused by the proxy; the same docs were read from the `gh-pages` branch on raw.githubusercontent.com instead.

---------------------------------------------------------------------------------------------------

## 0. TL;DR recommendation for kifive

1. **Use the Qualcomm plugin-EP packaging** (current, maintained). The Microsoft `onnxruntime-android-qnn` artifact is frozen at 1.29.0. [V]
   ```kotlin
   // app/build.gradle.kts
   dependencies {
       implementation("com.microsoft.onnxruntime:onnxruntime-android:1.30.0")   // ORT core + Java API
       implementation("com.qualcomm.qti:onnxruntime-android-qnn:2.9.0")         // libonnxruntime_providers_qnn.so + Kotlin helpers
       implementation("com.qualcomm.qti:qnn-runtime:2.53.0")                    // libQnnHtp.so, skels, libQnnSystem.so ...
   }
   android {
       defaultConfig { minSdk = 27 /* plugin AAR manifest minSdk */ ; ndk { abiFilters += "arm64-v8a" } }
       packaging { jniLibs { useLegacyPackaging = true } }   // extract .so to nativeLibraryDir so the DSP can load skels
   }
   ```
   The versions above are exactly the set the plugin 2.9.0 docs say it was validated with. [V]
2. **Fix the batch dimension** (`make_dynamic_shape_fixed` or `setSymbolicDimensionValue("batch", 1)`); without it, every RTMW node silently falls back to CPU. [V] (compiled)
3. With batch fixed, **RTMW-m and RTMW-l (fp32 ONNX, opset 11) map 100% to HTP** as one EPContext node on v69/v73/v75/v79/v81 (8 Gen 1 / 8 Gen 2 / 8 Gen 3 / 8 Elite / 8 Elite Gen 5). The fp32 model **fails on v68 (Snapdragon 888)** and needs a QDQ (a16w8) model, which compiles on v68 too. [V] (compiled)
4. Set `session.disable_cpu_ep_fallback=1` in production, so session creation throws instead of silently running on CPU. [V]
5. Cache the compiled graph: `ep.context_enable=1` + `ep.context_file_path=<filesDir>/rtmw_<soc>_ctx.onnx` + `ep.context_embed_mode=1` on first run, then load the `_ctx.onnx` next time. You can also precompile on the PC (script in section 3.3). [V]
6. Expected NPU latency for RTMPose-m-wholebody 256x192 (the closest model Qualcomm benchmarks) through ORT+QNN: about 3.2 ms (8 Gen 1), 1.8 ms (8 Gen 2 class), 1.3 ms (8 Gen 3), 1.1 ms (8 Elite) in fp16. RTMW-m is about 1.8x the parameters, so plan for roughly 2-6 ms. [V] for RTMPose-m numbers from AI Hub; RTMW scaling is [U].

---------------------------------------------------------------------------------------------------

## 1. Packaging: Gradle, native libs, minSdk

### 1.1 Two distributions exist (pick ONE; both ship `ai.onnxruntime.*` classes/`libonnxruntime.so`)

| | A. Plugin EP (recommended) | B. Built-in EP (legacy) |
|---|---|---|
| Artifacts | `com.microsoft.onnxruntime:onnxruntime-android:<ORT>` + `com.qualcomm.qti:onnxruntime-android-qnn:2.9.0` + `com.qualcomm.qti:qnn-runtime:2.53.0` | `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0` (transitively pulls `com.qualcomm.qti:qnn-runtime:2.42.0`) |
| Latest | plugin 2.9.0 (released 2026-12-10; versions 2.3.0..2.9.0 on Maven) [V maven-metadata] | 1.29.0 is the last version (1.20.0-rc1..1.29.0) [V maven-metadata] |
| ORT core version | validated with onnxruntime-android 1.30.0; docs say plugin works with ORT >= 1.24.1 [V plugin docs]; 1.32.0 untested [U] | 1.29.0 (ORT core and QNN EP statically linked into `libonnxruntime.so`) |
| POM deps | **none**: you must add ORT and qnn-runtime yourself [V .pom] | `qnn-runtime:2.42.0` [V .pom] |
| How to enable | `env.registerExecutionProviderLibrary(...)` + `SessionOptions.addExecutionProvider(List<OrtEpDevice>, Map)` | `SessionOptions.addQnn(Map<String,String>)` |
| AAR minSdk | 27 (`AndroidManifest.xml` of plugin AAR; test-app comment: "QNN EP requires Android 8.1+ (API 27) for the HTP backend") [V] | 24 [V AAR manifest] |
| ABIs | arm64-v8a only | arm64-v8a only |

The plugin repo is `github.com/onnxruntime/onnxruntime-qnn` (maintained by Qualcomm; plugin versions 2.x since 2026-03-31). Its docs' Maven section reads, verbatim: "Group ID / Artifact ID: `com.qualcomm.qti:onnxruntime-android-qnn` ... validated against ... `com.microsoft.onnxruntime:onnxruntime-android` `1.30.0`, `com.qualcomm.qti:qnn-runtime` `2.53.0` ... QNN EP v2.9.0 was built and tested with QAIRT SDK 2.53.0; the public Android Maven runtime artifact is versioned `2.53.0`." [V `docs/execution_providers/QNN-ExecutionProvider.md` lines 83-91]

Note that the Maven group of the plugin (`com.qualcomm.qti`) differs from the legacy one (`com.microsoft.onnxruntime`), but the artifact name is the same (`onnxruntime-android-qnn`). Gradle resolves them as different modules, so do not depend on both. [V coordinates]; duplicate-class conflict if both are present [U, but both AARs' contents make this certain: legacy AAR has `classes.jar` with `ai.onnxruntime.*` + `libonnxruntime.so`].

### 1.2 What is inside each AAR [V, unzipped]

- `com.qualcomm.qti:onnxruntime-android-qnn:2.9.0`: `jni/arm64-v8a/libonnxruntime_providers_qnn.so` (4.9 MB; NEEDED only liblog, libm, libdl, libc) + `classes.jar` with package `ai.onnxruntime.qnnpluginep`. The -sources.jar is empty ("prebuilt AAR; no Java source available"); `javap` of `QnnPluginEpLibraryKt` gives:
  - `fun getLibraryPath(): String` returns `"libonnxruntime_providers_qnn.so"` (relative)
  - `fun getEpName(): String` returns `"QNNExecutionProvider"`
  - `fun getEpNames(): List<String>`
  [V javap + `java/src/main/qnnpluginep/.../QnnPluginEpLibrary.kt`]
- `com.microsoft.onnxruntime:onnxruntime-android:1.30.0` / `1.32.0`: `libonnxruntime.so` + `libonnxruntime4j_jni.so` for arm64-v8a, armeabi-v7a, x86, x86_64; minSdk 24; XNNPACK and NNAPI EPs compiled in (strings `XnnpackExecutionProvider`, `NnapiExecutionProvider` present). Use `abiFilters += "arm64-v8a"`. [V]
- `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0`: arm64-v8a `libonnxruntime.so` (QNN EP linked in, no separate providers .so) + `libonnxruntime4j_jni.so`. XNNPACK/NNAPI strings also present. [V]
- `com.qualcomm.qti:qnn-runtime` (license in POM: "Qualcomm AI Hub Model License"; AAR minSdk 21). No `libQnnCpu.so` in either version, so `backend_type=cpu` is not available on Android from Maven. [V]

| file (arm64-v8a) | 2.42.0 bytes | 2.53.0 bytes | needed for kifive? |
|---|---:|---:|---|
| libQnnHtp.so | 2,642,248 | 5,124,472 | yes (backend) |
| libQnnSystem.so | 2,689,368 | 4,319,464 | yes (context binary loading) [U that it is strictly required, keep it] |
| libQnnHtpPrepare.so | 83,686,128 | 91,626,448 | only for on-device graph finalization (compiling a plain ONNX on the phone). Not needed when you only load precompiled `_ctx.onnx` [U] |
| libQnnHtpV68Skel.so / Stub | 9.1 MB / 0.6 MB | 13.9 MB / 0.8 MB | SD 888/778G (v68) |
| libQnnHtpV69Skel.so / Stub | 10.3 / 0.6 | 14.0 / 0.8 | 8 Gen 1, 8+ Gen 1 |
| libQnnHtpV73Skel.so / Stub | 16.3 / 0.6 | 20.9 / 0.8 | 8 Gen 2, 8s Gen 3, 7+ Gen 3 |
| libQnnHtpV75Skel.so / Stub | 16.3 / 0.6 | 20.8 / 0.8 | 8 Gen 3 |
| libQnnHtpV79Skel.so / Stub | 16.1 / 0.6 | 20.7 / 0.8 | 8 Elite |
| libQnnHtpV81Skel.so / Stub | 17.1 / 0.7 | 21.9 / 0.8 | 8 Elite Gen 5 |
| libQnnHtpV85Skel.so / Stub | - | 21.8 / 0.9 | 8 Elite Gen 6 family (plugin docs: htp_arch 85 "Linux only") |
| libQnnDsp.so, libQnnDspV66Skel/Stub | 1.5 + 2.4 + 0.3 | 1.8 + 2.5 + 0.3 | no (old DSP backend) |
| libQnnGpu.so | 6.4 MB | 14.7 MB | no (unless you want the QNN GPU backend) |

Total 2.53.0 is about 260 MB uncompressed. Suggested trimming (standard AGP 8 DSL; effect on QNN not tested [U]):
```kotlin
android { packaging { jniLibs {
    useLegacyPackaging = true
    excludes += setOf("**/libQnnDsp*.so", "**/libQnnGpu.so")
    // only if you ship precompiled _ctx.onnx and never compile on-device [U]:
    // excludes += "**/libQnnHtpPrepare.so"
} } }
```

### 1.3 Native-lib extraction and how the DSP finds the skel library

- The Stub libs run on the CPU and the Skel libs (`libQnnHtpV**Skel.so`) are loaded by the cDSP through FastRPC, which searches the `;`-separated directories in the env var `ADSP_LIBRARY_PATH`. The DSP cannot read a .so inside the APK, so the libs must be extracted: `packaging.jniLibs.useLegacyPackaging = true` (equivalent to manifest `android:extractNativeLibs="true"`). The official plugin test app uses exactly `packagingOptions { jniLibs { useLegacyPackaging = true } }`. [V `java/src/test/android/app/build.gradle`]; DSP-cannot-read-APK reasoning [U]
- Built-in 1.29 (`qnn_backend_manager.cc`, `#if defined(__aarch64__) && defined(__linux__)`): once per process, if `ADSP_LIBRARY_PATH` is unset, sets it to `Env::Default().GetRuntimePath()` = directory of `libonnxruntime.so` from `dladdr`, i.e. the app's `nativeLibraryDir` when libs are extracted. [V v1.29.0 source]
- Plugin 2.9.0 (same file in onnxruntime-qnn): once per process, if `ADSP_LIBRARY_PATH` is already set it is kept (WARNING "Using existing ADSP_LIBRARY_PATH setting of ..., which may cause the HTP backend to fail."); otherwise it is set to `parent_path(backend_path)` **if `backend_path` is absolute**, else to `OrtGetRuntimePath()`, which **returns "" on non-Windows** (`ort_api.cc`). With the defaults (`backend_type=htp` -> relative `libQnnHtp.so`) the plugin therefore sets `ADSP_LIBRARY_PATH=""`. [V source] The official Kotlin test still uses `backend_type=htp`, so this may work through FastRPC's own default search [U]. To be safe, do one of:
  ```kotlin
  // (a) absolute backend_path (plugin then sets ADSP_LIBRARY_PATH = nativeLibraryDir)
  val opts = mapOf("backend_path" to "${context.applicationInfo.nativeLibraryDir}/libQnnHtp.so")
  // (b) or set it yourself before the first session (plugin keeps an existing value)
  android.system.Os.setenv("ADSP_LIBRARY_PATH",
      "${context.applicationInfo.nativeLibraryDir};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp", true)
  ```
  (a) and the ordering logic are [V source]; the vendor directory list in (b) is the conventional QNN-docs value [U].
- Relative EP library path: `registerExecutionProviderLibrary(name, "libonnxruntime_providers_qnn.so")` is resolved by ORT as `GetRuntimePath() / path` (ORT 1.30 `core/session/utils.cc` `LoadPluginOrProviderBridge`: "If the library_path is absolute, use it as-is. Otherwise ... combining it with the OnnxRuntime location."). With extracted libs this is `nativeLibraryDir`. [V] Passing `nativeLibraryDir + "/libonnxruntime_providers_qnn.so"` is the defensive option.
- Manifest (from the official plugin test app `AndroidManifestQnn.xml`, inside `<application>`): [V]
  ```xml
  <uses-native-library android:name="libcdsprpc.so" android:required="false" />
  ```
  Needed on Android 12+ (targetSdk 31+) for an app to be allowed to `dlopen` the vendor public library `libcdsprpc.so` (FastRPC) [U for the exact rule; V that the official app declares it]. Required for `enable_htp_shared_memory_allocator` and very likely for HTP in general. Include it.

### 1.4 Telemetry side effect of onnxruntime-android (1.29/1.30/1.32) [V AAR manifests]

The ORT AAR manifests merge in `INTERNET` + `ACCESS_NETWORK_STATE` permissions and a `<provider android:name="ai.onnxruntime.TelemetryInitializer" android:authorities="${applicationId}.onnxruntime_telemetry_initializer" android:initOrder="100" .../>` that loads ORT at app start. `OrtEnvironment.setTelemetry(boolean)` exists. To drop the provider, use the standard manifest-merger removal [U, standard Android]:
```xml
<provider android:name="ai.onnxruntime.TelemetryInitializer"
          android:authorities="${applicationId}.onnxruntime_telemetry_initializer"
          tools:node="remove" />
```
kifive needs INTERNET anyway (UDP), so do not remove the permissions.

---------------------------------------------------------------------------------------------------

## 2. Enabling the QNN EP from Kotlin

### 2.1 Plugin path (A): exact pattern from the official test `SimpleTest.kt` [V]

```kotlin
import ai.onnxruntime.*
import ai.onnxruntime.OrtSession.SessionOptions
import ai.onnxruntime.qnnpluginep.getEpName as qnnEpName
import ai.onnxruntime.qnnpluginep.getLibraryPath as qnnLibPath

object Ort {
    val env: OrtEnvironment = OrtEnvironment.getEnvironment(OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING, "kifive")
    private var qnnRegistered = false
    @Synchronized fun ensureQnn() {
        if (!qnnRegistered) {                      // registering twice throws "already registered"
            env.registerExecutionProviderLibrary("QNNExecutionProvider", qnnLibPath())
            qnnRegistered = true
        }
    }
}

fun buildQnnOptions(ctx: android.content.Context, cachePath: String): SessionOptions {
    Ort.ensureQnn()
    val devices = Ort.env.epDevices.filter {
        it.epName == qnnEpName() && it.device.type == OrtHardwareDevice.OrtHardwareDeviceType.NPU
    }
    require(devices.isNotEmpty()) { "No QNN NPU device (ro.soc.manufacturer=${android.os.Build.SOC_MANUFACTURER})" }
    val so = SessionOptions()
    so.addExecutionProvider(devices, mapOf(
        "backend_path" to "${ctx.applicationInfo.nativeLibraryDir}/libQnnHtp.so",  // or "backend_type" to "htp" (never both)
        "htp_performance_mode" to "sustained_high_performance",                     // see 2.3
        "htp_graph_finalization_optimization_mode" to "3",
    ))
    so.addConfigEntry("session.disable_cpu_ep_fallback", "1")
    so.setIntraOpNumThreads(1)
    so.addConfigEntry("session.intra_op.allow_spinning", "0")
    return so
}
```
- `OrtEnvironment` is a process singleton: `getEnvironment(level, name)` only applies `level`/`name` when the instance does not exist yet (`if (INSTANCE == null)`), so the first caller wins. Use `SessionOptions.setSessionLogLevel(...)` for per-session verbosity. [V `OrtEnvironment.java`]
- `OrtEnvironment.getEpDevices(): List<OrtEpDevice>`; `OrtEpDevice.getEpName()/getEpVendor()/getEpMetadata()/getEpOptions()/getDevice()`; `OrtHardwareDevice.getType()` returns `OrtHardwareDeviceType {CPU(0), GPU(1), NPU(2)}`, plus `getVendorId()`, `getDeviceId()`, `getMetadata()`, `getVendor()`. [V 1.29/1.30 sources]
- Device discovery (plugin `qnn_provider_factory.cc`): it claims ORT-enumerated NPU/GPU hardware devices with Qualcomm's vendor id; if no NPU was enumerated it synthesizes one when `GetSocId() != 0` or `HasFastRpcCdspDevice()`, using `ro.soc.manufacturer` "QTI"/"Qualcomm" (Android 12+ property). The official test asserts that `Build.SOC_MANUFACTURER == "QTI"` implies at least one device. [V]
- The plugin stores provider options as session config entries `ep.qnnexecutionprovider.<key>` (seen in the ORT session-options trace). [V compile log]
- `env.unregisterExecutionProviderLibrary(name)` exists; call it only after all sessions using it are closed. [V]

### 2.2 Built-in path (B), onnxruntime-android-qnn 1.29.0 [V `OrtSession.java` 1.29.0 sources]

```kotlin
val so = SessionOptions()
so.addQnn(mapOf(
    "backend_path" to "libQnnHtp.so",                 // default is libQnnHtp.so already
    "htp_performance_mode" to "sustained_high_performance",
    "htp_graph_finalization_optimization_mode" to "3",
))
so.addConfigEntry("session.disable_cpu_ep_fallback", "1")
```
`public void addQnn(Map<String, String> providerOptions) throws OrtException` internally calls `addExecutionProvider("QNN", providerOptions)` after `OnnxRuntime.extractQNN()` (a no-op on Android). `OrtProvider.QNN.getName()` is `"QNNExecutionProvider"`. `OrtEnvironment.getAvailableProviders()` returns an `EnumSet<OrtProvider>` you can check for `OrtProvider.QNN`. [V]
Differences to keep in mind in 1.29: `htp_arch` accepts only 0/68/69/73/75/81 (no 79: on 8 Elite set `soc_model` only); `qnn_context_priority` accepts only low/normal/normal_high/high; `enable_htp_fp16_precision` defaults to `"1"`. [V v1.29.0 `qnn_execution_provider.cc`]

### 2.3 Provider options (string -> string). Union of 1.29 built-in and 2.9.0 plugin [V sources + plugin docs]

| key | values | notes |
|---|---|---|
| `backend_type` | `htp` (default), `gpu`, `cpu`, `saver`, `ir` | Mutually exclusive with `backend_path` (plugin throws "Only one of 'backend_type' and 'backend_path' should be set."). |
| `backend_path` | e.g. `libQnnHtp.so` or an absolute path | Absolute path also fixes `ADSP_LIBRARY_PATH` in the plugin (1.3). |
| `htp_performance_mode` | `burst`, `balanced`, `default`, `high_performance`, `high_power_saver`, `low_balanced`, `low_power_saver`, `power_saver`, `extreme_power_saver`, `sustained_high_performance` | `burst` also sets RPC polling (9999). For continuous 30-60 fps capture prefer `sustained_high_performance` or `high_performance` (thermals) [U advice]. |
| `htp_graph_finalization_optimization_mode` | `"0"` default, `"1"` faster prepare/less optimal, `"2"`, `"3"` longest prepare/most optimal | Only matters when compiling (first run or offline). Use `"3"` with caching. |
| `profiling_level` | `off` (default), `basic`, `detailed`, `optrace` (QAIRT >= 2.39) | Plus `profiling_file_path` = CSV path. (The key is `profiling_level`, not `profiling`.) |
| `rpc_control_latency` | microseconds as string, default `"0"` (unset) | |
| `vtcm_mb` | MB as string, default `"0"` (unset) | Must be > 0 to take effect. |
| `soc_model` | numeric id, e.g. `"57"`; plugin also accepts names like `"SM8750"` and comma lists (multi-SoC FCB) | Needed for offline compile; on-device it is auto-detected [U]. Table in 4.5. |
| `htp_arch` | 1.29: `0,68,69,73,75,81`; plugin: `0,68,69,73,75,79,81,85` (85 "Linux only"); comma list = FCB | Optional if `soc_model` given; helps the context compatibility check. |
| `device_id` | `"0"` default | |
| `qnn_context_priority` | 1.29: `low`, `normal` (default), `normal_high`, `high`; plugin adds `normal_low`, `high_plus`, `critical`, `critical_plus` | |
| `enable_htp_fp16_precision` | `"0"`/`"1"` | 1.29 default `"1"`; plugin default `"0"`. Plugin docs: "Starting with QAIRT 2.35, HTP floating-point operations use FP16 math on SoCs with floating-point model support, regardless of this setting." Both qnn-runtime 2.42 and 2.53 are >= 2.35, so fp32 graphs always run as fp16 on HTP. |
| `htp_bf16_enable` | `"0"/"1"` | BF16 only on newest SoCs (soc_model >= 88). |
| `offload_graph_io_quantization` | `"1"` default, `"0"` | For QDQ models: graph-input Quantize and output Dequantize run on the CPU EP. Ignored when `session.disable_cpu_ep_fallback=1` (see 4.3). |
| `enable_htp_spill_fill_buffer`, `enable_vtcm_backup_buffer_sharing`, `disable_file_mapped_weights`, `enable_htp_shared_memory_allocator` (needs libcdsprpc), `extended_udma`, `skip_qnn_version_check`, `op_packages`, `qnn_saver_path`, `dump_json_qnn_graph`, `json_qnn_graph_dir` | | Present in both. |
| plugin only: `enable_framework_op_trace` (`"1"`) + `framework_op_trace_dir` | | Writes `qnn_op_trace.json` mapping each ONNX op to QNN ops and listing unsupported ops. Useful for debugging placement. |
| plugin only: `enable_htp_fp16_clamp_overflow` | `"0"/"1"` | Clamp fp16 Conv accumulator overflow (which otherwise gives NaN on v79+); QAIRT >= 2.49. Try it if outputs contain NaN on 8 Elite. |
| plugin only: `htp_context_init_acceleration` (QAIRT >= 2.47), `htp_share_resource_optimization`, `enable_htp_prepare_only`, `enable_htp_prepare_and_load`, `htp_num_cores`, `use_native_matmul`, `enable_htp_graph_splitting`, `op_affinity`, `htp_reused_io_limit_mb`, `dump_qnn_ep_input_graph` | | Not needed for kifive. |

### 2.4 Session config entries (`SessionOptions.addConfigEntry(key, value)`) [V `onnxruntime_session_options_config_keys.h` in the AARs]

| key | values | meaning |
|---|---|---|
| `session.disable_cpu_ep_fallback` | `"0"` default / `"1"` | Session creation fails if any node is not taken by a non-CPU EP. Plugin error text: "User disabled CPU EP fallback but not all nodes are supported by QNN-EP." |
| `ep.context_enable` | `"0"`/`"1"` | Dump an EPContext model after compile. |
| `ep.context_file_path` | path | Default `<model>_ctx.onnx`. **Required when the model is loaded from a byte buffer.** |
| `ep.context_embed_mode` | `"0"` default / `"1"` | 0 = context binary in a separate `[model]_[ep].bin`; 1 = embedded in the ONNX. Use `"1"` (single file). |
| `ep.context_node_name_prefix`, `ep.share_ep_contexts`, `ep.stop_share_ep_contexts`, `ep.context_model_external_initializers_file_name`, `ep.context_source_model_path` | | Not needed for one model. |
| `session.disable_model_compile` | `"1"` | Refuse to compile; only allow precompiled EPContext models. Use when you ship `_ctx.onnx` only. |
| `session.fail_on_suboptimal_compiled_model` | `"1"` | Fail if the precompiled context is not optimal for this device. |
| `session.intra_op.allow_spinning` | `"0"`/`"1"` | Default `"0"` for client package builds, else `"1"`. Set `"0"`. |
| `session.record_ep_graph_assignment_info` | `"1"` | C API `Session_GetEpGraphAssignmentInfo`; **not exposed in Java**. |

### 2.5 Run options (per `session.run`) [V ORT headers 1.30/1.32 + strings in plugin .so]

```kotlin
val ro = OrtSession.RunOptions()
ro.addRunConfigEntry("qnn.htp_perf_mode", "burst")                 // before run
ro.addRunConfigEntry("qnn.htp_perf_mode_post_run", "balanced")     // after run
ro.addRunConfigEntry("qnn.rpc_control_latency", "100")
```
The plugin docs table says `qnn.perf_mode`, but both the plugin source (`kOrtRunOptionsConfigQnnPerfMode`) and the strings in the shipped `libonnxruntime_providers_qnn.so` use **`qnn.htp_perf_mode`** and **`qnn.htp_perf_mode_post_run`**; `qnn.perf_mode` is a doc error. [V]
The HTP power config is applied **per calling thread** (`per_thread_htp_power_configs` in the plugin), so always call `session.run` from the same dedicated inference thread. [V source] Also: dynamic option `ep.dynamic.qnn_htp_performance_mode` (C API `SetEpDynamicOptions`, not in Java) [V header].
`RunOptions` Java API: `RunOptions()`, `addRunConfigEntry(String, String)`, `setRunTag`, `setTerminate(boolean)`, `setLogLevel`. [V]

### 2.6 Detecting what ran on QNN vs CPU

1. **Best: `session.disable_cpu_ep_fallback=1`.** Creation throws `OrtException` if any node would land on CPU. [V compiled]
2. **Logs** (logcat tag is the log category, `onnxruntime`: `AndroidLogSink` calls `__android_log_print(severity, message.Category(), ...)` [V v1.30 source]). `adb logcat -s onnxruntime`, with `so.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE)` (or the env at VERBOSE):
   - ORT core, VERBOSE: `Node placements` then ` All nodes placed on [QNNExecutionProvider]. Number of nodes: 1` or, when split, ` Node(s) placed on [CPUExecutionProvider]. Number of nodes: N` followed by the node names. [V v1.30 `session_state.cc` and the x86 compile logs]
   - Built-in 1.29 EP, INFO: `Number of partitions supported by QNN EP: X, number of nodes in the graph: Y, number of nodes supported by QNN: Z`. [V source]
   - Plugin, VERBOSE, per node: `Validation PASSED`/`Validation FAILED` for the node unit (with op type); with fallback disabled, ERROR `Unsupported nodes in QNN EP: {...}`. [V source + log]
3. **ORT profiling**: `so.enableProfiling(path)` then `session.endProfiling()` returns the JSON file name; node events carry a `provider` field. [V Java API; JSON field name U]
4. **Compiled model check**: a fully offloaded `_ctx.onnx` contains exactly one `EPContext` node (domain `com.microsoft`), metadata `ep_compatibility_info.QNNExecutionProvider`. [V inspected]
5. Plugin `enable_framework_op_trace=1` writes `qnn_op_trace.json` with unsupported ops. [V docs]
6. HTP subsystem restart (SSR) surfaces as an `OrtException` with ENGINE_ERROR; recreate the session. [V plugin docs "HTP SubSystem Restart"]

---------------------------------------------------------------------------------------------------

## 3. EP context caching (avoid recompiling every launch)

### 3.1 Formats [V inspected `rtmw_l_m.sm57_ctx.onnx`]
- Inputs/outputs keep the original names, types and (fixed) shapes: `input` f32 [1,3,256,192] -> `simcc_x` f32 [1,133,384], `simcc_y` f32 [1,133,512].
- Single `EPContext` node, attrs: `main_context=1`, `embed_mode=1`, `ep_cache_context=<binary>`, `source="QNNExecutionProvider"`, `ep_sdk_version="v2.53.0.261127142438"`, `is_multi_soc_ep_context=0`, `partition_name=...`.
- Model metadata `ep_compatibility_info.QNNExecutionProvider = "v2:6:2.53.0:5.53.0:75:57:0:0"` (format version : backend id : QAIRT : QNN HTP lib version : htp_arch : soc_model : ...). Prefix constant `kOrtModelMetadata_EpCompatibilityInfoPrefix = "ep_compatibility_info."`. [V header]
- Sizes (fp32 RTMW-m, weights stored as fp16): about 70 MB (v73/v75/v79/v81), 74.7 MB (v69). RTMW-l: 121.6 MB. QDQ a16w8 RTMW-m: 35.2 MB (37.7 MB on v68/v69). [V compiled]

### 3.2 On-device "compile on first run, load afterwards" (simplest; needs libQnnHtpPrepare.so in the APK)
```kotlin
fun openRtmw(ctx: Context, srcModel: File /* fixed-shape .onnx copied from assets */): OrtSession {
    val cache = File(ctx.noBackupFilesDir, "rtmw_${Build.SOC_MODEL}_qnn_ctx.onnx")
    val so = buildQnnOptions(ctx, cache.path)
    return if (cache.exists()) {
        Ort.env.createSession(cache.path, so)              // fast path: deserializes the context binary
    } else {
        so.addConfigEntry("ep.context_enable", "1")
        so.addConfigEntry("ep.context_file_path", cache.path)
        so.addConfigEntry("ep.context_embed_mode", "1")
        Ort.env.createSession(srcModel.path, so)          // compiles on HTP, writes cache, session is usable
    }
}
```
- `Build.SOC_MODEL` (API 31+) returns e.g. `"SM8650"`. [U field value format; API exists]. Invalidate the cache when the app/QNN version changes (put the qnn-runtime version in the file name).
- If loading the cached file fails (OS update, different QNN libs), delete it and recompile. Optionally check first with `env.getModelCompatibilityForEpDevices(devices, compatString)` returning `OrtCompiledModelCompatibility {EP_NOT_APPLICABLE(0), EP_SUPPORTED_OPTIMAL(1), EP_SUPPORTED_PREFER_RECOMPILATION(2), EP_UNSUPPORTED(3)}`. Java has no API to read the compat string from a file without creating a session; keep it in a sidecar text file written at compile time, or read `session.metadata.customMetadata["ep_compatibility_info.QNNExecutionProvider"]`. [V API; usage U]
- Alternative explicit compile API (ORT 1.29+ Java) [V `OrtModelCompilationOptions.java`]:
  ```kotlin
  OrtModelCompilationOptions.createFromSessionOptions(Ort.env, so).use { c ->
      c.setInputModelPath(src.path)            // or setInputModelFromBuffer(directByteBuffer)
      c.setOutputModelPath(dst.path)            // default appends _ctx
      c.setEpContextEmbedMode(true)             // default false
      c.setCompilationFlags(EnumSet.of(OrtModelCompilationOptions.OrtCompileApiFlags.ERROR_IF_NO_NODES_COMPILED))
      c.compileModel()
  }
  ```
  Flags enum: `NONE(0)`, `ERROR_IF_NO_NODES_COMPILED(1)`, `ERROR_IF_OUTPUT_FILE_EXISTS(2)`. Also `setOutputExternalInitializersPath(path, sizeThreshold)`.
- 1.32 adds `SessionOptions.setEpContextDataReadCallback(EpContextDataReadCallback{ byte[] read(String) }, long)` / `clearEpContextDataReadCallback()`. [V javap 1.32.0]

### 3.3 Offline AOT compile on the PC (Linux x86_64 or Windows; verified here) [V ran it]
```bash
python -m venv v && v/bin/pip install onnxruntime==1.30.0 onnxruntime-qnn==2.9.0 onnx
```
```python
# qnn_compile.py  model.onnx out_ctx.onnx soc_model [htp_arch]
import sys, onnxruntime as ort, onnxruntime_qnn as q
model, out, soc = sys.argv[1], sys.argv[2], sys.argv[3]
ort.register_execution_provider_library("QNNExecutionProvider", q.get_library_path())
devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
so = ort.SessionOptions()
so.add_session_config_entry("ep.context_enable", "1")
so.add_session_config_entry("ep.context_file_path", out)
so.add_session_config_entry("ep.context_embed_mode", "1")
so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
opts = {"backend_path": q.get_qnn_htp_path(), "soc_model": soc,
        "htp_graph_finalization_optimization_mode": "3"}
if len(sys.argv) > 4: opts["htp_arch"] = sys.argv[4]
so.add_provider_for_devices(devs, opts)
ort.InferenceSession(model, sess_options=so)   # writes `out`
```
- `onnxruntime_qnn` module API: `get_library_path()`, `get_qnn_htp_path()`, `get_qnn_cpu_path()`, `get_qnn_gpu_path()`, `get_ep_name()`, `EP_NAME`. The Linux x86_64 wheel ships `libonnxruntime_providers_qnn.so`, `libQnnHtp.so`, `libHtpPrepare.so`, `libQnnGpu.so`, `libQnnSystem.so`, `libQnnIr.so`, `libQnnSaver.so`, `libGenie.so`. [V]
- Compile results for RTMW-m fp32 (batch fixed): PASS soc 36/v69, 43/v73, 57/v75, 69/v79, 87/v81 (2-3 s each); **FAIL soc 30/v68 (888)**: "Failed to finalize QNN graph. Error: QNN_COMMON_ERROR_MEM_ALLOC ... Code: 1002". QDQ a16w8 PASS on all incl. soc 30. [V]
- **Multi-SoC FCB** (one file for many SoCs): `soc_model="36,43,57,69,87"` produced one 83.7 MB fp32 context (`is_multi_soc_ep_context=1`, compat `v2:6:2.53.0:5.53.0:69,73,75,79,81:36,43,57,69,87:0,0,0,0,0:0`); QDQ `"30,36,43,57,69,87"` -> 132 MB. Loading an FCB on a phone not tested. [V compile; device U]
- Match versions: context produced by plugin 2.9.0/QAIRT 2.53 -> ship `qnn-runtime:2.53.0`. Loading a context with a different QNN runtime version is not guaranteed (the compat string encodes the QAIRT version; may return PREFER_RECOMPILATION or UNSUPPORTED). [U]
- Shipping only precompiled contexts allows `session.disable_model_compile=1` and probably dropping `libQnnHtpPrepare.so` (~92 MB). [U]

---------------------------------------------------------------------------------------------------

## 4. Model requirements and preparation (RTMW)

### 4.1 RTMW ONNX facts [V inspected; models from download.openmmlab.com via rtmlib URLs]
- `rtmw-dw-l-m_simcc-cocktail14_270e-256x192` = "RTMW-m" (32,236,352 params; rtmlib Wholebody mode "lightweight"); `rtmw-dw-x-l_simcc-cocktail14_270e-256x192` = "RTMW-l" (57,168,120 params; "balanced"); rtmlib "performance" = RTMW-l 384x288.
- IR 6, opset 11. Input `input` [`batch`,3,256,192] f32; outputs `simcc_x` [`batch`,`MatMulsimcc_x_dim_1`,384], `simcc_y` [`batch`,`MatMulsimcc_x_dim_1`,512].
- Ops: Add, Clip, Concat, Constant, Conv, DepthToSpace, Div, GlobalAveragePool, HardSigmoid, MatMul, MaxPool, Mul, ReduceSum, Relu, Reshape, Resize, Shape, Sigmoid, Slice, Split, Sqrt, Squeeze, Transpose, Unsqueeze. No LayerNormalization/Gelu/ReduceL2 nodes (ScaleNorm is ReduceSum+Sqrt, SiLU is Sigmoid*Mul). All of these PASS QNN HTP validation (plugin 2.9.0). [V verbose log]
- Preprocessing (rtmlib/mmpose): top-down affine crop to 192x256 (w x h), RGB, `(x - [123.675,116.28,103.53]) / [58.395,57.12,57.375]`, NCHW. [V]

### 4.2 Static shapes (mandatory)
Plugin docs: "QNN EP does not support models with dynamic shapes (e.g., a dynamic batch size). Dynamic shapes must be fixed to a specific value." [V]. With the unfixed model + `disable_cpu_ep_fallback=1`, session creation failed with all nodes unsupported; without the flag it would silently run 100% on CPU. [V compiled]

Option 1, fix the file (ORT tool) [V ran]:
```bash
python -m onnxruntime.tools.make_dynamic_shape_fixed --dim_param batch --dim_value 1 rtmw-m.onnx rtmw-m.b1.onnx
# optional, cosmetic: also fix the symbolic output dim
python -m onnxruntime.tools.make_dynamic_shape_fixed --dim_param MatMulsimcc_x_dim_1 --dim_value 133 rtmw-m.b1.onnx rtmw-m.fixed.onnx
# (other form: --input_name input --input_shape 1,3,256,192)
```
Fixing only `batch` is sufficient for full HTP placement. [V]

Option 2, at session creation (no file change) [V Java API; V same mechanism in Python compile]:
```kotlin
so.setSymbolicDimensionValue("batch", 1)   // = AddFreeDimensionOverrideByName
```

Optional: channel-last input. `qnn_preprocess_model(src, dst, inputs_to_make_channel_last=["input"])` gives input [1,256,192,3]; also compiled 100% on HTP. Lets the app write HWC RGB floats directly. [V compiled]

### 4.3 Precision: fp32 model (runs as fp16) vs QDQ
- **fp32 ONNX on HTP = fp16 math** on v69+ (QAIRT >= 2.35, regardless of `enable_htp_fp16_precision`). [V plugin docs] v68 (888, 778G) has no fp16 HTP: fp32 RTMW fails to finalize there. [V compile] AI Hub `platform.yaml` marks fp16 support with `htp-supports-fp16:true` (see table 4.5). [V]
- Accuracy hint from AI Hub (RTMPose-m wholebody, COCO-WholeBody mAP; `numerics.yaml` in qai-hub-models 0.68.0): torch 51.7; S25 (8 Elite) fp16 NPU 47.6 (TFLite, QNN_DLC and ONNX runtimes alike); **w8a16 51.4**. So fp16 lost about 4 mAP there and w8a16 was nearly lossless. [V numbers; cause U]. One CPU fp32 run of RTMW-m on a real crop showed max |activation| 152 (in ScaleNorm ReduceSum) and simcc values within [-0.34, 0.96], so no obvious fp16 overflow. [V ran]. Plan to A/B test fp16 vs a16w8 on device.
- **QDQ quantization for QNN** (onnxruntime 1.30.0, run on x86_64) [V ran; API names V]:
  ```bash
  python -m onnxruntime.quantization.preprocess --input rtmw-m.fixed.onnx --output rtmw-m.pre.onnx   # REQUIRED for RTMW (see bug 2)
  ```
  ```python
  import numpy as np, onnx
  from onnxruntime.quantization import QuantType, quantize, CalibrationDataReader
  from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

  MEAN = np.array([123.675, 116.28, 103.53], np.float32).reshape(1, 3, 1, 1)
  STD  = np.array([58.395, 57.12, 57.375], np.float32).reshape(1, 3, 1, 1)

  class CropReader(CalibrationDataReader):
      """Feed 100-500 real person crops (RGB uint8 HxWx3 = 256x192x3) from your capture setup."""
      def __init__(self, crops):
          self.items = [{"input": ((c.transpose(2, 0, 1)[None].astype(np.float32) - MEAN) / STD)} for c in crops]
          self.it = None
      def get_next(self):
          if self.it is None: self.it = iter(self.items)
          return next(self.it, None)
      def rewind(self): self.it = None

  src = "rtmw-m.pre.onnx"
  m = onnx.load(src); del m.metadata_props[:]; onnx.save(m, "rtmw-m.nometa.onnx")   # bug 1 workaround
  changed = qnn_preprocess_model("rtmw-m.nometa.onnx", "rtmw-m.qnnpre.onnx")      # returns bool
  to_quant = "rtmw-m.qnnpre.onnx" if changed else "rtmw-m.nometa.onnx"
  cfg = get_qnn_qdq_config(to_quant, CropReader(crops),
                           activation_type=QuantType.QUInt16,   # a16
                           weight_type=QuantType.QUInt8,        # w8
                           per_channel=True)                    # NOT False, see below
  quantize(to_quant, "rtmw-m.a16w8.onnx", cfg)
  ```
  - **Use `per_channel=True`.** The research run above originally used `per_channel=False` and never measured accuracy. Measured later on RTMW-m (held-out real person crops, median / p95 keypoint difference to fp32 in the 192x256 crop): per-tensor uint8 weights give 24 px / 101 px (SimCC SQNR 3 dB), i.e. unusable, because the depth-wise convolutions with folded batch-norm have per-channel weight ranges that differ by orders of magnitude; per-channel uint8 weights give 0.29 px / 1.1 px. [V ran, `hub/kifive_hub/quantize.py`]
  - **Clipped int32 biases (bias fix).** With uint8 weights the int32 bias of four 1x1 channel-attention convs (`backbone.stage*.attention.fc`, input = a 16-bit GlobalAveragePool output) does not fit (`bias_scale = input_scale * weight_scale`) and the quantizer clips it. `kifive-hub models quantize` detects clipped biases in its output and runs a second pass (re-using the calibration cache, `quantize_static(calibration_cache_path=...)`) that quantizes only those weights as symmetric int8, for which ORT widens the weight scale until the bias fits: 0.18 px / 0.7 px. All-int8 symmetric per-channel weights (`--weight-type int8`) are about the same. [V ran]
  - The shipped recipe (`hub/kifive_hub/quantize.py`) also folds constants itself before and after `quant_pre_process`: onnxruntime 1.30's pre-processing leaves RTMW's Resize `scales` as a Constant node on the hub's static models (1.32 folds it), and bug 2 below then comes back. It calls `quant_pre_process(..., skip_symbolic_shape=True)` (the models are fully static; 1.30's symbolic shape inference fails on them and >= 1.32 no longer installs sympy) and `quantize_static` directly. Result: compiles 100 % to HTP v68 and v73 (onnxruntime-qnn 2.9.0 / QAIRT 2.53); RTMW-m a16w8 is about 33 MB (fp32 129 MB). RTMPose-m Halpe-26 stays at ~2 px median / ~12 px p95 with 8-bit weights (16-bit weights are lossless but are rejected on v68), so its a16w8 variant is for v68 phones only. [V ran]
  - Bug 1 (onnxruntime 1.30.0): `qnn_preprocess_model` crashes with `TypeError: cannot convert dictionary update sequence element #0 to a sequence` (in `save_and_reload_optimize_model`) when the input model already has `metadata_props` (the generic preprocess adds them). Workaround: strip `metadata_props` and pass a file path (passing a ModelProto caused an external-data path error). [V]
  - Bug 2: quantizing without the generic `preprocess` step Q/DQ'd a Resize scales/roi Constant (scale 1.5e-9) and HTP compile failed: "Failed to create tensor for node: 890_DequantizeLinear ... error code 7004" / "Failed to compose Qnn graph". Running `onnxruntime.quantization.preprocess` first (constant folding, Shape/Slice removal; 391 nodes) fixed it. [V]
  - 16-bit activations auto-upgrade the model opset 11 -> 21 (warning) and may emit Q/DQ in the `com.microsoft` domain. [V]
  - Plugin docs op table: HTP MatMul quantized input type pairs are (u8,u8), (u8,u16), (u16,u8). RTMW has activation x activation MatMuls; the a16w8 model compiled 100% on HTP anyway (get_qnn_qdq_config handles this) [V compile; mechanism U].
  - `offload_graph_io_quantization` default `"1"` leaves the input QuantizeLinear and the two output DequantizeLinear on the CPU EP. **With `session.disable_cpu_ep_fallback=1` the plugin turns the offload off** (INFO: "Fallback to CPU EP is disabled, but user tried to configure QNN EP to offload graph I/O quantization/dequantization to another EP. These are conflicting options. Fallback to CPU EP will remain disabled ...") and the compiled model is a single EPContext with float32 input/outputs. [V compiled]

### 4.4 Op caveats from the plugin "Supported ONNX operators" table [V docs lines 732-871]
LayerNormalization, Gelu (ai.onnx and com.microsoft), Swish, HardSigmoid, HardSwish, ReduceL2, ReduceSum, Sqrt, Softmax, DepthToSpace, TopK, ArgMax, GridSample (no cubic), Einsum, MatMul are listed. Resize: `tf_half_pixel_for_nn` only with `nearest`+`floor` on rank-4; other unsupported combinations fall back to CPU. Loop/If are unsupported. Fusions include `HardSigmoid(1/6, 0.5) -> Mul` => HardSwish.

### 4.5 SoC table [V plugin `soc_table.h` + AI Hub `platform.yaml` in qai-hub-models 0.68.0]

| Chip | SM part | `soc_model` | HTP arch | fp16 on HTP | fp32 RTMW compiles |
|---|---|---:|---|---|---|
| Snapdragon 888 | SM8350 | 30 | v68 | no | **no** (QDQ yes) |
| 778G | (SM7325) | 35 | v68 | no | (QDQ) |
| 8 Gen 1 | SM8450 | 36 | v69 | yes | yes |
| 8+ Gen 1 | SM8475 | 42 | v69 | yes | (yes, U) |
| 8 Gen 2 | SM8550 | 43 | v73 | yes | yes |
| 8s Gen 3 | SM8635 | 68 | v73 | yes [U] | (U) |
| 7+ Gen 3 | SM7675 | 70 | v73 | (U) | (U) |
| 7 Gen 4 | - | 86 | v73 | no (AI Hub: None) | (QDQ) |
| 8 Gen 3 | SM8650 | 57 | v75 | yes | yes |
| 8 Elite | SM8750 | 69 | v79 | yes | yes |
| 8 Elite Gen 5 | SM8850 | 87 | v81 | yes | yes |
| 8 Elite Gen 6 / Extreme Gen 6 | - | 113 / 103 | v85 | (yes) | (U) |
(Other ids in soc_table.h: SM8325 34 v68, SC8280X 37 v68, SC8380XP 60 v73, SC8480XP 88 v81, SC8440XP 94 v81.)

---------------------------------------------------------------------------------------------------

## 5. Fast inference from Kotlin

### 5.1 Zero-copy input, pinned (preallocated) outputs [V `OnnxTensor.java`, `OrtSession.java`, `OrtUtil.prepareBuffer` 1.29/1.30]
- `OnnxTensor.createTensor(env: OrtEnvironment, data: FloatBuffer, shape: LongArray)`: a **direct, native-order** buffer is used in place (zero copy); a heap buffer is copied. Keep the buffer and the tensor alive and just overwrite the buffer before each run. `getBufferRef(): Optional<Buffer>` returns a duplicate view of the same memory.
- `OnnxTensor.getFloatBuffer()` **always copies**. To avoid a per-frame copy, pass preallocated output tensors as pinned outputs: `run(inputs: Map<String, OnnxTensorLike>, requestedOutputs: Set<String>, pinnedOutputs: Map<String, OnnxValue>, runOptions: RunOptions)` (also a 3-arg overload without RunOptions). Pinned outputs are NOT closed when the `Result` is closed.
```kotlin
class RtmwRunner(private val session: OrtSession, env: OrtEnvironment) : AutoCloseable {
    private fun direct(n: Int) = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    val inBuf: FloatBuffer = direct(3 * 256 * 192)
    val xBuf: FloatBuffer = direct(133 * 384)
    val yBuf: FloatBuffer = direct(133 * 512)
    private val inT = OnnxTensor.createTensor(env, inBuf, longArrayOf(1, 3, 256, 192))
    private val xT = OnnxTensor.createTensor(env, xBuf, longArrayOf(1, 133, 384))
    private val yT = OnnxTensor.createTensor(env, yBuf, longArrayOf(1, 133, 512))
    private val inputs = mapOf("input" to inT)
    private val pinned = linkedMapOf<String, OnnxValue>("simcc_x" to xT, "simcc_y" to yT)
    private val ro = OrtSession.RunOptions()

    /** Call only from one dedicated thread (HTP power config is per thread). Fill inBuf (NCHW) first. */
    fun run() { session.run(inputs, emptySet(), pinned, ro).close() }   // results land in xBuf / yBuf

    override fun close() { inT.close(); xT.close(); yT.close(); ro.close(); session.close() }
}
```
(API names [V]; this exact pinned-output pattern was not executed on device [U]. If pinned outputs misbehave, fall back to `result[0]` -> `(it as OnnxTensor).floatBuffer`, which copies ~1 MB per frame.)
- Decode: per keypoint `x = argmax(simcc_x[k]) / 2.0`, `y = argmax(simcc_y[k]) / 2.0` (SimCC split ratio 2.0), score = min of the two maxima (rtmlib uses the max values; check rtmlib `get_simcc_maximum`) [U details], then map back through the inverse affine.

### 5.2 Threads and other SessionOptions [V Java API; advice U]
- With the whole graph on HTP, ORT CPU threads do nothing useful: `setIntraOpNumThreads(1)`, `session.intra_op.allow_spinning=0`, `setExecutionMode(SEQUENTIAL)` (default). Graph optimization level stays default `ALL_OPT`. `OptLevel` enum: `NO_OPT, BASIC_OPT, EXTENDED_OPT, LAYOUT_OPT, ALL_OPT`.
- Other available methods: `setInterOpNumThreads`, `setMemoryPatternOptimization`, `setCPUArenaAllocator`, `disablePerSessionThreads` (needs env created with `ThreadingOptions`), `setSessionLogLevel(OrtLoggingLevel)`, `setSessionLogVerbosityLevel`, `enableProfiling(String)`. `OrtLoggingLevel`: VERBOSE(0) INFO(1) WARNING(2) ERROR(3) FATAL(4).
- Load the model by file path (`env.createSession(path, so)`), not `ByteArray`: avoids a 70-120 MB Java heap copy and `ep.context_file_path` is then optional.

### 5.3 CPU / non-Qualcomm fallback
- **XNNPACK** (in standard onnxruntime-android AAR) [V Java API + Xnnpack EP doc]:
  ```kotlin
  so.addXnnpack(mapOf("intra_op_num_threads" to "4"))
  so.setIntraOpNumThreads(1)                                   // docs: let XNNPACK own the threads
  so.addConfigEntry("session.intra_op.allow_spinning", "0")
  ```
  `addXnnpack(Map<String,String>)` exists in both distributions (the legacy onnxruntime-android-qnn 1.29 AAR also has the XNNPACK EP compiled in). [V]
  On non-Qualcomm phones (Exynos/Tensor/MediaTek) or when no QNN NPU device is found, build a second SessionOptions with XNNPACK (or plain CPU) instead of QNN, and keep the original model with the dynamic batch (or the fixed one) for that path.
- **NNAPI**: `addNnapi()` / `addNnapi(EnumSet<NNAPIFlags>)` with flags `USE_FP16(1), USE_NCHW(2), CPU_DISABLED(4), CPU_ONLY(8)` still exist [V]; NNAPI is deprecated starting Android 15 (Android developer migration guide, via search result) [V search snippet; developer.android.com page not fetched]. Do not use it for new work.
- The QNN GPU backend (`backend_type=gpu`, libQnnGpu.so in qnn-runtime) is an alternative accelerator on Adreno; not evaluated. [U]

---------------------------------------------------------------------------------------------------

## 6. Latency data

### 6.1 Qualcomm AI Hub: `rtmpose_body2d` (= mmpose `rtmpose-m_8xb64-270e_coco-wholebody-256x192`, 133 keypoints, 17.9 M params, float 68.5 MB, w8a16 18.2 MB) [V `qai_hub_models/models/rtmpose_body2d/perf.yaml`, qai-hub-models 0.68.0; RUNTIME_ONNX = ORT 1.30 + QNN EP, QAIRT 2.51]

| Device (chip) | ONNX float (fp16 NPU) ms | ONNX w8a16 ms | notes |
|---|---:|---:|---|
| Galaxy S22 5G (8 Gen 1) | 3.178 | 2.163 | |
| QCS8550 proxy (8 Gen 2 class) | 1.786 | 1.77 | |
| Galaxy S24 (8 Gen 3) | 1.306 | 1.213 | |
| Galaxy S25 (8 Elite) | 1.08 | 0.878 | QNN_DLC float 1.118, TFLite 1.127 |
| Galaxy S26 (8 Elite Gen 5) | 0.943 | 0.769 | |
| 8 Elite Gen 6 QRD | 0.919 | 0.718 | |
| 8 Elite Extreme Gen 6 | 0.844 | 0.556 | |
| 7 Gen 4 QRD | - | 2.428 | 7 layers on CPU |

All layers on NPU for the 8-series (256/256 float, 265 w8a16). These are on-device inference times only (excluding pre/post-processing and JNI).

### 6.2 RTMW estimate [U]
RTMW-m has 32.2 M params vs 17.9 M for RTMPose-m wholebody (same 256x192 input, same SimCC head size), and adds a PAFPN/HEM-style neck. Expect roughly 1.5-2.5x the RTMPose-m numbers: about 2-3 ms on 8 Gen 3/8 Elite, 3-6 ms on 8 Gen 1. RTMW-l (57 M) another ~1.7x. Not measured: confirm on the target phones with a timing loop (warm up 10 runs, then median of 200, same thread). Per-frame budget also includes the person detector (RTMDet/YOLOX in rtmlib) unless the app tracks the box from the previous frame.

---------------------------------------------------------------------------------------------------

## 7. Unverified / risks to test first on a real phone

1. Skel loading with the plugin's default relative `backend_type=htp` (plugin sets `ADSP_LIBRARY_PATH=""`). Mitigation: absolute `backend_path` or `Os.setenv` (1.3).
2. Whether `<uses-native-library android:name="libcdsprpc.so">` is strictly required for plain HTP use (keep it).
3. Pinned-output `run` with the QNN EP (API is verified; behavior on device not).
4. On-device first-run compile time for RTMW-m with `htp_graph_finalization_optimization_mode=3` (x86 emulated prepare took 2-3 s) and load time of a 70 MB context.
5. Loading PC-compiled contexts and FCB multi-SoC contexts on the phone; whether `libQnnHtpPrepare.so` can be dropped.
6. Plugin 2.9.0 with onnxruntime-android 1.32.0 (validated only with 1.30.0) and legacy 1.29.0 with a newer qnn-runtime than 2.42.0 (`skip_qnn_version_check` exists).
7. fp16 accuracy of RTMW on HTP vs a16w8 (AI Hub shows -4 mAP fp16 for RTMPose-m); `enable_htp_fp16_clamp_overflow` on v79+ if NaNs appear.
8. Real RTMW latency (section 6.2).

---------------------------------------------------------------------------------------------------

## 8. Exact Java API reference (onnxruntime-android 1.29.0-qnn / 1.30.0 sources, 1.32.0 javap) [V]

```text
OrtEnvironment
  static getEnvironment() / getEnvironment(String name) / getEnvironment(OrtLoggingLevel) /
         getEnvironment(OrtLoggingLevel, String) / getEnvironment(OrtLoggingLevel, String, ThreadingOptions)
  OrtSession createSession(String modelPath, SessionOptions)  | (byte[] , SessionOptions) | (ByteBuffer, SessionOptions)
  void registerExecutionProviderLibrary(String registrationName, String libraryPath)
  void unregisterExecutionProviderLibrary(String registrationName)
  List<OrtEpDevice> getEpDevices()
  OrtCompiledModelCompatibility getModelCompatibilityForEpDevices(List<OrtEpDevice>, String compatibilityInfo)
  static EnumSet<OrtProvider> getAvailableProviders()
  void setTelemetry(boolean)
OrtSession.SessionOptions
  void addQnn(Map<String,String>)            // built-in QNN EP builds only (1.29 qnn AAR); provider name "QNN"
  void addXnnpack(Map<String,String>)        // provider name "XNNPACK"
  void addNnapi() / addNnapi(EnumSet<NNAPIFlags>)
  void addExecutionProvider(List<OrtEpDevice>, Map<String,String>)   // plugin EPs
  void addConfigEntry(String, String)
  void setIntraOpNumThreads(int) / setInterOpNumThreads(int) / setExecutionMode(ExecutionMode)
  void setOptimizationLevel(OptLevel) / setSymbolicDimensionValue(String, long)
  void enableProfiling(String) / setSessionLogLevel(OrtLoggingLevel) / setSessionLogVerbosityLevel(int)
  void setMemoryPatternOptimization(boolean) / setCPUArenaAllocator(boolean) / disablePerSessionThreads()
  (1.32) setEpContextDataReadCallback(EpContextDataReadCallback, long) / clearEpContextDataReadCallback()
OrtSession
  Result run(Map<String, ? extends OnnxTensorLike>)                        (+ RunOptions)
  Result run(Map, Set<String> requestedOutputs)                            (+ RunOptions)
  Result run(Map, Set<String> requestedOutputs, Map<String, ? extends OnnxValue> pinnedOutputs) (+ RunOptions)
  Set<String> getInputNames(); Map<String,NodeInfo> getInputInfo()/getOutputInfo(); OnnxModelMetadata getMetadata(); String endProfiling()
OrtSession.Result: OnnxValue get(int); Optional<OnnxValue> get(String); close()
OrtSession.RunOptions: RunOptions(); addRunConfigEntry(String,String); setRunTag(String); setTerminate(boolean); setLogLevel(...)
OnnxTensor
  static createTensor(OrtEnvironment, FloatBuffer, long[] shape)   // direct native-order => zero copy
  Optional<Buffer> getBufferRef(); FloatBuffer getFloatBuffer() /* copy */; ByteBuffer getByteBuffer() /* copy */
OrtModelCompilationOptions (AutoCloseable)
  static createFromSessionOptions(OrtEnvironment, OrtSession.SessionOptions)
  setInputModelPath(String) / setInputModelFromBuffer(ByteBuffer) / setOutputModelPath(String)
  setOutputExternalInitializersPath(String, long) / setEpContextEmbedMode(boolean) / setCompilationFlags(EnumSet<OrtCompileApiFlags>) / compileModel()
OrtEpDevice: getEpName(), getEpVendor(), getEpMetadata(), getEpOptions(), getDevice()
OrtHardwareDevice: getType() -> OrtHardwareDeviceType{CPU,GPU,NPU}, getVendorId(), getDeviceId(), getMetadata(), getVendor()
OrtProvider.QNN.getName() == "QNNExecutionProvider"; OrtProvider.XNNPACK.getName() == "XnnpackExecutionProvider"
```
