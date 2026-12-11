// :app — the Android capture app (package app.kifive.capture).
// AGP 9 built-in Kotlin compiles the Kotlin sources (do NOT apply org.jetbrains.kotlin.android);
// the Compose compiler plugin comes from org.jetbrains.kotlin.plugin.compose.
import javax.inject.Inject

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

/** The app's own version; CI builds add a suffix, tag builds replace it (see versionName below). */
val baseVersionName = "0.1.0"

/** Versions that end up in STATUS and in the QNN context-cache key. */
val ortVersion = "1.30.0"
val qnnPluginVersion = "2.9.0"
val qnnRuntimeVersion = "2.53.0"

android {
    namespace = "app.kifive.capture"
    compileSdk {
        version = release(37) {
            minorApiLevel = 2
        }
    }
    // Pinned to what the README and CI install (sdkmanager "build-tools;37.0.0"); without it AGP
    // uses its own default (36.0.0) and downloads that in the middle of the build.
    buildToolsVersion = "37.0.0"

    defaultConfig {
        applicationId = "app.kifive.capture"
        minSdk = 31
        targetSdk = 37
        // CI passes the workflow run number, so every CI APK installs over the one before it
        // (Android refuses a lower versionCode). Local builds are 1: uninstall a CI build first.
        versionCode = providers.gradleProperty("kifive.versionCode").map { it.toInt() }.getOrElse(1)
        // -Pkifive.versionName=1.2.3 replaces the version (CI: tag v1.2.3), -Pkifive.versionSuffix
        // adds to it (CI: "-ci.<run>+<commit>"). Shown in Settings, sent in STATUS (app_version).
        versionName = providers.gradleProperty("kifive.versionName").getOrElse(baseVersionName) +
            providers.gradleProperty("kifive.versionSuffix").getOrElse("")
        ndk {
            // QNN (Hexagon HTP) and the Snapdragon phones we target are arm64 only.
            //noinspection ChromeOsAbiSupport
            abiFilters += "arm64-v8a"
        }
        buildConfigField("String", "ORT_VERSION", "\"$ortVersion\"")
        buildConfigField("String", "QNN_PLUGIN_VERSION", "\"$qnnPluginVersion\"")
        buildConfigField("String", "QNN_RUNTIME_VERSION", "\"$qnnRuntimeVersion\"")
    }

    signingConfigs {
        // One fixed key for every build, committed on purpose (android/signing/README.md): APKs
        // from CI, from any computer and from either build type then install over each other.
        // It is public, so it proves nothing about who built an APK; keep it for sideloading.
        create("kifivePublic") {
            storeFile = file("../signing/kifive-public.p12")
            storeType = "PKCS12"
            storePassword = "kifive-public"
            keyAlias = "kifive"
            keyPassword = "kifive-public"
        }
    }

    buildTypes {
        debug {
            signingConfig = signingConfigs.getByName("kifivePublic")
            // app-debug.apk is the app without R8 (CI publishes it next to the release APK). A
            // debuggable app runs its Kotlin hot loops (YUV sampling of every frame, SimCC decode)
            // several times slower: ART turns off most compiler optimizations for debuggable apps.
            // So the debug build is
            // not debuggable unless asked for (to attach a debugger or use `adb shell run-as`):
            //   ./gradlew -Pkifive.debuggable=true :app:assembleDebug
            // The manifest's <profileable android:shell="true"/> keeps it profileable (Perfetto, simpleperf).
            isDebuggable = providers.gradleProperty("kifive.debuggable").map { it.toBoolean() }.getOrElse(false)
        }
        release {
            // R8 shrinks and optimizes the code (Compose, coroutines, our Kotlin), without renaming
            // it (proguard-rules.pro: -dontobfuscate, so stack traces stay readable). ONNX Runtime
            // and the QNN plugin are kept whole: their native code finds Java classes by name.
            // -Pkifive.minify=false builds a release APK without R8, to rule it out on a phone.
            val minify = providers.gradleProperty("kifive.minify").map { it.toBoolean() }.getOrElse(true)
            isMinifyEnabled = minify
            isShrinkResources = minify
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.getByName("kifivePublic")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        jniLibs {
            // Extract .so files to nativeLibraryDir: the cDSP loads the HTP skel libraries
            // (libQnnHtpV**Skel.so) through FastRPC from a real directory, never from the APK.
            useLegacyPackaging = true
            // Not used by kifive: the old QNN DSP backend and the QNN GPU backend.
            excludes += setOf("**/libQnnDsp*.so", "**/libQnnGpu.so")
        }
    }

    lint {
        // Cleartext HTTP to the hub on the LAN is intentional (see network_security_config.xml).
        disable += setOf("InsecureBaseConfiguration")
        abortOnError = true
        checkReleaseBuilds = false
    }
}

dependencies {
    implementation(project(":core"))

    implementation(platform("androidx.compose:compose-bom:2026.12.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.core:core-ktx:1.19.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")

    // ONNX Runtime + Qualcomm's QNN plugin execution provider (docs/research/ort-qnn-android.md 0/1/2.1):
    // ORT core + Java API, the plugin EP library (libonnxruntime_providers_qnn.so + Kotlin helpers),
    // and the QNN runtime (libQnnHtp.so, HTP stub/skel libraries, libQnnSystem.so, libQnnHtpPrepare.so).
    // 1.30.0 is the ORT version the QNN plugin 2.9.0 was validated with; do not bump alone.
    //noinspection NewerVersionAvailable,GradleDependency
    implementation("com.microsoft.onnxruntime:onnxruntime-android:$ortVersion")
    implementation("com.qualcomm.qti:onnxruntime-android-qnn:$qnnPluginVersion")
    implementation("com.qualcomm.qti:qnn-runtime:$qnnRuntimeVersion")
}

// Qualcomm's AI Stack License (LICENSE.pdf) and the notices of the open-source code inside the QNN
// libraries (NOTICE.txt) must go with every copy of the APK (THIRD_PARTY_NOTICES.md section 1):
// copied from the qnn-runtime AAR into the APK's assets/licenses/qnn-runtime/.
abstract class QnnRuntimeNotices : DefaultTask() {
    @get:InputFiles
    abstract val aar: ConfigurableFileCollection

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @get:Inject
    abstract val fs: FileSystemOperations

    @get:Inject
    abstract val archives: ArchiveOperations

    @TaskAction
    fun copy() {
        val files = listOf("LICENSE.pdf", "NOTICE.txt")
        val dest = outputDir.get().dir("licenses/qnn-runtime").asFile
        fs.sync {
            from(archives.zipTree(aar.singleFile)) { include(files) }
            into(dest)
        }
        val missing = files.filterNot { dest.resolve(it).isFile }
        if (missing.isNotEmpty()) throw GradleException("qnn-runtime AAR has no $missing; see THIRD_PARTY_NOTICES.md")
    }
}

val qnnRuntimeNotices = tasks.register<QnnRuntimeNotices>("qnnRuntimeNotices") {
    aar.from(configurations.detachedConfiguration(dependencies.create("com.qualcomm.qti:qnn-runtime:$qnnRuntimeVersion@aar")))
    outputDir.set(layout.buildDirectory.dir("generated/qnnRuntimeNotices"))
}

androidComponents {
    onVariants { variant ->
        variant.sources.assets?.addGeneratedSourceDirectory(qnnRuntimeNotices, QnnRuntimeNotices::outputDir)
    }
}
