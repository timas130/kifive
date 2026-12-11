import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// :core is the pure Kotlin/JVM half of the capture app: everything that can be computed without
// Android (KFV1 codec, layouts, affine geometry, YUV sampling, SimCC/detector decoding, tracker,
// per-frame pipeline orchestration, JSON messages, clock-sync pong). It is unit-tested on the
// desktop JVM against the golden files in ../protocol/testvectors.
plugins {
    id("org.jetbrains.kotlin.jvm")
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    testImplementation(platform("org.junit:junit-bom:6.1.3"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
    // Desktop ONNX Runtime, only for the optional real-model test (KIFIVE_MODEL_DIR).
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.29.0")
}

val testVectorDir = rootProject.layout.projectDirectory.dir("../protocol/testvectors")
val modelDir = providers.environmentVariable("KIFIVE_MODEL_DIR").orElse("")
val detModel = providers.environmentVariable("KIFIVE_DET_MODEL").orElse("")
// Opt-in desktop timings of the per-frame CPU work (PerfBenchmarkTest): KIFIVE_BENCH=1.
val bench = providers.environmentVariable("KIFIVE_BENCH").orElse("")

tasks.test {
    useJUnitPlatform()
    // Golden files shared with the hub (Python) and the Unreal plugin (C++).
    systemProperty("kifive.testvectors", testVectorDir.asFile.absolutePath)
    inputs.dir(testVectorDir).withPropertyName("testvectors")
    // Optional real-model test: KIFIVE_MODEL_DIR = a hub model dir (meta.json + pose.onnx [+ det.onnx])
    // or an extracted mmdeploy onnx_sdk dir (end2end.onnx); KIFIVE_DET_MODEL = YOLOX end2end.onnx.
    inputs.property("kifiveModelDir", modelDir)
    inputs.property("kifiveDetModel", detModel)
    environment("KIFIVE_MODEL_DIR", modelDir.get())
    environment("KIFIVE_DET_MODEL", detModel.get())
    inputs.property("kifiveBench", bench)
    environment("KIFIVE_BENCH", bench.get())
    if (bench.get() == "xint") jvmArgs("-Xint")
    maxHeapSize = "2g"
    testLogging {
        events("passed", "skipped", "failed")
        showStandardStreams = true
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}
