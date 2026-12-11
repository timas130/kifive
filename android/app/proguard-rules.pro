# R8 rules for the release build (debug builds are not minified).

# Shrink and optimize, but keep class and member names: crash stack traces from a phone stay
# readable without the mapping file, and nothing that looks a name up can miss.
-dontobfuscate
-keepattributes SourceFile,LineNumberTable

# ONNX Runtime's JNI code finds its Java classes, fields and methods by name (FindClass /
# GetMethodID), so R8 must not drop or change any of them. This also covers the QNN plugin's
# Kotlin helpers (ai.onnxruntime.qnnpluginep).
-keep class ai.onnxruntime.** { *; }
