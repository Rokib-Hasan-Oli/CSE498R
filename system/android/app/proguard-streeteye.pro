# Street Eye 1.3 (16 Dec 2026): R8 rules of the r8 and emutest build types (Street Eye only; V1-V5, Street Eye Auto and
# the plain release build are not shrunk).
# ONNX Runtime: its native library finds these Java classes, fields and methods by name (JNI), so none may be renamed
# or removed.
-keep class ai.onnxruntime.** { *; }
-keepclasseswithmembernames,includedescriptorclasses class * { native <methods>; }
# Firebase, Play services, CameraX, AndroidX and Tink bring their own keep rules (consumer rules in their AARs).
# Crash traces keep line numbers (file names hidden):
-keepattributes SourceFile,LineNumberTable
-renamesourcefileattribute SourceFile
