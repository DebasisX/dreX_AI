# Keep JNI entrypoints and Kotlin callbacks invoked from native drex_jni.cpp
-keep class com.drex.ai.engine.DrexNativeEngine { *; }
-keep interface com.drex.ai.engine.DrexNativeEngine$TokenCallback { *; }
-keep interface com.drex.ai.engine.DrexNativeEngine$ProfilerCallback { *; }
-keep interface com.drex.ai.engine.DrexNativeEngine$BenchmarkCallback { *; }
-keepclasseswithmembernames class * {
    native <methods>;
}
