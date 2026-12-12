package com.drex.ai.engine

object DrexNativeEngine {
    init {
        System.loadLibrary("drex_jni")
    }

    fun interface TokenCallback {
        fun onToken(piece: String)
    }

    fun interface ProfilerCallback {
        fun onProgress(percent: Int, stage: String)
    }

    fun interface BenchmarkCallback {
        fun onProgress(step: Int, totalSteps: Int, ttftMs: Double, avgItlMs: Double)
    }

    external fun nativeGetDeviceInfo(): String
    external fun nativeRunProfiler(profilePath: String, callback: ProfilerCallback?): String
    external fun nativeReadProfile(profilePath: String): String
    external fun nativeLoadModel(
        modelPath: String,
        profilePath: String,
        peakMode: Boolean,
        maxSeqLen: Int
    ): String
    external fun nativeUnloadModel()
    external fun nativeStopGeneration()
    external fun nativeSetThermalHeadroom(headroom: Float)
    external fun nativeGenerateChat(
        prompt: String,
        maxNewTokens: Int,
        temperature: Float,
        callback: TokenCallback?
    ): String
    external fun nativeRunBenchmark(
        inputTokens: Int,
        outputTokens: Int,
        callback: BenchmarkCallback?
    ): String
}
