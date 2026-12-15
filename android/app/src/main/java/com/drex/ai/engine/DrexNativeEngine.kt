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
    /** Formats a conversation with the loaded model's own chat template ("" if no model is loaded). */
    external fun nativeFormatChat(
        systemPrompt: String,
        roles: Array<String>,
        contents: Array<String>
    ): String
    external fun nativeGenerateChat(
        prompt: String,
        maxNewTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        minP: Float,
        repeatPenalty: Float,
        repeatLastN: Int,
        presencePenalty: Float,
        frequencyPenalty: Float,
        callback: TokenCallback?
    ): String
    external fun nativeRunBenchmark(
        inputTokens: Int,
        outputTokens: Int,
        callback: BenchmarkCallback?
    ): String
}
