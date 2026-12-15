package com.drex.ai.data

import java.util.UUID

enum class MessageRole { USER, ASSISTANT }

data class MessageMetrics(
    val ttftMs: Double = 0.0,
    val itlMs: Double = 0.0,
    val prefillTokSec: Double = 0.0,
    val decodeTokSec: Double = 0.0,
    val promptTokens: Int = 0,
    val generatedTokens: Int = 0
)

data class ChatMessage(
    val id: String = UUID.randomUUID().toString(),
    val role: MessageRole,
    val content: String,
    val timestampMs: Long = System.currentTimeMillis(),
    val metrics: MessageMetrics? = null
)

data class ChatSession(
    val id: String = UUID.randomUUID().toString(),
    val title: String = "New Chat",
    val systemPrompt: String = "You are dreX_AI, a helpful, concise, high-speed on-device AI assistant.",
    val messages: List<ChatMessage> = emptyList(),
    val updatedAtMs: Long = System.currentTimeMillis()
)

data class CatalogModel(
    val id: String,
    val name: String,
    val repoId: String,
    val paramsLabel: String,
    val description: String,
    val recommendedQuant: String,
    val badge: String
)

data class HfModelFile(
    val repoId: String,
    val filename: String,
    val sizeBytes: Long,
    val quantTag: String,
    val downloadUrl: String,
    val supportedByEngine: Boolean
)

data class HfRepoSearchResult(
    val repoId: String,
    val author: String,
    val downloads: Long,
    val likes: Long,
    val tags: List<String>
)

data class DownloadedModel(
    val name: String,
    val repoId: String,
    val filePath: String,
    val sizeBytes: Long,
    val quantTag: String,
    val downloadedAtMs: Long
)

data class DownloadProgress(
    val repoId: String,
    val filename: String,
    val bytesRead: Long,
    val totalBytes: Long,
    val speedMbps: Double
) {
    val fraction: Float
        get() = if (totalBytes > 0) (bytesRead.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else 0f
}

data class ActiveModelState(
    val loaded: Boolean = false,
    val loading: Boolean = false,
    val modelName: String = "",
    val filePath: String = "",
    val arch: String = "",
    val vocabSize: Int = 0,
    val isa: String = "",
    val threads: Int = 0,
    val gemvThreads: Int = 0,
    val packB: Boolean = false,
    val peakMode: Boolean = false,
    val chatTemplate: String = "chatml",
    val error: String? = null
)

data class BenchmarkResult(
    val id: String = UUID.randomUUID().toString(),
    val modelName: String,
    val inputTokens: Int,
    val outputTokens: Int,
    val ttftMs: Double,
    val avgItlMs: Double,
    val p50ItlMs: Double,
    val p95ItlMs: Double,
    val minItlMs: Double,
    val maxItlMs: Double,
    val prefillTokSec: Double,
    val decodeTokSec: Double,
    val totalMs: Double,
    val peakMode: Boolean,
    val isa: String,
    val threads: Int,
    val timestampMs: Long = System.currentTimeMillis()
)

data class DeviceHardwareInfo(
    val cpuVendor: String = "ARM",
    val cpuModel: String = "Snapdragon / ARM64",
    val bestIsa: String = "neon_i8mm",
    val physicalCores: Int = 8,
    val logicalCores: Int = 8,
    val pCores: Int = 2,
    val eCores: Int = 6,
    val ramMb: Long = 0,
    val l1dKb: Int = 64,
    val l2Kb: Int = 512,
    val l3Kb: Int = 8192,
    val hasNeon: Boolean = true,
    val hasDotProd: Boolean = false,
    val hasI8mm: Boolean = false,
    val hasBf16: Boolean = false,
    val hasSve: Boolean = false,
    val hasSve2: Boolean = false,
    val gpuName: String = "None detected",
    val gpuBackend: String = "none",
    val gpuAvailable: Boolean = false,
    val gpuComputeUnits: Int = 0,
    val gpuMemMb: Long = 0,
    val npuName: String = "None detected",
    val npuStatus: String = "not_detected",
    val npuAvailable: Boolean = false,
    val npuVtcmKb: Int = 0
)

data class TunedProfileInfo(
    val exists: Boolean = false,
    val bestIsa: String = "",
    val peakGflops: Double = 0.0,
    val vnniPeakGflops: Double = 0.0,
    val memBwGbps: Double = 0.0,
    val gemmMr: Int = 4,
    val gemmNr: Int = 4,
    val gemvNr: Int = 4,
    val kUnroll: Int = 2,
    val tileMc: Int = 64,
    val tileNc: Int = 256,
    val tileKc: Int = 256,
    val prefetchBytes: Int = 256,
    val packB: Boolean = false,
    val packVnni: Boolean = false,
    val noSleep: Boolean = true,
    val optimalGemvThreads: Int = 0,
    val optimalGemmThreads: Int = 0,
    val eToPRatio: Double = 0.6,
    val machineTier: String = "mid_range",
    val ridgeAiQ8: Double = 0.0,
    val gpuName: String = "",
    val gpuBackend: String = "",
    val gpuPeakFp16Gflops: Double = 0.0,
    val gpuMemBwGbps: Double = 0.0,
    val gpuLaunchUs: Double = 0.0,
    val gpuWg: String = "",
    val aggCpuGpuGflops: Double = 0.0,
    val aggCpuGpuBwGbps: Double = 0.0
)

/**
 * Sampling settings sent with every reply. Low-temperature sampling with no repetition control makes small
 * quantised models loop, so each family gets its publisher's recommended settings (see [SamplingSettings.forModel]).
 */
data class SamplingSettings(
    val temperature: Float = 0.7f,
    val topK: Int = 40,
    val topP: Float = 0.95f,
    val minP: Float = 0.05f,
    /** Multiplicative (HF / llama.cpp) over the last [repeatLastN] tokens of prompt + reply; 1.0 = off. */
    val repeatPenalty: Float = 1.05f,
    val repeatLastN: Int = 256,
    /** OpenAI / vLLM style, counted over the reply only; 0 = off. */
    val presencePenalty: Float = 0f,
    val frequencyPenalty: Float = 0f,
    val presetName: String = "Default"
) {
    companion object {
        /**
         * @param arch GGUF architecture as reported by the engine (qwen2, qwen3, llama, gemma3, phi3, ...)
         * @param chatTemplate the tokenizer's template family (chatml, llama3, phi, gemma, mistral, deepseek, plain)
         */
        fun forModel(arch: String, chatTemplate: String): SamplingSettings = when {
            // DeepSeek-R1 + distills: model card - temperature 0.5-0.7 (0.6), top_p 0.95, no extra penalties.
            chatTemplate == "deepseek" ->
                SamplingSettings(0.6f, 40, 0.95f, 0.0f, 1.0f, 256, 0f, 0f, "DeepSeek-R1")
            // Qwen3 / Qwen3.5: model card - temperature 0.6, top_p 0.95, top_k 20, min_p 0 (thinking mode);
            // "DO NOT use greedy decoding"; presence_penalty 0-2 to reduce endless repetition.
            arch.startsWith("qwen3") ->
                SamplingSettings(0.6f, 20, 0.95f, 0.0f, 1.0f, 256, 1.0f, 0f, "Qwen3")
            // Qwen2 / Qwen2.5: generation_config.json - temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05.
            arch.startsWith("qwen2") ->
                SamplingSettings(0.7f, 20, 0.8f, 0.0f, 1.05f, 256, 0f, 0f, "Qwen2.5")
            // Gemma 3: Google - temperature 1.0, top_k 64, top_p 0.95, min_p 0, repetition_penalty 1.0.
            chatTemplate == "gemma" || arch.startsWith("gemma") ->
                SamplingSettings(1.0f, 64, 0.95f, 0.0f, 1.0f, 256, 0f, 0f, "Gemma")
            // Llama 3.x: generation_config.json - temperature 0.6, top_p 0.9 (+ mild repetition penalty).
            chatTemplate == "llama3" ->
                SamplingSettings(0.6f, 40, 0.9f, 0.05f, 1.05f, 256, 0f, 0f, "Llama 3")
            // Phi-4-mini / Phi-3: no published sampling defaults (examples are greedy, which loops) - general settings.
            chatTemplate == "phi" || arch.startsWith("phi") ->
                SamplingSettings(0.7f, 40, 0.95f, 0.05f, 1.05f, 256, 0f, 0f, "Phi")
            chatTemplate == "mistral" ->
                SamplingSettings(0.7f, 40, 0.95f, 0.05f, 1.05f, 256, 0f, 0f, "Mistral")
            else -> SamplingSettings()
        }
    }
}

/** Splits a reasoning model's reply into (thinking, answer). Thinking is null when the reply has none. */
fun splitThinking(text: String): Pair<String?, String> {
    val open = text.indexOf("<think>")
    val close = text.indexOf("</think>")
    if (open < 0 && close < 0) return null to text
    val start = if (open >= 0) open + "<think>".length else 0
    return if (close >= 0 && close >= start) {
        text.substring(start, close).trim() to text.substring(close + "</think>".length).trim()
    } else {
        text.substring(start).trim() to ""
    }
}
