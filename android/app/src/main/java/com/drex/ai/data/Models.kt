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
