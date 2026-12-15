package com.drex.ai.data

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.URLEncoder
import java.util.concurrent.TimeUnit
import kotlin.coroutines.coroutineContext

class HuggingFaceClient(private val modelsDir: File) {

    init {
        modelsDir.mkdirs()
    }

    private val client = OkHttpClient.Builder()
        .connectTimeout(25, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .build()

    // Curated catalog across all mobile-supported GGUF model families (all verified public & ungated).
    val curatedCatalog: List<CatalogModel> = listOf(
        CatalogModel(
            id = "qwen2.5-0.5b-instruct",
            name = "Qwen 2.5 0.5B Instruct",
            repoId = "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            paramsLabel = "0.5B • Qwen2.5",
            description = "Ultra-compact, fast instruction-tuned Qwen model ideal for instant on-device mobile inference.",
            recommendedQuant = "Q4_K_M",
            badge = "Recommended"
        ),
        CatalogModel(
            id = "qwen2.5-1.5b-instruct",
            name = "Qwen 2.5 1.5B Instruct",
            repoId = "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            paramsLabel = "1.5B • Qwen2.5",
            description = "Official Qwen 2.5 1.5B instruction-tuned model: noticeably stronger answers and code than 0.5B while staying fast on phones.",
            recommendedQuant = "Q4_K_M",
            badge = "Balanced"
        ),
        CatalogModel(
            id = "qwen3-1.7b",
            name = "Qwen 3 1.7B",
            repoId = "unsloth/Qwen3-1.7B-GGUF",
            paramsLabel = "1.7B • Qwen3",
            description = "Next-gen Qwen3 with QK-Norm, multilingual fluency, and thinking/non-thinking reasoning modes.",
            recommendedQuant = "Q4_K_M",
            badge = "Reasoning"
        ),
        CatalogModel(
            id = "llama-3.2-1b-instruct",
            name = "Llama 3.2 1B Instruct",
            repoId = "bartowski/Llama-3.2-1B-Instruct-GGUF",
            paramsLabel = "1B • Llama 3.2",
            description = "Meta's ultra-lightweight mobile Llama model with Llama-3 RoPE scaling for rapid on-device chat.",
            recommendedQuant = "Q4_K_M",
            badge = "Ultra-Fast"
        ),
        CatalogModel(
            id = "llama-3.2-3b-instruct",
            name = "Llama 3.2 3B Instruct",
            repoId = "bartowski/Llama-3.2-3B-Instruct-GGUF",
            paramsLabel = "3B • Llama 3.2",
            description = "Balanced 3B Meta Llama model with strong instruction following and summarization on flagship SoCs.",
            recommendedQuant = "Q4_K_M",
            badge = "Flagship"
        ),
        CatalogModel(
            id = "gemma-3-1b-it",
            name = "Gemma 3 1B Instruct",
            repoId = "unsloth/gemma-3-1b-it-GGUF",
            paramsLabel = "1B • Gemma 3",
            description = "Google Gemma 3 with GeGLU, sliding-window attention, and logit soft-capping.",
            recommendedQuant = "Q4_K_M",
            badge = "GeGLU + SW"
        ),
        CatalogModel(
            id = "phi-4-mini-instruct",
            name = "Phi-4 Mini Instruct",
            repoId = "unsloth/Phi-4-mini-instruct-GGUF",
            paramsLabel = "3.8B • Phi-4",
            description = "Microsoft Phi-4 Mini compact reasoning and coding model accelerated via GPU/NPU offload.",
            recommendedQuant = "Q4_K_M",
            badge = "Reasoning"
        ),
        CatalogModel(
            id = "deepseek-r1-distill-qwen-1.5b",
            name = "DeepSeek-R1 Distill 1.5B",
            repoId = "unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
            paramsLabel = "1.5B • DeepSeek-R1",
            description = "Compact step-by-step reasoning distill in Qwen architecture, great for math & logic on-device.",
            recommendedQuant = "Q4_K_M",
            badge = "Thinking"
        ),
        CatalogModel(
            id = "mistral-7b-instruct-v0.3",
            name = "Mistral 7B Instruct v0.3",
            repoId = "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
            paramsLabel = "7B • Mistral",
            description = "Full 7B Mistral v0.3 model for 12GB+ flagship devices using Q4_K_M or IQ4_XS quantization.",
            recommendedQuant = "Q4_K_M",
            badge = "8GB+ RAM"
        )
    )

    suspend fun fetchRepoFiles(repoId: String): Result<List<HfModelFile>> = withContext(Dispatchers.IO) {
        runCatching {
            val url = "https://huggingface.co/api/models/$repoId?blobs=true"
            val req = Request.Builder()
                .url(url)
                .header("Accept", "application/json")
                .header("User-Agent", "dreX_AI/1.0 Android")
                .build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) error("HuggingFace API HTTP ${resp.code}")
                val body = resp.body?.string() ?: error("Empty HuggingFace API response")
                val obj = JSONObject(body)
                val siblings = obj.optJSONArray("siblings") ?: JSONArray()
                val files = mutableListOf<HfModelFile>()
                for (i in 0 until siblings.length()) {
                    val s = siblings.getJSONObject(i)
                    val fname = s.optString("rfilename")
                    if (!fname.endsWith(".gguf", ignoreCase = true)) continue
                    val size = s.optLong("size", 0L).let { sz ->
                        if (sz > 0L) sz else s.optJSONObject("lfs")?.optLong("size", 0L) ?: 0L
                    }
                    val quant = extractQuantTag(fname)
                    val supported = isEngineSupportedQuant(quant)
                    val encodedName = fname.split("/").joinToString("/") {
                        URLEncoder.encode(it, "UTF-8").replace("+", "%20")
                    }
                    files.add(
                        HfModelFile(
                            repoId = repoId,
                            filename = fname,
                            sizeBytes = size,
                            quantTag = quant,
                            downloadUrl = "https://huggingface.co/$repoId/resolve/main/$encodedName",
                            supportedByEngine = supported
                        )
                    )
                }
                files.sortedWith(
                    compareByDescending<HfModelFile> { it.supportedByEngine }
                        .thenBy { it.sizeBytes }
                )
            }
        }
    }

    suspend fun searchGgufModels(query: String): Result<List<HfRepoSearchResult>> = withContext(Dispatchers.IO) {
        runCatching {
            val q = URLEncoder.encode(query.trim(), "UTF-8")
            val url = "https://huggingface.co/api/models?search=$q&filter=gguf&sort=downloads&direction=-1&limit=15"
            val req = Request.Builder()
                .url(url)
                .header("Accept", "application/json")
                .header("User-Agent", "dreX_AI/1.0 Android")
                .build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) error("HuggingFace Search HTTP ${resp.code}")
                val arr = JSONArray(resp.body?.string() ?: "[]")
                (0 until arr.length()).map { i ->
                    val o = arr.getJSONObject(i)
                    val id = o.optString("id")
                    val tagsArr = o.optJSONArray("tags") ?: JSONArray()
                    val tags = (0 until minOf(5, tagsArr.length())).map { tagsArr.getString(it) }
                    HfRepoSearchResult(
                        repoId = id,
                        author = id.substringBefore("/", "hf"),
                        downloads = o.optLong("downloads", 0L),
                        likes = o.optLong("likes", 0L),
                        tags = tags
                    )
                }
            }
        }
    }

    suspend fun downloadFile(
        file: HfModelFile,
        onProgress: (DownloadProgress) -> Unit
    ): Result<DownloadedModel> = withContext(Dispatchers.IO) {
        val safeName = file.filename.substringAfterLast("/")
        val targetFile = File(modelsDir, safeName)
        val partFile = File(modelsDir, "$safeName.part")
        var call: okhttp3.Call? = null
        val jobHandle = coroutineContext[Job]?.invokeOnCompletion {
            call?.cancel()
        }
        try {
            if (partFile.exists()) partFile.delete()

            val req = Request.Builder()
                .url(file.downloadUrl)
                .header("User-Agent", "dreX_AI/1.0 Android")
                .build()

            val activeCall = client.newCall(req)
            call = activeCall
            activeCall.execute().use { resp ->
                if (!resp.isSuccessful) error("Download failed (HTTP ${resp.code})")
                val body = resp.body ?: error("Empty download body")
                val total = if (body.contentLength() > 0) body.contentLength() else file.sizeBytes

                var downloaded = 0L
                val startNs = System.nanoTime()
                var lastEmitNs = startNs

                body.byteStream().use { input ->
                    FileOutputStream(partFile).use { output ->
                        val buf = ByteArray(64 * 1024)
                        while (true) {
                            if (!coroutineContext.isActive) {
                                error("Download cancelled")
                            }
                            val read = input.read(buf)
                            if (read <= 0) break
                            output.write(buf, 0, read)
                            downloaded += read
                            val nowNs = System.nanoTime()
                            if (nowNs - lastEmitNs >= 120_000_000L || downloaded == total) {
                                val elapsedSec = ((nowNs - startNs).coerceAtLeast(1L)) / 1_000_000_000.0
                                val mbps = (downloaded / (1024.0 * 1024.0)) / elapsedSec
                                onProgress(
                                    DownloadProgress(
                                        repoId = file.repoId,
                                        filename = safeName,
                                        bytesRead = downloaded,
                                        totalBytes = total,
                                        speedMbps = mbps
                                    )
                                )
                                lastEmitNs = nowNs
                            }
                        }
                        output.flush()
                    }
                }
            }

            if (targetFile.exists()) targetFile.delete()
            if (!partFile.renameTo(targetFile)) {
                error("Failed to finalize downloaded model file")
            }

            val metaFile = File(modelsDir, "$safeName.meta.json")
            val metaTmp = File(modelsDir, "$safeName.meta.json.tmp")
            metaTmp.writeText(JSONObject().apply {
                put("repoId", file.repoId)
                put("quantTag", file.quantTag)
                put("downloadedAtMs", System.currentTimeMillis())
            }.toString())
            if (!metaTmp.renameTo(metaFile)) {
                metaFile.writeText(metaTmp.readText())
                metaTmp.delete()
            }

            Result.success(
                DownloadedModel(
                    name = safeName,
                    repoId = file.repoId,
                    filePath = targetFile.absolutePath,
                    sizeBytes = targetFile.length(),
                    quantTag = file.quantTag,
                    downloadedAtMs = System.currentTimeMillis()
                )
            )
        } catch (ce: CancellationException) {
            partFile.delete()
            throw ce
        } catch (t: Throwable) {
            partFile.delete()
            Result.failure(t)
        } finally {
            jobHandle?.dispose()
        }
    }

    fun listDownloadedModels(): List<DownloadedModel> {
        val files = modelsDir.listFiles { f -> f.isFile && f.extension.equals("gguf", ignoreCase = true) }
            ?: return emptyList()
        return files.map { f ->
            val metaFile = File(modelsDir, "${f.name}.meta.json")
            val meta = if (metaFile.exists()) runCatching { JSONObject(metaFile.readText()) }.getOrNull() else null
            DownloadedModel(
                name = f.name,
                repoId = meta?.optString("repoId", "Local GGUF") ?: "Local GGUF",
                filePath = f.absolutePath,
                sizeBytes = f.length(),
                quantTag = meta?.optString("quantTag") ?: extractQuantTag(f.name),
                downloadedAtMs = meta?.optLong("downloadedAtMs", f.lastModified()) ?: f.lastModified()
            )
        }.sortedByDescending { it.downloadedAtMs }
    }

    fun deleteDownloadedModel(model: DownloadedModel) {
        File(model.filePath).delete()
        File("${model.filePath}.meta.json").delete()
    }

    companion object {
        fun extractQuantTag(filename: String): String {
            val upper = filename.uppercase()
            val regex = Regex("(IQ[1-4]_[0-9A-Z_]+|Q[2-8]_[0-9A-Z_]+|BF16|F16|FP16|F32)")
            return regex.find(upper)?.value ?: "GGUF"
        }

        fun isEngineSupportedQuant(quant: String): Boolean {
            val q = quant.uppercase()
            return q.startsWith("Q2_K") || q.startsWith("Q3_K") ||
                   q.startsWith("Q4_0") || q.startsWith("Q4_1") || q.startsWith("Q4_K") ||
                   q.startsWith("Q5_0") || q.startsWith("Q5_1") || q.startsWith("Q5_K") ||
                   q.startsWith("Q6_K") || q.startsWith("Q8_0") ||
                   q.startsWith("IQ2_XXS") || q.startsWith("IQ3_XXS") ||
                   q.startsWith("IQ4_NL") || q.startsWith("IQ4_XS") ||
                   q == "BF16" || q == "F16" || q == "FP16" || q == "F32"
        }
    }
}
