package com.drex.ai.data

import com.drex.ai.engine.DrexNativeEngine

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

class ChatRepository(private val rootDir: File) {
    private val chatsDir = File(rootDir, "chats").apply { mkdirs() }
    private val benchFile = File(rootDir, "benchmarks.json")
    private val prefsFile = File(rootDir, "prefs.json")

    private fun atomicWriteText(target: File, text: String) {
        val tmp = File(target.parentFile, "${target.name}.tmp")
        tmp.writeText(text)
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            target.writeText(text)
            tmp.delete()
        }
    }

    fun loadSessions(): List<ChatSession> {
        val files = chatsDir.listFiles { f -> f.isFile && f.extension == "json" } ?: return emptyList()
        return files.mapNotNull { runCatching { parseSession(it.readText()) }.getOrNull() }
            .sortedByDescending { it.updatedAtMs }
    }

    fun saveSession(session: ChatSession) {
        val file = File(chatsDir, "${session.id}.json")
        atomicWriteText(file, serializeSession(session).toString(2))
    }

    fun deleteSession(sessionId: String) {
        File(chatsDir, "$sessionId.json").delete()
    }

    fun buildChatPrompt(
        session: ChatSession,
        chatTemplate: String = "chatml",
        maxCharBudget: Int = 5500
    ): String {
        val sys = session.systemPrompt.trim()
        val rawMsgs = session.messages.filterNot {
            it.role == MessageRole.ASSISTANT &&
                (it.content.isBlank() || it.content.startsWith("[Engine error:"))
        }

        fun formatTurn(role: MessageRole, content: String, sysPrefix: String?): String =
            when (chatTemplate) {
                "llama3" -> {
                    val tag = if (role == MessageRole.USER) "user" else "assistant"
                    "<|start_header_id|>$tag<|end_header_id|>\n\n$content<|eot_id|>"
                }
                "phi" -> {
                    val tag = if (role == MessageRole.USER) "<|user|>" else "<|assistant|>"
                    "$tag$content<|end|>"
                }
                "gemma" -> {
                    val tag = if (role == MessageRole.USER) "user" else "model"
                    val body = if (!sysPrefix.isNullOrEmpty() && role == MessageRole.USER) "$sysPrefix\n\n$content" else content
                    "<start_of_turn>$tag\n$body<end_of_turn>\n"
                }
                "mistral" -> {
                    if (role == MessageRole.USER) {
                        val body = if (!sysPrefix.isNullOrEmpty()) "$sysPrefix\n\n$content" else content
                        "[INST] $body [/INST]"
                    } else {
                        "$content</s>"
                    }
                }
                "plain" -> {
                    val tag = if (role == MessageRole.USER) "User: " else "Assistant: "
                    "$tag$content\n"
                }
                else -> {
                    val tag = if (role == MessageRole.USER) "user" else "assistant"
                    "<|im_start|>$tag\n$content<|im_end|>\n"
                }
            }

        val header = when (chatTemplate) {
            "llama3" -> if (sys.isNotEmpty()) "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n$sys<|eot_id|>" else "<|begin_of_text|>"
            "phi" -> if (sys.isNotEmpty()) "<|system|>$sys<|end|>" else ""
            "gemma" -> "<bos>"
            "mistral" -> "<s>"
            "plain" -> if (sys.isNotEmpty()) "$sys\n\n" else ""
            else -> if (sys.isNotEmpty()) "<|im_start|>system\n$sys<|im_end|>\n" else ""
        }
        val footer = when (chatTemplate) {
            "llama3" -> "<|start_header_id|>assistant<|end_header_id|>\n\n"
            "phi" -> "<|assistant|>"
            "gemma" -> "<start_of_turn>model\n"
            "mistral" -> ""
            "plain" -> "Assistant:"
            else -> "<|im_start|>assistant\n"
        }

        // Keep newest turns within budget (always keep at least the latest user turn)
        val keptMsgs = ArrayDeque<ChatMessage>()
        var totalChars = header.length + footer.length
        for (i in rawMsgs.indices.reversed()) {
            val m = rawMsgs[i]
            val est = formatTurn(m.role, splitThinking(m.content).second, null).length
            if (keptMsgs.isNotEmpty() && totalChars + est > maxCharBudget) break
            keptMsgs.addFirst(m)
            totalChars += est
        }

        // Preferred: the loaded model's own chat template from the engine (exact per family, tested against HF;
        // also drops earlier turns' <think> reasoning). The Kotlin templates below are only a fallback.
        val native = runCatching {
            DrexNativeEngine.nativeFormatChat(
                sys,
                keptMsgs.map { if (it.role == MessageRole.USER) "user" else "assistant" }.toTypedArray(),
                keptMsgs.map { it.content }.toTypedArray()
            )
        }.getOrNull()
        if (!native.isNullOrEmpty()) return native

        val sb = StringBuilder(totalChars + sys.length + 32)
        sb.append(header)
        var sysPending = (chatTemplate == "gemma" || chatTemplate == "mistral") && sys.isNotEmpty()
        for (m in keptMsgs) {
            val useSys = if (sysPending && m.role == MessageRole.USER) {
                sysPending = false
                sys
            } else null
            val content = if (m.role == MessageRole.ASSISTANT) splitThinking(m.content).second else m.content
            sb.append(formatTurn(m.role, content, useSys))
        }
        sb.append(footer)
        return sb.toString()
    }

    fun buildChatMlPrompt(session: ChatSession, maxCharBudget: Int = 5500): String =
        buildChatPrompt(session, "chatml", maxCharBudget)

    fun loadBenchmarks(): List<BenchmarkResult> {
        if (!benchFile.exists()) return emptyList()
        return runCatching {
            val arr = JSONArray(benchFile.readText())
            (0 until arr.length()).map { idx ->
                val o = arr.getJSONObject(idx)
                BenchmarkResult(
                    id = o.optString("id"),
                    modelName = o.optString("modelName"),
                    inputTokens = o.optInt("inputTokens"),
                    outputTokens = o.optInt("outputTokens"),
                    ttftMs = o.optDouble("ttftMs"),
                    avgItlMs = o.optDouble("avgItlMs"),
                    p50ItlMs = o.optDouble("p50ItlMs"),
                    p95ItlMs = o.optDouble("p95ItlMs"),
                    minItlMs = o.optDouble("minItlMs"),
                    maxItlMs = o.optDouble("maxItlMs"),
                    prefillTokSec = o.optDouble("prefillTokSec"),
                    decodeTokSec = o.optDouble("decodeTokSec"),
                    totalMs = o.optDouble("totalMs"),
                    peakMode = o.optBoolean("peakMode"),
                    isa = o.optString("isa"),
                    threads = o.optInt("threads"),
                    timestampMs = o.optLong("timestampMs")
                )
            }
        }.getOrElse { emptyList() }
    }

    fun saveBenchmarks(list: List<BenchmarkResult>) {
        val arr = JSONArray()
        list.take(30).forEach { b ->
            arr.put(JSONObject().apply {
                put("id", b.id)
                put("modelName", b.modelName)
                put("inputTokens", b.inputTokens)
                put("outputTokens", b.outputTokens)
                put("ttftMs", b.ttftMs)
                put("avgItlMs", b.avgItlMs)
                put("p50ItlMs", b.p50ItlMs)
                put("p95ItlMs", b.p95ItlMs)
                put("minItlMs", b.minItlMs)
                put("maxItlMs", b.maxItlMs)
                put("prefillTokSec", b.prefillTokSec)
                put("decodeTokSec", b.decodeTokSec)
                put("totalMs", b.totalMs)
                put("peakMode", b.peakMode)
                put("isa", b.isa)
                put("threads", b.threads)
                put("timestampMs", b.timestampMs)
            })
        }
        atomicWriteText(benchFile, arr.toString(2))
    }

    fun loadPeakMode(): Boolean {
        if (!prefsFile.exists()) return false
        return runCatching { JSONObject(prefsFile.readText()).optBoolean("peakMode", false) }.getOrDefault(false)
    }

    fun savePeakMode(enabled: Boolean) {
        val obj = if (prefsFile.exists()) {
            runCatching { JSONObject(prefsFile.readText()) }.getOrElse { JSONObject() }
        } else JSONObject()
        obj.put("peakMode", enabled)
        atomicWriteText(prefsFile, obj.toString(2))
    }

    fun loadLastModelPath(): String {
        if (!prefsFile.exists()) return ""
        return runCatching { JSONObject(prefsFile.readText()).optString("lastModelPath", "") }.getOrDefault("")
    }

    fun saveLastModelPath(path: String) {
        val obj = if (prefsFile.exists()) {
            runCatching { JSONObject(prefsFile.readText()) }.getOrElse { JSONObject() }
        } else JSONObject()
        obj.put("lastModelPath", path)
        atomicWriteText(prefsFile, obj.toString(2))
    }

    private fun serializeSession(s: ChatSession): JSONObject = JSONObject().apply {
        put("id", s.id)
        put("title", s.title)
        put("systemPrompt", s.systemPrompt)
        put("updatedAtMs", s.updatedAtMs)
        put("messages", JSONArray().apply {
            s.messages.forEach { m ->
                put(JSONObject().apply {
                    put("id", m.id)
                    put("role", m.role.name)
                    put("content", m.content)
                    put("timestampMs", m.timestampMs)
                    if (m.metrics != null) {
                        put("metrics", JSONObject().apply {
                            put("ttftMs", m.metrics.ttftMs)
                            put("itlMs", m.metrics.itlMs)
                            put("prefillTokSec", m.metrics.prefillTokSec)
                            put("decodeTokSec", m.metrics.decodeTokSec)
                            put("promptTokens", m.metrics.promptTokens)
                            put("generatedTokens", m.metrics.generatedTokens)
                        })
                    }
                })
            }
        })
    }

    private fun parseSession(json: String): ChatSession {
        val o = JSONObject(json)
        val msgsArr = o.optJSONArray("messages") ?: JSONArray()
        val msgs = (0 until msgsArr.length()).map { i ->
            val mo = msgsArr.getJSONObject(i)
            val metObj = mo.optJSONObject("metrics")
            val met = if (metObj != null) {
                MessageMetrics(
                    ttftMs = metObj.optDouble("ttftMs"),
                    itlMs = metObj.optDouble("itlMs"),
                    prefillTokSec = metObj.optDouble("prefillTokSec"),
                    decodeTokSec = metObj.optDouble("decodeTokSec"),
                    promptTokens = metObj.optInt("promptTokens"),
                    generatedTokens = metObj.optInt("generatedTokens")
                )
            } else null
            ChatMessage(
                id = mo.optString("id"),
                role = runCatching { MessageRole.valueOf(mo.optString("role")) }.getOrDefault(MessageRole.USER),
                content = mo.optString("content"),
                timestampMs = mo.optLong("timestampMs"),
                metrics = met
            )
        }
        return ChatSession(
            id = o.optString("id"),
            title = o.optString("title", "New Chat"),
            systemPrompt = o.optString("systemPrompt", "You are dreX_AI, a helpful on-device AI assistant."),
            messages = msgs,
            updatedAtMs = o.optLong("updatedAtMs")
        )
    }
}
