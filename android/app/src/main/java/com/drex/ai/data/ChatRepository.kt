package com.drex.ai.data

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

    /**
     * Builds a Qwen ChatML prompt preserving multi-turn conversation history,
     * trimming the oldest turns if needed so context stays within character/token budget.
     */
    fun buildChatMlPrompt(session: ChatSession, maxCharBudget: Int = 5500): String {
        val sysBlock = "<|im_start|>system\n${session.systemPrompt}<|im_end|>\n"
        val turns = mutableListOf<String>()
        for (msg in session.messages) {
            if (msg.role == MessageRole.ASSISTANT &&
                (msg.content.isBlank() || msg.content.startsWith("[Engine error:"))
            ) continue
            val roleTag = if (msg.role == MessageRole.USER) "user" else "assistant"
            turns.add("<|im_start|>$roleTag\n${msg.content}<|im_end|>\n")
        }

        // Keep newest turns within budget (always keep at least the latest user turn)
        val kept = ArrayDeque<String>()
        var totalChars = sysBlock.length + "<|im_start|>assistant\n".length
        for (i in turns.indices.reversed()) {
            val t = turns[i]
            if (kept.isNotEmpty() && totalChars + t.length > maxCharBudget) break
            kept.addFirst(t)
            totalChars += t.length
        }

        val sb = StringBuilder(totalChars + 32)
        sb.append(sysBlock)
        for (t in kept) sb.append(t)
        sb.append("<|im_start|>assistant\n")
        return sb.toString()
    }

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
