package com.drex.ai.ui

import android.app.Application
import android.content.Context
import android.os.Build
import android.os.PowerManager
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.drex.ai.data.*
import com.drex.ai.engine.DrexNativeEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File

data class DrexUiState(
    val sessions: List<ChatSession> = emptyList(),
    val currentSessionId: String = "",
    val isGenerating: Boolean = false,
    val streamingText: String = "",
    val sampling: SamplingSettings = SamplingSettings(),
    /** 0 = no cap: generate until the model ends its turn, the user stops, or the context is full. */
    val maxNewTokens: Int = 0,

    val activeModel: ActiveModelState = ActiveModelState(),
    val catalogModels: List<CatalogModel> = emptyList(),
    val repoFiles: Map<String, List<HfModelFile>> = emptyMap(),
    val loadingRepoIds: Set<String> = emptySet(),
    val repoErrors: Map<String, String> = emptyMap(),
    val searchQuery: String = "",
    val searchResults: List<HfRepoSearchResult> = emptyList(),
    val isSearching: Boolean = false,
    val searchError: String? = null,
    val downloadedModels: List<DownloadedModel> = emptyList(),
    val downloadProgress: DownloadProgress? = null,

    val peakModeEnabled: Boolean = false,
    val deviceInfo: DeviceHardwareInfo = DeviceHardwareInfo(),
    val tunedProfile: TunedProfileInfo = TunedProfileInfo(),
    val isProfiling: Boolean = false,
    val profilerPercent: Int = 0,
    val profilerStage: String = "",
    val thermalHeadroom: Float = 0f,

    val benchmarkRunning: Boolean = false,
    val benchStep: Int = 0,
    val benchTotal: Int = 0,
    val benchLiveTtftMs: Double = 0.0,
    val benchLiveItlMs: Double = 0.0,
    val benchmarks: List<BenchmarkResult> = emptyList(),

    val snackbarMessage: String? = null
) {
    val currentSession: ChatSession?
        get() = sessions.firstOrNull { it.id == currentSessionId } ?: sessions.firstOrNull()
}

class DrexViewModel(app: Application) : AndroidViewModel(app) {

    private val repo = ChatRepository(app.filesDir)
    private val hfClient = HuggingFaceClient(File(app.filesDir, "models"))
    private val profileFile = File(app.filesDir, "drex_hw_profile.json")
    private val powerManager = app.getSystemService(Context.POWER_SERVICE) as? PowerManager

    private fun refreshThermalHeadroom() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val h = runCatching { powerManager?.getThermalHeadroom(10) ?: 0f }.getOrDefault(0f)
            if (!h.isNaN() && h >= 0f) {
                _ui.update { it.copy(thermalHeadroom = h) }
                runCatching { DrexNativeEngine.nativeSetThermalHeadroom(h) }
            }
        }
    }

    private val _ui = MutableStateFlow(DrexUiState())
    val ui: StateFlow<DrexUiState> = _ui.asStateFlow()

    private var downloadJob: Job? = null
    private var generationJob: Job? = null

    init {
        loadInitialState()
    }

    private fun loadInitialState() {
        _ui.update { it.copy(catalogModels = hfClient.curatedCatalog) }

        viewModelScope.launch(Dispatchers.IO) {
            val loadedSessions = repo.loadSessions().ifEmpty {
                val initial = ChatSession()
                repo.saveSession(initial)
                listOf(initial)
            }
            val peak = repo.loadPeakMode()
            val downloaded = hfClient.listDownloadedModels()
            val benches = repo.loadBenchmarks()

            _ui.update {
                it.copy(
                    sessions = loadedSessions,
                    currentSessionId = loadedSessions.first().id,
                    downloadedModels = downloaded,
                    peakModeEnabled = peak,
                    benchmarks = benches
                )
            }

            val devJson = runCatching { DrexNativeEngine.nativeGetDeviceInfo() }.getOrDefault("{}")
            val devInfo = parseDeviceInfo(devJson)
            val profJson = runCatching { DrexNativeEngine.nativeReadProfile(profileFile.absolutePath) }.getOrDefault("")
            val profInfo = parseProfileInfo(profJson)
            _ui.update { it.copy(deviceInfo = devInfo, tunedProfile = profInfo) }

            val lastPath = repo.loadLastModelPath()
            if (lastPath.isNotEmpty() && File(lastPath).exists()) {
                loadModelInternal(lastPath, peak)
            }
        }

        hfClient.curatedCatalog.forEach { fetchRepoFiles(it.repoId) }
    }

    fun clearSnackbar() {
        _ui.update { it.copy(snackbarMessage = null) }
    }

    private fun showSnackbar(msg: String) {
        _ui.update { it.copy(snackbarMessage = msg) }
    }

    // =========================================================================
    // Chat & Context Persistence
    // =========================================================================

    fun selectSession(sessionId: String) {
        if (_ui.value.isGenerating) return
        _ui.update { it.copy(currentSessionId = sessionId) }
    }

    fun createNewChat() {
        if (_ui.value.isGenerating) return
        val session = ChatSession()
        _ui.update {
            it.copy(
                sessions = listOf(session) + it.sessions,
                currentSessionId = session.id
            )
        }
        viewModelScope.launch(Dispatchers.IO) { repo.saveSession(session) }
    }

    fun clearCurrentChatContext() {
        if (_ui.value.isGenerating) return
        val cur = _ui.value.currentSession ?: return
        val updated = cur.copy(
            title = "New Chat",
            messages = emptyList(),
            updatedAtMs = System.currentTimeMillis()
        )
        replaceSession(updated)
        showSnackbar("Conversation context cleared")
        viewModelScope.launch(Dispatchers.IO) { repo.saveSession(updated) }
    }

    fun deleteSession(sessionId: String) {
        if (_ui.value.isGenerating) return
        val filtered = _ui.value.sessions.filterNot { it.id == sessionId }
        val fresh = if (filtered.isEmpty()) ChatSession() else null
        val remaining = fresh?.let { listOf(it) } ?: filtered
        val nextId = if (_ui.value.currentSessionId == sessionId) remaining.first().id else _ui.value.currentSessionId
        _ui.update { it.copy(sessions = remaining, currentSessionId = nextId) }
        viewModelScope.launch(Dispatchers.IO) {
            repo.deleteSession(sessionId)
            if (fresh != null) repo.saveSession(fresh)
        }
    }

    fun setTemperature(temp: Float) {
        _ui.update { it.copy(sampling = it.sampling.copy(temperature = temp)) }
    }

    fun sendMessage(userText: String) {
        val text = userText.trim()
        if (text.isEmpty() || _ui.value.isGenerating) return
        if (!_ui.value.activeModel.loaded) {
            showSnackbar("Download and load a model in the Models tab first")
            return
        }

        val cur = _ui.value.currentSession ?: return
        val newTitle = if (cur.messages.isEmpty()) text.take(42) else cur.title
        val userMsg = ChatMessage(role = MessageRole.USER, content = text)
        val withUser = cur.copy(
            title = newTitle,
            messages = cur.messages + userMsg,
            updatedAtMs = System.currentTimeMillis()
        )
        replaceSession(withUser)

        // Keep history within about half the context (~3 chars per token); the rest is room for the reply.
        val ctx = _ui.value.activeModel.maxSeqLen
        val prompt = repo.buildChatPrompt(withUser, _ui.value.activeModel.chatTemplate, maxCharBudget = ctx / 2 * 3)
        val sp = _ui.value.sampling
        val maxNew = _ui.value.maxNewTokens

        _ui.update { it.copy(isGenerating = true, streamingText = "") }

        generationJob = viewModelScope.launch(Dispatchers.IO) {
            repo.saveSession(withUser)
            refreshThermalHeadroom()
            val acc = StringBuilder()
            val resJson = DrexNativeEngine.nativeGenerateChat(
                prompt = prompt,
                maxNewTokens = maxNew,
                temperature = sp.temperature,
                topK = sp.topK,
                topP = sp.topP,
                minP = sp.minP,
                repeatPenalty = sp.repeatPenalty,
                repeatLastN = sp.repeatLastN,
                presencePenalty = sp.presencePenalty,
                frequencyPenalty = sp.frequencyPenalty,
                callback = DrexNativeEngine.TokenCallback { piece ->
                    acc.append(piece)
                    _ui.update { it.copy(streamingText = acc.toString()) }
                }
            )
            val parsed = runCatching { JSONObject(resJson) }.getOrNull()
            val ok = parsed?.optBoolean("ok", false) ?: false
            val finalReply = acc.toString().trim().ifEmpty {
                if (!ok) "[Engine error: ${parsed?.optString("error", "unknown")}]" else "..."
            }
            val metrics = if (ok && parsed != null) {
                MessageMetrics(
                    ttftMs = parsed.optDouble("ttftMs"),
                    itlMs = parsed.optDouble("itlMs"),
                    prefillTokSec = parsed.optDouble("prefillTokSec"),
                    decodeTokSec = parsed.optDouble("decodeTokSec"),
                    promptTokens = parsed.optInt("promptTokens"),
                    generatedTokens = parsed.optInt("generatedTokens")
                )
            } else null

            val assistantMsg = ChatMessage(
                role = MessageRole.ASSISTANT,
                content = finalReply,
                metrics = metrics
            )
            val latestSession = _ui.value.sessions.firstOrNull { it.id == withUser.id } ?: withUser
            val finalized = latestSession.copy(
                messages = latestSession.messages + assistantMsg,
                updatedAtMs = System.currentTimeMillis()
            )
            repo.saveSession(finalized)
            withContext(Dispatchers.Main) {
                replaceSession(finalized)
                _ui.update { it.copy(isGenerating = false, streamingText = "") }
                if (parsed?.optString("stopReason") == "context_full") {
                    showSnackbar("Context window full (${parsed.optInt("maxSeqLen")} tokens). Clear the context or start a new chat to continue.")
                }
            }
        }
    }

    fun stopGeneration() {
        DrexNativeEngine.nativeStopGeneration()
    }

    private fun replaceSession(updated: ChatSession) {
        _ui.update { state ->
            val list = state.sessions.map { if (it.id == updated.id) updated else it }
                .sortedByDescending { it.updatedAtMs }
            state.copy(sessions = list)
        }
    }

    // =========================================================================
    // HuggingFace Discovery, Downloads & Model Loading
    // =========================================================================

    fun fetchRepoFiles(repoId: String) {
        _ui.update {
            it.copy(
                loadingRepoIds = it.loadingRepoIds + repoId,
                repoErrors = it.repoErrors - repoId
            )
        }
        viewModelScope.launch {
            val result = hfClient.fetchRepoFiles(repoId)
            _ui.update { state ->
                val nextLoading = state.loadingRepoIds - repoId
                result.fold(
                    onSuccess = { files ->
                        state.copy(
                            loadingRepoIds = nextLoading,
                            repoFiles = state.repoFiles + (repoId to files)
                        )
                    },
                    onFailure = { err ->
                        state.copy(
                            loadingRepoIds = nextLoading,
                            repoErrors = state.repoErrors + (repoId to (err.message ?: "Failed to query HuggingFace"))
                        )
                    }
                )
            }
        }
    }

    fun updateSearchQuery(q: String) {
        _ui.update { it.copy(searchQuery = q) }
    }

    fun searchHuggingFace() {
        val q = _ui.value.searchQuery.trim()
        if (q.isEmpty()) return
        _ui.update { it.copy(isSearching = true, searchError = null) }
        viewModelScope.launch {
            val res = hfClient.searchGgufModels(q)
            _ui.update { state ->
                res.fold(
                    onSuccess = { list -> state.copy(isSearching = false, searchResults = list) },
                    onFailure = { err -> state.copy(isSearching = false, searchError = err.message ?: "Search failed") }
                )
            }
        }
    }

    fun downloadModelFile(file: HfModelFile) {
        if (_ui.value.downloadProgress != null) {
            showSnackbar("Another download is already in progress")
            return
        }
        downloadJob = viewModelScope.launch {
            _ui.update {
                it.copy(
                    downloadProgress = DownloadProgress(
                        repoId = file.repoId,
                        filename = file.filename.substringAfterLast("/"),
                        bytesRead = 0L,
                        totalBytes = file.sizeBytes,
                        speedMbps = 0.0
                    )
                )
            }
            val result = hfClient.downloadFile(file) { prog ->
                _ui.update { it.copy(downloadProgress = prog) }
            }
            result.fold(
                onSuccess = { downloaded ->
                    _ui.update {
                        it.copy(
                            downloadProgress = null,
                            downloadedModels = hfClient.listDownloadedModels()
                        )
                    }
                    showSnackbar("Downloaded ${downloaded.name} — loading...")
                    loadModel(downloaded.filePath)
                },
                onFailure = { err ->
                    _ui.update { it.copy(downloadProgress = null) }
                    showSnackbar("Download failed: ${err.message}")
                }
            )
        }
    }

    fun cancelDownload() {
        downloadJob?.cancel()
        downloadJob = null
        _ui.update { it.copy(downloadProgress = null) }
        showSnackbar("Download cancelled")
    }

    fun deleteModel(model: DownloadedModel) {
        val st = _ui.value
        if (st.activeModel.loading || ((st.isGenerating || st.benchmarkRunning) && st.activeModel.filePath == model.filePath)) {
            showSnackbar("Stop active inference before deleting the active model")
            return
        }
        val wasActive = st.activeModel.filePath == model.filePath
        viewModelScope.launch(Dispatchers.IO) {
            if (wasActive) {
                DrexNativeEngine.nativeUnloadModel()
            }
            hfClient.deleteDownloadedModel(model)
            val remaining = hfClient.listDownloadedModels()
            withContext(Dispatchers.Main) {
                _ui.update {
                    it.copy(
                        activeModel = if (wasActive) ActiveModelState() else it.activeModel,
                        downloadedModels = remaining
                    )
                }
                showSnackbar("Deleted ${model.name}")
            }
        }
    }

    fun loadModel(filePath: String) {
        val st = _ui.value
        if (st.isGenerating || st.benchmarkRunning || st.activeModel.loading || st.isProfiling) {
            showSnackbar("Wait for current inference/loading to finish before switching models")
            return
        }
        viewModelScope.launch(Dispatchers.IO) {
            loadModelInternal(filePath, st.peakModeEnabled)
        }
    }

    private suspend fun loadModelInternal(filePath: String, peakMode: Boolean) {
        _ui.update { it.copy(activeModel = it.activeModel.copy(loading = true, error = null)) }
        val resJson = DrexNativeEngine.nativeLoadModel(
            modelPath = filePath,
            profilePath = profileFile.absolutePath,
            peakMode = peakMode,
            maxSeqLen = 0  // auto: model's context length within the device's RAM budget
        )
        val obj = runCatching { JSONObject(resJson) }.getOrNull()
        val ok = obj?.optBoolean("ok", false) ?: false
        if (ok && obj != null) {
            repo.saveLastModelPath(filePath)
        }
        withContext(Dispatchers.Main) {
            if (ok && obj != null) {
                _ui.update {
                    it.copy(
                        activeModel = ActiveModelState(
                            loaded = true,
                            loading = false,
                            modelName = obj.optString("modelName"),
                            filePath = filePath,
                            arch = obj.optString("arch"),
                            vocabSize = obj.optInt("vocabSize"),
                            isa = obj.optString("isa"),
                            threads = obj.optInt("threads"),
                            gemvThreads = obj.optInt("gemvThreads"),
                            packB = obj.optBoolean("packB"),
                            peakMode = obj.optBoolean("peakMode"),
                            chatTemplate = obj.optString("chatTemplate", "chatml"),
                            maxSeqLen = obj.optInt("maxSeqLen", 2048)
                        ),
                        sampling = SamplingSettings.forModel(
                            obj.optString("arch"), obj.optString("chatTemplate", "chatml")
                        ).withModelValues(obj.optJSONObject("generation"))
                    )
                }
            } else {
                val err = obj?.optString("error", "Unknown load error") ?: "Unknown load error"
                _ui.update {
                    it.copy(activeModel = ActiveModelState(loaded = false, loading = false, error = err))
                }
                showSnackbar("Load failed: $err")
            }
        }
    }

    // =========================================================================
    // Peak Performance Mode & Hardware Profiler
    // =========================================================================

    fun togglePeakMode(enabled: Boolean) {
        _ui.update { it.copy(peakModeEnabled = enabled) }
        if (enabled && !_ui.value.tunedProfile.exists) {
            showSnackbar("Peak Mode enabled — run the Hardware Profiler below for maximum tuning!")
        }
        val activePath = _ui.value.activeModel.filePath
        val shouldReload = _ui.value.activeModel.loaded && activePath.isNotEmpty() && !_ui.value.isGenerating
        viewModelScope.launch(Dispatchers.IO) {
            repo.savePeakMode(enabled)
            if (shouldReload) {
                loadModelInternal(activePath, enabled)
            }
        }
    }

    fun runHardwareProfiler() {
        if (_ui.value.isProfiling || _ui.value.isGenerating || _ui.value.benchmarkRunning || _ui.value.activeModel.loading) return
        _ui.update {
            it.copy(
                isProfiling = true,
                profilerPercent = 0,
                profilerStage = "Starting DREX v4 device profiler..."
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
            val json = DrexNativeEngine.nativeRunProfiler(
                profileFile.absolutePath,
                DrexNativeEngine.ProfilerCallback { pct, stage ->
                    _ui.update { it.copy(profilerPercent = pct, profilerStage = stage) }
                }
            )
            val parsed = parseProfileInfo(json)
            repo.savePeakMode(true)
            withContext(Dispatchers.Main) {
                _ui.update {
                    it.copy(
                        isProfiling = false,
                        profilerPercent = 100,
                        tunedProfile = parsed,
                        peakModeEnabled = true
                    )
                }
                showSnackbar("Hardware profile tuned & Peak Mode activated!")
            }
            val activePath = _ui.value.activeModel.filePath
            if (_ui.value.activeModel.loaded && activePath.isNotEmpty()) {
                loadModelInternal(activePath, true)
            }
        }
    }

    // =========================================================================
    // Benchmark (TTFT & ITL)
    // =========================================================================

    fun runBenchmark(inputTokens: Int, outputTokens: Int) {
        if (_ui.value.benchmarkRunning || _ui.value.isGenerating) return
        if (!_ui.value.activeModel.loaded) {
            showSnackbar("Load a model first to run the benchmark")
            return
        }
        _ui.update {
            it.copy(
                benchmarkRunning = true,
                benchStep = 0,
                benchTotal = outputTokens,
                benchLiveTtftMs = 0.0,
                benchLiveItlMs = 0.0
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
            val resJson = DrexNativeEngine.nativeRunBenchmark(
                inputTokens = inputTokens,
                outputTokens = outputTokens,
                callback = DrexNativeEngine.BenchmarkCallback { step, total, ttft, avgItl ->
                    _ui.update {
                        it.copy(
                            benchStep = step,
                            benchTotal = total,
                            benchLiveTtftMs = ttft,
                            benchLiveItlMs = avgItl
                        )
                    }
                }
            )
            val obj = runCatching { JSONObject(resJson) }.getOrNull()
            val ok = obj?.optBoolean("ok", false) ?: false
            withContext(Dispatchers.Main) {
                if (ok && obj != null) {
                    val result = BenchmarkResult(
                        modelName = _ui.value.activeModel.modelName,
                        inputTokens = obj.optInt("inputTokens"),
                        outputTokens = obj.optInt("outputTokens"),
                        ttftMs = obj.optDouble("ttftMs"),
                        avgItlMs = obj.optDouble("avgItlMs"),
                        p50ItlMs = obj.optDouble("p50ItlMs"),
                        p95ItlMs = obj.optDouble("p95ItlMs"),
                        minItlMs = obj.optDouble("minItlMs"),
                        maxItlMs = obj.optDouble("maxItlMs"),
                        prefillTokSec = obj.optDouble("prefillTokSec"),
                        decodeTokSec = obj.optDouble("decodeTokSec"),
                        totalMs = obj.optDouble("totalMs"),
                        peakMode = obj.optBoolean("peakMode"),
                        isa = obj.optString("isa"),
                        threads = obj.optInt("threads")
                    )
                    val updatedList = listOf(result) + _ui.value.benchmarks
                    withContext(Dispatchers.IO) { repo.saveBenchmarks(updatedList) }
                    _ui.update { it.copy(benchmarkRunning = false, benchmarks = updatedList) }
                } else {
                    _ui.update { it.copy(benchmarkRunning = false) }
                    showSnackbar("Benchmark failed: ${obj?.optString("error", "unknown")}")
                }
            }
        }
    }

    // =========================================================================
    // JSON Parsers
    // =========================================================================

    private fun parseDeviceInfo(json: String): DeviceHardwareInfo {
        val o = runCatching { JSONObject(json) }.getOrNull() ?: return DeviceHardwareInfo()
        return DeviceHardwareInfo(
            cpuVendor = o.optString("cpuVendor", "ARM"),
            cpuModel = o.optString("cpuModel", "ARM64 SoC"),
            bestIsa = o.optString("bestIsa", "neon_i8mm"),
            physicalCores = o.optInt("physicalCores", 8),
            logicalCores = o.optInt("logicalCores", 8),
            pCores = o.optInt("pCores", 2),
            eCores = o.optInt("eCores", 6),
            ramMb = o.optLong("ramMb", 0),
            l1dKb = o.optInt("l1dKb", 64),
            l2Kb = o.optInt("l2Kb", 512),
            l3Kb = o.optInt("l3Kb", 8192),
            hasNeon = o.optBoolean("hasNeon", true),
            hasDotProd = o.optBoolean("hasDotProd", false),
            hasI8mm = o.optBoolean("hasI8mm", false),
            hasBf16 = o.optBoolean("hasBf16", false),
            hasSve = o.optBoolean("hasSve", false),
            hasSve2 = o.optBoolean("hasSve2", false),
            gpuName = o.optString("gpuName", "None detected"),
            gpuBackend = o.optString("gpuBackend", "none"),
            gpuAvailable = o.optBoolean("gpuAvailable", false),
            gpuComputeUnits = o.optInt("gpuComputeUnits", 0),
            gpuMemMb = o.optLong("gpuMemMb", 0),
            npuName = o.optString("npuName", "None detected"),
            npuStatus = o.optString("npuStatus", "not_detected"),
            npuAvailable = o.optBoolean("npuAvailable", false),
            npuVtcmKb = o.optInt("npuVtcmKb", 0)
        )
    }

    private fun parseProfileInfo(json: String): TunedProfileInfo {
        if (json.isBlank()) return TunedProfileInfo(exists = false)
        val o = runCatching { JSONObject(json) }.getOrNull() ?: return TunedProfileInfo(exists = false)

        var gpuName = ""
        var gpuBackend = ""
        var gpuFp16 = 0.0
        var gpuBw = 0.0
        var gpuLaunch = 0.0
        var gpuWg = ""
        var bestGpuScore = -1.0
        val accArr = o.optJSONArray("accelerators")
        if (accArr != null) {
            for (i in 0 until accArr.length()) {
                val a = accArr.optJSONObject(i) ?: continue
                if (a.optString("device_class") == "gpu" && a.optBoolean("available", false)) {
                    val fp16 = a.optDouble("peak_fp16_gflops", 0.0)
                    val bw = a.optDouble("mem_bw_gbps", 0.0)
                    val score = fp16 + bw * 10.0
                    if (score > bestGpuScore) {
                        bestGpuScore = score
                        gpuName = a.optString("name", "")
                        gpuBackend = a.optString("backend", "")
                        gpuFp16 = fp16
                        gpuBw = bw
                        gpuLaunch = a.optDouble("launch_latency_us", 0.0)
                        gpuWg = "${a.optInt("wg_x", 16)}x${a.optInt("wg_y", 16)}"
                    }
                }
            }
        }
        var aggGf = 0.0
        var aggBw = 0.0
        val cmArr = o.optJSONArray("contention_matrix")
        if (cmArr != null) {
            for (i in 0 until cmArr.length()) {
                val ce = cmArr.optJSONObject(i) ?: continue
                if (ce.optInt("subset_mask") == 3) {
                    aggGf = ce.optDouble("aggregate_gflops", 0.0)
                    aggBw = ce.optDouble("aggregate_bw_gbps", 0.0)
                    break
                }
            }
        }

        return TunedProfileInfo(
            exists = true,
            bestIsa = o.optString("best_isa", "neon_i8mm"),
            peakGflops = o.optDouble("peak_gflops", 0.0),
            vnniPeakGflops = o.optDouble("vnni_peak_gflops", 0.0),
            memBwGbps = o.optDouble("mem_bw_gbps", 0.0),
            gemmMr = o.optInt("gemm_mr", 4),
            gemmNr = o.optInt("gemm_nr", 4),
            gemvNr = o.optInt("gemv_nr", 4),
            kUnroll = o.optInt("k_unroll", 2),
            tileMc = o.optInt("tile_mc", 64),
            tileNc = o.optInt("tile_nc", 256),
            tileKc = o.optInt("tile_kc", 256),
            prefetchBytes = o.optInt("prefetch_distance_bytes", 256),
            packB = o.optBoolean("pack_b", false),
            packVnni = o.optBoolean("pack_vnni", false),
            noSleep = o.optBoolean("no_sleep", true),
            optimalGemvThreads = o.optInt("optimal_gemv_threads", 0),
            optimalGemmThreads = o.optInt("optimal_gemm_threads", 0),
            eToPRatio = o.optDouble("e_to_p_ratio", 0.6),
            machineTier = o.optString("machine_tier", "mid_range"),
            ridgeAiQ8 = o.optDouble("ridge_ai_q8", 0.0),
            gpuName = gpuName,
            gpuBackend = gpuBackend,
            gpuPeakFp16Gflops = gpuFp16,
            gpuMemBwGbps = gpuBw,
            gpuLaunchUs = gpuLaunch,
            gpuWg = gpuWg,
            aggCpuGpuGflops = aggGf,
            aggCpuGpuBwGbps = aggBw
        )
    }
}
