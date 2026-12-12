package com.drex.ai

import android.os.Bundle
import android.system.Os
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.*
import androidx.compose.animation.core.tween
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.lifecycle.viewmodel.compose.viewModel
import com.drex.ai.ui.DrexViewModel
import com.drex.ai.ui.screens.BenchmarkScreen
import com.drex.ai.ui.screens.ChatScreen
import com.drex.ai.ui.screens.ModelsScreen
import com.drex.ai.ui.screens.PeakModeScreen
import com.drex.ai.ui.theme.DrexColors
import com.drex.ai.ui.theme.DrexTheme

enum class DrexTab(val label: String, val icon: ImageVector) {
    CHAT("Chat", Icons.Rounded.ChatBubbleOutline),
    MODELS("Models", Icons.Rounded.Hub),
    BENCHMARK("Benchmark", Icons.Rounded.Speed),
    PEAK("Peak Mode", Icons.Rounded.Bolt)
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Expose extracted APK nativeLibraryDir to Qualcomm Hexagon DSP FastRPC (libQnnHtpV79Skel.so)
        runCatching {
            val nativeDir = applicationInfo.nativeLibraryDir
            Os.setenv("ADSP_LIBRARY_PATH", "$nativeDir;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp", true)
            Os.setenv("LD_LIBRARY_PATH", "$nativeDir:/vendor/lib64:/system/vendor/lib64", true)
        }
        enableEdgeToEdge()
        setContent {
            DrexTheme {
                DreXApp()
            }
        }
    }
}

@Composable
fun DreXApp(vm: DrexViewModel = viewModel()) {
    val state by vm.ui.collectAsState()
    var currentTab by remember { mutableStateOf(DrexTab.CHAT) }
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(state.snackbarMessage) {
        val msg = state.snackbarMessage
        if (msg != null) {
            snackbarHostState.showSnackbar(msg, duration = SnackbarDuration.Short)
            vm.clearSnackbar()
        }
    }

    Scaffold(
        containerColor = DrexColors.BgPrimary,
        snackbarHost = { SnackbarHost(snackbarHostState) },
        bottomBar = {
            NavigationBar(containerColor = DrexColors.BgSurface) {
                DrexTab.entries.forEach { tab ->
                    val selected = currentTab == tab
                    NavigationBarItem(
                        selected = selected,
                        onClick = { currentTab = tab },
                        icon = { Icon(tab.icon, contentDescription = tab.label) },
                        label = { Text(tab.label) },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = DrexColors.CyanPrimary,
                            selectedTextColor = DrexColors.CyanPrimary,
                            indicatorColor = DrexColors.CyanPrimary.copy(alpha = 0.14f),
                            unselectedIconColor = DrexColors.TextMuted,
                            unselectedTextColor = DrexColors.TextMuted
                        )
                    )
                }
            }
        }
    ) { padding ->
        Box(modifier = Modifier.fillMaxSize().padding(padding).consumeWindowInsets(padding)) {
            AnimatedContent(
                targetState = currentTab,
                transitionSpec = {
                    (fadeIn(tween(220)) + slideInVertically(tween(220)) { it / 28 })
                        .togetherWith(fadeOut(tween(160)))
                },
                label = "tabNav"
            ) { tab ->
                when (tab) {
                    DrexTab.CHAT -> ChatScreen(
                        state = state,
                        onSendMessage = vm::sendMessage,
                        onStopGeneration = vm::stopGeneration,
                        onNewChat = vm::createNewChat,
                        onClearContext = vm::clearCurrentChatContext,
                        onSelectSession = vm::selectSession,
                        onDeleteSession = vm::deleteSession,
                        onNavigateToModels = { currentTab = DrexTab.MODELS },
                        onNavigateToPeak = { currentTab = DrexTab.PEAK }
                    )
                    DrexTab.MODELS -> ModelsScreen(
                        state = state,
                        onFetchRepoFiles = vm::fetchRepoFiles,
                        onDownloadFile = vm::downloadModelFile,
                        onCancelDownload = vm::cancelDownload,
                        onLoadModel = vm::loadModel,
                        onDeleteModel = vm::deleteModel,
                        onSearchQueryChange = vm::updateSearchQuery,
                        onSearchSubmit = vm::searchHuggingFace
                    )
                    DrexTab.BENCHMARK -> BenchmarkScreen(
                        state = state,
                        onRunBenchmark = vm::runBenchmark,
                        onNavigateToModels = { currentTab = DrexTab.MODELS },
                        onNavigateToPeak = { currentTab = DrexTab.PEAK }
                    )
                    DrexTab.PEAK -> PeakModeScreen(
                        state = state,
                        onTogglePeakMode = vm::togglePeakMode,
                        onRunProfiler = vm::runHardwareProfiler
                    )
                }
            }
        }
    }
}
