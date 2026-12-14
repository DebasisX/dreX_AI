package com.drex.ai.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.*
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.drex.ai.ui.DrexUiState
import com.drex.ai.ui.theme.DrexColors

@Composable
fun PeakModeScreen(
    state: DrexUiState,
    onTogglePeakMode: (Boolean) -> Unit,
    onRunProfiler: () -> Unit
) {
    val dev = state.deviceInfo
    val prof = state.tunedProfile
    val animProgress by animateFloatAsState(
        targetValue = state.profilerPercent / 100f,
        animationSpec = tween(250),
        label = "profProg"
    )

    LazyColumn(
        modifier = Modifier.fillMaxSize().background(DrexColors.BgPrimary),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        item {
            Text("Peak Performance Mode", style = MaterialTheme.typography.headlineSmall)
            Spacer(Modifier.height(4.dp))
            Text(
                "DREX v4 Hardware Profiler analyzes your SoC caches, P/E core throughput, DRAM bandwidth & Pack-B kernels to squeeze peak inference speed.",
                style = MaterialTheme.typography.bodyMedium
            )
        }

        // Peak Mode Master Toggle Card
        item {
            val accent = if (state.peakModeEnabled) DrexColors.EmeraldGood else DrexColors.BorderSubtle
            Surface(
                color = DrexColors.BgCard,
                shape = RoundedCornerShape(18.dp),
                border = androidx.compose.foundation.BorderStroke(1.dp, accent),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier
                        .background(
                            Brush.horizontalGradient(
                                listOf(
                                    if (state.peakModeEnabled) DrexColors.EmeraldGood.copy(alpha = 0.14f) else Color.Transparent,
                                    Color.Transparent
                                )
                            )
                        )
                        .padding(16.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            Icons.Rounded.RocketLaunch,
                            contentDescription = null,
                            tint = if (state.peakModeEnabled) DrexColors.EmeraldGood else DrexColors.TextSecondary,
                            modifier = Modifier.size(28.dp)
                        )
                        Spacer(Modifier.width(12.dp))
                        Column(modifier = Modifier.weight(1f)) {
                            Text("Peak Performance Mode", fontWeight = FontWeight.Bold, fontSize = 16.sp, color = DrexColors.TextPrimary)
                            Text(
                                if (state.peakModeEnabled) "Active: applying tuned profile, Pack-B & spin-wait threads"
                                else "Standard balanced execution",
                                fontSize = 12.sp,
                                color = DrexColors.TextSecondary
                            )
                        }
                        Switch(
                            checked = state.peakModeEnabled,
                            onCheckedChange = onTogglePeakMode,
                            enabled = !state.isProfiling && !state.isGenerating && !state.benchmarkRunning
                        )
                    }

                    Spacer(Modifier.height(14.dp))

                    AnimatedVisibility(visible = state.isProfiling) {
                        Column(modifier = Modifier.padding(bottom = 12.dp)) {
                            LinearProgressIndicator(
                                progress = { animProgress },
                                color = DrexColors.CyanPrimary,
                                trackColor = DrexColors.BgSurface,
                                modifier = Modifier.fillMaxWidth().height(7.dp).clip(RoundedCornerShape(4.dp))
                            )
                            Spacer(Modifier.height(6.dp))
                            Text(
                                "${state.profilerPercent}% • ${state.profilerStage}",
                                fontFamily = FontFamily.Monospace,
                                fontSize = 11.sp,
                                color = DrexColors.CyanPrimary
                            )
                        }
                    }

                    Button(
                        onClick = onRunProfiler,
                        enabled = !state.isProfiling && !state.isGenerating && !state.benchmarkRunning,
                        colors = ButtonDefaults.buttonColors(containerColor = DrexColors.CyanPrimary, contentColor = Color(0xFF042029)),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth().height(48.dp)
                    ) {
                        Icon(Icons.Rounded.Tune, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text(
                            if (state.isProfiling) "Tuning..." else "Auto Tune",
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }
        }

        // Detected Device Silicon
        item {
            Surface(
                color = DrexColors.BgCard,
                shape = RoundedCornerShape(16.dp),
                border = androidx.compose.foundation.BorderStroke(1.dp, DrexColors.BorderSubtle),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("Detected Device Silicon", style = MaterialTheme.typography.titleMedium)
                    TelemetryRow("Processor", dev.cpuModel)
                    TelemetryRow("Best ISA", dev.bestIsa)
                    TelemetryRow("Topology", "${dev.physicalCores} phys (${dev.pCores}P / ${dev.eCores}E) • ${dev.logicalCores} logical")
                    TelemetryRow("System RAM", "${dev.ramMb} MB")
                    TelemetryRow("Caches", "L1d ${dev.l1dKb}KB • L2 ${dev.l2Kb}KB • L3 ${dev.l3Kb}KB")
                    TelemetryRow(
                        "GPU Accelerator",
                        if (dev.gpuAvailable) "${dev.gpuName} (${dev.gpuBackend.uppercase()}, ${dev.gpuComputeUnits} CU)"
                        else dev.gpuName
                    )
                    TelemetryRow(
                        "NPU Accelerator",
                        if (dev.npuVtcmKb > 0) "${dev.npuName} (${dev.npuVtcmKb / 1024}MB VTCM • ${if (dev.npuAvailable) "Active" else "Detected"})"
                        else dev.npuName
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(top = 2.dp)) {
                        if (dev.hasNeon) BadgePill("NEON", DrexColors.CyanPrimary)
                        if (dev.hasDotProd) BadgePill("DOTPROD", DrexColors.CyanPrimary)
                        if (dev.hasI8mm) BadgePill("I8MM", DrexColors.EmeraldGood)
                        if (dev.hasBf16) BadgePill("BF16", DrexColors.IndigoAccent)
                        if (dev.gpuAvailable) BadgePill(dev.gpuBackend.uppercase(), DrexColors.EmeraldGood)
                        if (dev.npuAvailable) BadgePill("HTP NPU", DrexColors.IndigoAccent)
                        else if (dev.npuVtcmKb > 0) BadgePill("NPU READY", DrexColors.IndigoAccent)
                    }
                }
            }
        }

        // Autotuned Profile Results
        item {
            Surface(
                color = DrexColors.BgCard,
                shape = RoundedCornerShape(16.dp),
                border = androidx.compose.foundation.BorderStroke(
                    1.dp,
                    if (prof.exists) DrexColors.CyanPrimary.copy(alpha = 0.45f) else DrexColors.BorderSubtle
                ),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("drex_hw_profile.json", style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                        BadgePill(if (prof.exists) "TUNED" else "NOT PROFILED", if (prof.exists) DrexColors.EmeraldGood else DrexColors.AmberWarn)
                    }

                    if (!prof.exists) {
                        Text(
                            "Run the Hardware Profiler above to autotune microkernels (MRxNR), K-unroll, cache blocking (MC/KC), P:E speed ratio, DRAM bandwidth, and optimal decode threads for your exact phone.",
                            style = MaterialTheme.typography.bodyMedium
                        )
                    } else {
                        TelemetryRow("Peak BF16 GEMM", String.format("%.2f GFLOP/s", prof.peakGflops))
                        TelemetryRow("Peak Q8 VNNI GEMM", String.format("%.2f GFLOP/s", prof.vnniPeakGflops))
                        TelemetryRow("Cold-DRAM Bandwidth", String.format("%.2f GB/s", prof.memBwGbps))
                        TelemetryRow("GEMM Microkernel", "${prof.gemmMr}x${prof.gemmNr} (unroll=${prof.kUnroll})")
                        TelemetryRow("GEMV / Prefetch", "NR=${prof.gemvNr} • prefetch=${prof.prefetchBytes}B")
                        TelemetryRow("Cache Tiles", "MC=${prof.tileMc}, NC=${prof.tileNc}, KC=${prof.tileKc}")
                        TelemetryRow("Optimal Threads", "GEMM=${prof.optimalGemmThreads} • GEMV=${prof.optimalGemvThreads}")
                        TelemetryRow("Pack-B / VNNI / NoSleep", "pack_b=${prof.packB} • vnni=${prof.packVnni} • no_sleep=${prof.noSleep}")
                        TelemetryRow("E:P Speed Weight", String.format("%.2f • tier=%s", prof.eToPRatio, prof.machineTier))
                        if (prof.gpuName.isNotEmpty()) {
                            TelemetryRow("Fastest GPU Backend", "${prof.gpuBackend.uppercase()} (${prof.gpuName})")
                            TelemetryRow("GPU Peak FP16", String.format("%.1f GFLOP/s (WG %s)", prof.gpuPeakFp16Gflops, prof.gpuWg))
                            TelemetryRow("GPU Bandwidth", String.format("%.2f GB/s • launch %.0f µs", prof.gpuMemBwGbps, prof.gpuLaunchUs))
                        }
                        if (prof.aggCpuGpuGflops > 0.0) {
                            TelemetryRow("CPU+GPU Contended", String.format("%.1f GF/s • %.2f GB/s", prof.aggCpuGpuGflops, prof.aggCpuGpuBwGbps))
                        }
                        if (state.thermalHeadroom > 0f) {
                            TelemetryRow("Thermal Headroom", String.format("%.0f%% of throttle limit", state.thermalHeadroom * 100f))
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun TelemetryRow(label: String, value: String) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(16.dp),
            verticalAlignment = Alignment.Top
        ) {
            Text(
                text = label,
                fontSize = 13.sp,
                color = DrexColors.TextSecondary,
                modifier = Modifier.weight(0.42f)
            )
            Text(
                text = value,
                fontSize = 13.sp,
                fontWeight = FontWeight.Medium,
                fontFamily = FontFamily.Monospace,
                color = DrexColors.TextPrimary,
                textAlign = TextAlign.End,
                modifier = Modifier.weight(0.58f)
            )
        }
        Spacer(Modifier.height(8.dp))
        HorizontalDivider(color = DrexColors.BorderSubtle.copy(alpha = 0.45f), thickness = 0.5.dp)
    }
}
