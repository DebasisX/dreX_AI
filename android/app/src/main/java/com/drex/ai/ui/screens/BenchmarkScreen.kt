package com.drex.ai.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.drex.ai.data.BenchmarkResult
import com.drex.ai.ui.DrexUiState
import com.drex.ai.ui.theme.DrexColors

@Composable
fun BenchmarkScreen(
    state: DrexUiState,
    onRunBenchmark: (Int, Int) -> Unit,
    onNavigateToModels: () -> Unit,
    onNavigateToPeak: () -> Unit
) {
    var inputSizeText by remember { mutableStateOf("128") }
    var outputTokensText by remember { mutableStateOf("64") }

    val inputTokens = inputSizeText.toIntOrNull()?.coerceIn(1, 1792) ?: 128
    val outputTokens = outputTokensText.toIntOrNull()?.coerceIn(4, 256) ?: 64

    val latest = state.benchmarks.firstOrNull()
    val ttftText = if (state.benchmarkRunning) {
        if (state.benchLiveTtftMs > 0.0) String.format("%.1f", state.benchLiveTtftMs) else "--"
    } else {
        latest?.let { String.format("%.1f", it.ttftMs) } ?: "--"
    }
    val itlText = if (state.benchmarkRunning) {
        if (state.benchLiveItlMs > 0.0) String.format("%.2f", state.benchLiveItlMs) else "--"
    } else {
        latest?.let { String.format("%.2f", it.avgItlMs) } ?: "--"
    }
    val prefillTpsText = latest?.let { String.format("%.1f", it.prefillTokSec) } ?: "--"
    val decodeTpsText = latest?.let { String.format("%.1f", it.decodeTokSec) } ?: "--"

    LazyColumn(
        modifier = Modifier.fillMaxSize().background(DrexColors.BgPrimary),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        item {
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("Latency Benchmark", style = MaterialTheme.typography.headlineSmall)
                    Text("Measure TTFT & Inter-Token Latency", style = MaterialTheme.typography.bodyMedium)
                }
                Surface(
                    color = if (state.peakModeEnabled) DrexColors.EmeraldGood.copy(alpha = 0.16f) else DrexColors.BgCard,
                    shape = RoundedCornerShape(10.dp),
                    border = androidx.compose.foundation.BorderStroke(
                        1.dp,
                        if (state.peakModeEnabled) DrexColors.EmeraldGood.copy(alpha = 0.5f) else DrexColors.BorderSubtle
                    ),
                    modifier = Modifier.clickable { onNavigateToPeak() }
                ) {
                    Text(
                        text = if (state.peakModeEnabled) "PEAK ON" else "STANDARD",
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (state.peakModeEnabled) DrexColors.EmeraldGood else DrexColors.TextSecondary,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                    )
                }
            }
        }

        // Clean 2x2 Numbers Grid
        item {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                    NumberMetricCard(
                        label = "TTFT",
                        value = ttftText,
                        unit = "ms",
                        accent = DrexColors.CyanPrimary,
                        modifier = Modifier.weight(1f)
                    )
                    NumberMetricCard(
                        label = "ITL",
                        value = itlText,
                        unit = "ms/tok",
                        accent = DrexColors.IndigoAccent,
                        modifier = Modifier.weight(1f)
                    )
                }
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                    NumberMetricCard(
                        label = "Prefill Speed",
                        value = prefillTpsText,
                        unit = "tok/s",
                        accent = DrexColors.EmeraldGood,
                        modifier = Modifier.weight(1f)
                    )
                    NumberMetricCard(
                        label = "Decode Speed",
                        value = decodeTpsText,
                        unit = "tok/s",
                        accent = DrexColors.AmberWarn,
                        modifier = Modifier.weight(1f)
                    )
                }
            }
        }

        // Parameters Card
        item {
            Surface(
                color = DrexColors.BgCard,
                shape = RoundedCornerShape(16.dp),
                border = androidx.compose.foundation.BorderStroke(1.dp, DrexColors.BorderSubtle),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("Benchmark Parameters", style = MaterialTheme.typography.titleMedium)

                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                        OutlinedTextField(
                            value = inputSizeText,
                            onValueChange = { s -> inputSizeText = s.filter { it.isDigit() }.take(4) },
                            label = { Text("Input Size (tokens)") },
                            singleLine = true,
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.weight(1f)
                        )
                        OutlinedTextField(
                            value = outputTokensText,
                            onValueChange = { s -> outputTokensText = s.filter { it.isDigit() }.take(3) },
                            label = { Text("Output Tokens") },
                            singleLine = true,
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.weight(1f)
                        )
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        listOf(32, 128, 256, 512, 1024).forEach { preset ->
                            val selected = inputTokens == preset
                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(if (selected) DrexColors.CyanPrimary.copy(alpha = 0.2f) else DrexColors.BgSurface)
                                    .border(
                                        1.dp,
                                        if (selected) DrexColors.CyanPrimary else DrexColors.BorderSubtle,
                                        RoundedCornerShape(8.dp)
                                    )
                                    .clickable { inputSizeText = preset.toString() }
                                    .padding(vertical = 8.dp),
                                contentAlignment = Alignment.Center
                            ) {
                                Text(
                                    "$preset",
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = if (selected) DrexColors.CyanPrimary else DrexColors.TextSecondary
                                )
                            }
                        }
                    }

                    if (state.benchmarkRunning) {
                        Text(
                            text = "Decoding token ${state.benchStep} / ${state.benchTotal}...",
                            fontFamily = FontFamily.Monospace,
                            fontSize = 12.sp,
                            color = DrexColors.CyanPrimary
                        )
                    }

                    if (!state.activeModel.loaded) {
                        OutlinedButton(
                            onClick = onNavigateToModels,
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.fillMaxWidth().height(48.dp)
                        ) {
                            Text("Load a Model First", color = DrexColors.AmberWarn)
                        }
                    } else {
                        Button(
                            onClick = { onRunBenchmark(inputTokens, outputTokens) },
                            enabled = !state.benchmarkRunning && !state.isGenerating,
                            colors = ButtonDefaults.buttonColors(containerColor = DrexColors.CyanPrimary, contentColor = Color(0xFF042029)),
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.fillMaxWidth().height(48.dp)
                        ) {
                            Icon(Icons.Rounded.Speed, contentDescription = null)
                            Spacer(Modifier.width(8.dp))
                            Text(
                                if (state.benchmarkRunning) "Running..." else "Run Benchmark",
                                fontWeight = FontWeight.Bold
                            )
                        }
                    }
                }
            }
        }

        // Latest Run Numbers Table
        if (latest != null) {
            item {
                Surface(
                    color = DrexColors.BgCard,
                    shape = RoundedCornerShape(16.dp),
                    border = androidx.compose.foundation.BorderStroke(1.dp, DrexColors.BorderSubtle),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text("Latest Run Summary", style = MaterialTheme.typography.titleMedium)
                        MetricRow("Model", latest.modelName)
                        MetricRow("Tokens (In / Out)", "${latest.inputTokens} / ${latest.outputTokens}")
                        MetricRow("Median ITL (p50)", String.format("%.2f ms", latest.p50ItlMs))
                        MetricRow("p95 ITL", String.format("%.2f ms", latest.p95ItlMs))
                        MetricRow("Min / Max ITL", String.format("%.2f / %.2f ms", latest.minItlMs, latest.maxItlMs))
                        MetricRow("Total Time", String.format("%.0f ms", latest.totalMs))
                        MetricRow("Engine", "${latest.isa} • ${latest.threads}T • ${if (latest.peakMode) "PEAK" else "STD"}")
                    }
                }
            }
        }

        if (state.benchmarks.isNotEmpty()) {
            item {
                Text("Run History (${state.benchmarks.size})", style = MaterialTheme.typography.titleMedium)
            }
            items(state.benchmarks, key = { it.id }) { b ->
                BenchmarkHistoryCard(b)
            }
        }
    }
}

@Composable
private fun NumberMetricCard(
    label: String,
    value: String,
    unit: String,
    accent: Color,
    modifier: Modifier = Modifier
) {
    Surface(
        color = DrexColors.BgCard,
        shape = RoundedCornerShape(16.dp),
        border = androidx.compose.foundation.BorderStroke(1.dp, DrexColors.BorderSubtle),
        modifier = modifier
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Text(label, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = accent, maxLines = 1)
            Spacer(Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.Bottom) {
                Text(
                    text = value,
                    fontSize = 24.sp,
                    fontWeight = FontWeight.Bold,
                    fontFamily = FontFamily.Monospace,
                    color = DrexColors.TextPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Spacer(Modifier.width(5.dp))
                Text(
                    text = unit,
                    fontSize = 12.sp,
                    color = DrexColors.TextMuted,
                    maxLines = 1,
                    modifier = Modifier.padding(bottom = 3.dp)
                )
            }
        }
    }
}

@Composable
private fun MetricRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(label, fontSize = 13.sp, color = DrexColors.TextSecondary)
        Spacer(Modifier.width(12.dp))
        Text(
            text = value,
            fontSize = 13.sp,
            fontWeight = FontWeight.SemiBold,
            fontFamily = FontFamily.Monospace,
            color = DrexColors.TextPrimary,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
private fun BenchmarkHistoryCard(b: BenchmarkResult) {
    Surface(
        color = DrexColors.BgCard,
        shape = RoundedCornerShape(14.dp),
        border = androidx.compose.foundation.BorderStroke(1.dp, DrexColors.BorderSubtle),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    "${b.inputTokens} in → ${b.outputTokens} out",
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 13.sp,
                    color = DrexColors.TextPrimary
                )
                BadgePill(if (b.peakMode) "PEAK" else "STD", if (b.peakMode) DrexColors.EmeraldGood else DrexColors.TextMuted)
            }
            Text(
                String.format(
                    "TTFT %.1f ms • ITL %.2f ms • %.1f tok/s",
                    b.ttftMs,
                    b.avgItlMs,
                    b.decodeTokSec
                ),
                fontFamily = FontFamily.Monospace,
                fontSize = 12.sp,
                color = DrexColors.CyanPrimary
            )
            Text(b.modelName, fontSize = 11.sp, color = DrexColors.TextMuted, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}
