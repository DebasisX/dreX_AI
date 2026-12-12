package com.drex.ai.ui.screens

import androidx.compose.animation.*
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.drex.ai.data.*
import com.drex.ai.ui.DrexUiState
import com.drex.ai.ui.theme.DrexColors
import com.drex.ai.ui.theme.formatBytes

@Composable
fun ModelsScreen(
    state: DrexUiState,
    onFetchRepoFiles: (String) -> Unit,
    onDownloadFile: (HfModelFile) -> Unit,
    onCancelDownload: () -> Unit,
    onLoadModel: (String) -> Unit,
    onDeleteModel: (DownloadedModel) -> Unit,
    onSearchQueryChange: (String) -> Unit,
    onSearchSubmit: () -> Unit
) {
    var expandedRepo by remember { mutableStateOf(state.catalogModels.firstOrNull()?.repoId ?: "") }

    LazyColumn(
        modifier = Modifier.fillMaxSize().background(DrexColors.BgPrimary),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        item {
            Text("Models & HuggingFace Hub", style = MaterialTheme.typography.headlineSmall)
            Spacer(Modifier.height(4.dp))
            Text(
                "Models are downloaded on-demand directly from HuggingFace Hub — zero bloat bundled in APK.",
                style = MaterialTheme.typography.bodyMedium
            )
        }

        // Active download card
        if (state.downloadProgress != null) {
            item {
                val p = state.downloadProgress
                Surface(
                    color = DrexColors.BgCardElevated,
                    shape = RoundedCornerShape(16.dp),
                    border = androidx.compose.foundation.BorderStroke(1.dp, DrexColors.CyanPrimary.copy(alpha = 0.5f)),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Rounded.Downloading, contentDescription = null, tint = DrexColors.CyanPrimary)
                            Spacer(Modifier.width(8.dp))
                            Column(modifier = Modifier.weight(1f)) {
                                Text(p.filename, fontWeight = FontWeight.SemiBold, color = DrexColors.TextPrimary, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                Text(
                                    "${formatBytes(p.bytesRead)} / ${formatBytes(p.totalBytes)} • ${String.format("%.1f MB/s", p.speedMbps)}",
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 11.sp,
                                    color = DrexColors.TextSecondary
                                )
                            }
                            TextButton(onClick = onCancelDownload) {
                                Text("Cancel", color = DrexColors.RoseError)
                            }
                        }
                        Spacer(Modifier.height(8.dp))
                        LinearProgressIndicator(
                            progress = { p.fraction },
                            color = DrexColors.CyanPrimary,
                            trackColor = DrexColors.BgSurface,
                            modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(3.dp))
                        )
                    }
                }
            }
        }

        // Downloaded on device
        item {
            Text("On Device (${state.downloadedModels.size})", style = MaterialTheme.typography.titleMedium)
        }

        if (state.downloadedModels.isEmpty()) {
            item {
                Surface(
                    color = DrexColors.BgCard,
                    shape = RoundedCornerShape(14.dp),
                    border = androidx.compose.foundation.BorderStroke(1.dp, DrexColors.BorderSubtle),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        "No GGUF models downloaded yet. Pick a quant below from Qwen 2.5 0.5B Instruct.",
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.padding(14.dp)
                    )
                }
            }
        } else {
            items(state.downloadedModels, key = { it.filePath }) { dm ->
                val isActive = state.activeModel.loaded && state.activeModel.filePath == dm.filePath
                val isLoadingThis = state.activeModel.loading && !isActive
                Surface(
                    color = if (isActive) DrexColors.BgCardElevated else DrexColors.BgCard,
                    shape = RoundedCornerShape(16.dp),
                    border = androidx.compose.foundation.BorderStroke(
                        1.dp,
                        if (isActive) DrexColors.EmeraldGood.copy(alpha = 0.6f) else DrexColors.BorderSubtle
                    ),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier.padding(14.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(dm.name, fontWeight = FontWeight.SemiBold, color = DrexColors.TextPrimary, maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f, fill = false))
                                Spacer(Modifier.width(6.dp))
                                BadgePill(dm.quantTag, DrexColors.IndigoAccent)
                            }
                            Spacer(Modifier.height(4.dp))
                            Text(
                                "${formatBytes(dm.sizeBytes)} • ${dm.repoId}",
                                style = MaterialTheme.typography.labelSmall,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                        Spacer(Modifier.width(8.dp))
                        if (isActive) {
                            BadgePill("ACTIVE", DrexColors.EmeraldGood)
                        } else {
                            Button(
                                onClick = { onLoadModel(dm.filePath) },
                                enabled = !isLoadingThis && !state.isGenerating,
                                colors = ButtonDefaults.buttonColors(containerColor = DrexColors.CyanPrimary, contentColor = Color(0xFF042029)),
                                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                                shape = RoundedCornerShape(10.dp)
                            ) {
                                Text(if (isLoadingThis) "Loading..." else "Load", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                            }
                        }
                        IconButton(onClick = { onDeleteModel(dm) }) {
                            Icon(Icons.Rounded.DeleteOutline, contentDescription = "Delete", tint = DrexColors.TextMuted)
                        }
                    }
                }
            }
        }

        // Curated Models
        item {
            Spacer(Modifier.height(4.dp))
            Text("Packaged Catalog", style = MaterialTheme.typography.titleMedium)
        }

        items(state.catalogModels, key = { it.id }) { cat ->
            RepoExpandableCard(
                title = cat.name,
                subtitle = "${cat.paramsLabel} • ${cat.repoId}",
                description = cat.description,
                badge = cat.badge,
                expanded = expandedRepo == cat.repoId,
                files = state.repoFiles[cat.repoId],
                isLoading = state.loadingRepoIds.contains(cat.repoId),
                error = state.repoErrors[cat.repoId],
                downloadedNames = state.downloadedModels.map { it.name }.toSet(),
                onToggle = {
                    expandedRepo = if (expandedRepo == cat.repoId) "" else cat.repoId
                    if (state.repoFiles[cat.repoId] == null) onFetchRepoFiles(cat.repoId)
                },
                onRetry = { onFetchRepoFiles(cat.repoId) },
                onDownload = onDownloadFile
            )
        }

        // HuggingFace Search
        item {
            Spacer(Modifier.height(6.dp))
            Text("Browse More on HuggingFace (GGUF)", style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    value = state.searchQuery,
                    onValueChange = onSearchQueryChange,
                    placeholder = { Text("e.g. Qwen2.5-1.5B, Qwen3-0.6B...", color = DrexColors.TextMuted) },
                    singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedContainerColor = DrexColors.BgCard,
                        unfocusedContainerColor = DrexColors.BgCard,
                        focusedBorderColor = DrexColors.CyanPrimary,
                        unfocusedBorderColor = DrexColors.BorderSubtle
                    ),
                    modifier = Modifier.weight(1f)
                )
                Spacer(Modifier.width(8.dp))
                FilledIconButton(
                    onClick = onSearchSubmit,
                    enabled = !state.isSearching && state.searchQuery.isNotBlank(),
                    colors = IconButtonDefaults.filledIconButtonColors(containerColor = DrexColors.IndigoAccent),
                    modifier = Modifier.size(52.dp)
                ) {
                    if (state.isSearching) {
                        CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp, color = Color.White)
                    } else {
                        Icon(Icons.Rounded.Search, contentDescription = "Search", tint = Color.White)
                    }
                }
            }
            if (state.searchError != null) {
                Spacer(Modifier.height(6.dp))
                Text(state.searchError, color = DrexColors.RoseError, fontSize = 12.sp)
            }
        }

        items(state.searchResults, key = { it.repoId }) { res ->
            RepoExpandableCard(
                title = res.repoId.substringAfter("/"),
                subtitle = "${res.repoId} • ${res.downloads} downloads",
                description = "Tags: ${res.tags.joinToString(", ").ifEmpty { "gguf" }}",
                badge = "HF Hub",
                expanded = expandedRepo == res.repoId,
                files = state.repoFiles[res.repoId],
                isLoading = state.loadingRepoIds.contains(res.repoId),
                error = state.repoErrors[res.repoId],
                downloadedNames = state.downloadedModels.map { it.name }.toSet(),
                onToggle = {
                    expandedRepo = if (expandedRepo == res.repoId) "" else res.repoId
                    if (state.repoFiles[res.repoId] == null) onFetchRepoFiles(res.repoId)
                },
                onRetry = { onFetchRepoFiles(res.repoId) },
                onDownload = onDownloadFile
            )
        }
    }
}

@Composable
private fun RepoExpandableCard(
    title: String,
    subtitle: String,
    description: String,
    badge: String,
    expanded: Boolean,
    files: List<HfModelFile>?,
    isLoading: Boolean,
    error: String?,
    downloadedNames: Set<String>,
    onToggle: () -> Unit,
    onRetry: () -> Unit,
    onDownload: (HfModelFile) -> Unit
) {
    Surface(
        color = DrexColors.BgCard,
        shape = RoundedCornerShape(16.dp),
        border = androidx.compose.foundation.BorderStroke(1.dp, DrexColors.BorderSubtle),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth().clickable { onToggle() },
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(title, fontWeight = FontWeight.Bold, color = DrexColors.TextPrimary, fontSize = 16.sp)
                        Spacer(Modifier.width(8.dp))
                        BadgePill(badge, DrexColors.CyanPrimary)
                    }
                    Spacer(Modifier.height(2.dp))
                    Text(subtitle, style = MaterialTheme.typography.labelSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                Icon(
                    if (expanded) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                    contentDescription = null,
                    tint = DrexColors.TextSecondary
                )
            }

            Spacer(Modifier.height(6.dp))
            Text(description, style = MaterialTheme.typography.bodyMedium, fontSize = 13.sp)

            AnimatedVisibility(
                visible = expanded,
                enter = fadeIn() + expandVertically(),
                exit = fadeOut() + shrinkVertically()
            ) {
                Column(modifier = Modifier.padding(top = 12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    HorizontalDivider(color = DrexColors.BorderSubtle)
                    when {
                        isLoading -> {
                            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(vertical = 8.dp)) {
                                CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp, color = DrexColors.CyanPrimary)
                                Spacer(Modifier.width(10.dp))
                                Text("Fetching GGUF files from HuggingFace...", fontSize = 13.sp, color = DrexColors.TextSecondary)
                            }
                        }
                        error != null -> {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(error, color = DrexColors.RoseError, fontSize = 12.sp, modifier = Modifier.weight(1f))
                                TextButton(onClick = onRetry) { Text("Retry") }
                            }
                        }
                        files.isNullOrEmpty() -> {
                            Text("No .gguf files found in this repo.", fontSize = 12.sp, color = DrexColors.TextMuted)
                        }
                        else -> {
                            files.forEach { file ->
                                val already = downloadedNames.contains(file.filename.substringAfterLast("/"))
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(10.dp))
                                        .background(DrexColors.BgSurface)
                                        .padding(horizontal = 10.dp, vertical = 8.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Column(modifier = Modifier.weight(1f)) {
                                        Row(verticalAlignment = Alignment.CenterVertically) {
                                            Text(
                                                file.filename.substringAfterLast("/"),
                                                fontSize = 13.sp,
                                                fontWeight = FontWeight.Medium,
                                                color = DrexColors.TextPrimary,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis,
                                                modifier = Modifier.weight(1f, fill = false)
                                            )
                                            Spacer(Modifier.width(6.dp))
                                            BadgePill(
                                                file.quantTag,
                                                if (file.supportedByEngine) DrexColors.EmeraldGood else DrexColors.AmberWarn
                                            )
                                        }
                                        Text(
                                            "${formatBytes(file.sizeBytes)} • ${if (file.supportedByEngine) "DREX v3 Supported" else "Experimental quant"}",
                                            fontSize = 11.sp,
                                            color = DrexColors.TextMuted
                                        )
                                    }
                                    Spacer(Modifier.width(8.dp))
                                    if (already) {
                                        Icon(Icons.Rounded.CheckCircle, contentDescription = "Downloaded", tint = DrexColors.EmeraldGood)
                                    } else {
                                        FilledTonalButton(
                                            onClick = { onDownload(file) },
                                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                                            shape = RoundedCornerShape(8.dp)
                                        ) {
                                            Icon(Icons.Rounded.Download, contentDescription = null, modifier = Modifier.size(16.dp))
                                            Spacer(Modifier.width(4.dp))
                                            Text("Get", fontSize = 12.sp)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun BadgePill(text: String, color: Color) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .background(color.copy(alpha = 0.16f))
            .border(1.dp, color.copy(alpha = 0.45f), RoundedCornerShape(6.dp))
            .padding(horizontal = 6.dp, vertical = 2.dp)
    ) {
        Text(text, fontSize = 10.sp, fontWeight = FontWeight.Bold, color = color, fontFamily = FontFamily.Monospace)
    }
}
