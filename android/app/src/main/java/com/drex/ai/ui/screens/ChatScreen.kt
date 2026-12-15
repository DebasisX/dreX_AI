package com.drex.ai.ui.screens

import androidx.compose.animation.*
import androidx.compose.animation.core.*
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.drex.ai.data.ChatMessage
import com.drex.ai.data.MessageRole
import com.drex.ai.data.splitThinking
import com.drex.ai.ui.DrexUiState
import com.drex.ai.ui.theme.DrexColors
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(
    state: DrexUiState,
    onSendMessage: (String) -> Unit,
    onStopGeneration: () -> Unit,
    onNewChat: () -> Unit,
    onClearContext: () -> Unit,
    onSelectSession: (String) -> Unit,
    onDeleteSession: (String) -> Unit,
    onNavigateToModels: () -> Unit,
    onNavigateToPeak: () -> Unit
) {
    val drawerState = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    var inputText by remember { mutableStateOf("") }
    val listState = rememberLazyListState()
    val session = state.currentSession
    var autoScrollEnabled by remember { mutableStateOf(true) }

    LaunchedEffect(listState.isScrollInProgress, listState.canScrollForward) {
        if (listState.isScrollInProgress && listState.canScrollForward) {
            autoScrollEnabled = false
        } else if (!listState.canScrollForward) {
            autoScrollEnabled = true
        }
    }

    LaunchedEffect(session?.messages?.size, state.streamingText) {
        val total = (session?.messages?.size ?: 0) + if (state.isGenerating) 1 else 0
        if (total > 0 && autoScrollEnabled && !listState.isScrollInProgress) {
            listState.scrollToItem(index = total - 1, scrollOffset = 100_000)
        }
    }

    val imeBottom = WindowInsets.ime.getBottom(LocalDensity.current)
    LaunchedEffect(imeBottom) {
        if (imeBottom > 0 && autoScrollEnabled) {
            val total = (session?.messages?.size ?: 0) + if (state.isGenerating) 1 else 0
            if (total > 0) {
                listState.scrollToItem(index = total - 1, scrollOffset = 100_000)
            }
        }
    }

    ModalNavigationDrawer(
        drawerState = drawerState,
        drawerContent = {
            ModalDrawerSheet(
                drawerContainerColor = DrexColors.BgSurface,
                modifier = Modifier.width(300.dp)
            ) {
                Column(modifier = Modifier.fillMaxSize().padding(16.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text("Saved Contexts", style = MaterialTheme.typography.titleMedium)
                        FilledTonalIconButton(onClick = {
                            onNewChat()
                            scope.launch { drawerState.close() }
                        }) {
                            Icon(Icons.Rounded.Add, contentDescription = "New Chat")
                        }
                    }
                    Spacer(Modifier.height(12.dp))
                    LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        items(state.sessions, key = { it.id }) { s ->
                            val selected = s.id == session?.id
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(if (selected) DrexColors.BgCardElevated else DrexColors.BgCard)
                                    .border(
                                        1.dp,
                                        if (selected) DrexColors.CyanPrimary.copy(alpha = 0.5f) else DrexColors.BorderSubtle,
                                        RoundedCornerShape(12.dp)
                                    )
                                    .clickable {
                                        onSelectSession(s.id)
                                        scope.launch { drawerState.close() }
                                    }
                                    .padding(12.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = s.title,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        color = DrexColors.TextPrimary,
                                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal
                                    )
                                    Text(
                                        text = "${s.messages.size} messages",
                                        style = MaterialTheme.typography.labelSmall
                                    )
                                }
                                IconButton(onClick = { onDeleteSession(s.id) }, modifier = Modifier.size(32.dp)) {
                                    Icon(
                                        Icons.Rounded.DeleteOutline,
                                        contentDescription = "Delete",
                                        tint = DrexColors.TextMuted,
                                        modifier = Modifier.size(18.dp)
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    ) {
        Column(modifier = Modifier.fillMaxSize().background(DrexColors.BgPrimary).imePadding()) {
            // Top bar
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(DrexColors.BgSurface)
                    .padding(horizontal = 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                IconButton(onClick = { scope.launch { drawerState.open() } }) {
                    Icon(Icons.Rounded.Menu, contentDescription = "History", tint = DrexColors.TextPrimary)
                }

                Column(modifier = Modifier.weight(1f).padding(horizontal = 4.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("dreX_AI", fontWeight = FontWeight.Bold, fontSize = 17.sp, color = DrexColors.TextPrimary)
                        Spacer(Modifier.width(8.dp))
                        AnimatedVisibility(visible = state.peakModeEnabled) {
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(DrexColors.EmeraldGood.copy(alpha = 0.16f))
                                    .border(1.dp, DrexColors.EmeraldGood.copy(alpha = 0.5f), RoundedCornerShape(6.dp))
                                    .clickable { onNavigateToPeak() }
                                    .padding(horizontal = 6.dp, vertical = 2.dp)
                            ) {
                                Text("PEAK", fontSize = 10.sp, fontWeight = FontWeight.Bold, color = DrexColors.EmeraldGood)
                            }
                        }
                    }

                    val modelSub = when {
                        state.activeModel.loading -> "Loading model into RAM..."
                        state.activeModel.loaded -> state.activeModel.modelName
                        else -> "No model loaded • Tap to select"
                    }
                    Text(
                        text = modelSub,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        fontSize = 12.sp,
                        color = if (state.activeModel.loaded) DrexColors.CyanPrimary else DrexColors.AmberWarn,
                        modifier = Modifier.clickable { onNavigateToModels() }
                    )
                }

                IconButton(onClick = onClearContext, enabled = !state.isGenerating) {
                    Icon(Icons.Rounded.CleaningServices, contentDescription = "Clear Context", tint = DrexColors.TextSecondary)
                }
                IconButton(onClick = onNewChat, enabled = !state.isGenerating) {
                    Icon(Icons.Rounded.EditNote, contentDescription = "New Chat", tint = DrexColors.CyanPrimary)
                }
            }

            HorizontalDivider(color = DrexColors.BorderSubtle, thickness = 1.dp)

            // Messages area
            Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                val msgs = session?.messages.orEmpty()
                if (msgs.isEmpty() && !state.isGenerating) {
                    EmptyChatHero(
                        modelLoaded = state.activeModel.loaded,
                        modelName = state.activeModel.modelName,
                        onOpenModels = onNavigateToModels,
                        onQuickPrompt = { prompt ->
                            if (state.activeModel.loaded) onSendMessage(prompt) else onNavigateToModels()
                        }
                    )
                } else {
                    LazyColumn(
                        state = listState,
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 14.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                        modifier = Modifier.fillMaxSize()
                    ) {
                        items(msgs, key = { it.id }) { msg ->
                            ChatBubble(msg = msg)
                        }
                        if (state.isGenerating) {
                            item(key = "streaming") {
                                StreamingBubble(text = state.streamingText)
                            }
                        }
                    }

                    androidx.compose.animation.AnimatedVisibility(
                        visible = !autoScrollEnabled && msgs.isNotEmpty(),
                        enter = fadeIn() + scaleIn(),
                        exit = fadeOut() + scaleOut(),
                        modifier = Modifier.align(Alignment.BottomEnd).padding(16.dp)
                    ) {
                        SmallFloatingActionButton(
                            onClick = {
                                autoScrollEnabled = true
                                scope.launch {
                                    val total = msgs.size + if (state.isGenerating) 1 else 0
                                    if (total > 0) listState.animateScrollToItem(total - 1, scrollOffset = 100_000)
                                }
                            },
                            containerColor = DrexColors.BgCardElevated,
                            contentColor = DrexColors.CyanPrimary,
                            shape = CircleShape
                        ) {
                            Icon(Icons.Rounded.KeyboardArrowDown, contentDescription = "Scroll to bottom")
                        }
                    }
                }
            }

            // Composer
            Surface(
                color = DrexColors.BgSurface,
                tonalElevation = 4.dp,
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.Bottom
                ) {
                    OutlinedTextField(
                        value = inputText,
                        onValueChange = { inputText = it },
                        placeholder = {
                            Text(
                                if (state.activeModel.loaded) "Message dreX_AI..." else "Load a model first...",
                                color = DrexColors.TextMuted
                            )
                        },
                        maxLines = 4,
                        shape = RoundedCornerShape(22.dp),
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedContainerColor = DrexColors.BgCard,
                            unfocusedContainerColor = DrexColors.BgCard,
                            focusedBorderColor = DrexColors.CyanPrimary,
                            unfocusedBorderColor = DrexColors.BorderSubtle
                        ),
                        modifier = Modifier.weight(1f)
                    )
                    Spacer(Modifier.width(8.dp))

                    AnimatedContent(targetState = state.isGenerating, label = "sendStop") { generating ->
                        if (generating) {
                            FilledIconButton(
                                onClick = onStopGeneration,
                                colors = IconButtonDefaults.filledIconButtonColors(containerColor = DrexColors.RoseError),
                                modifier = Modifier.size(48.dp)
                            ) {
                                Icon(Icons.Rounded.Stop, contentDescription = "Stop", tint = Color.White)
                            }
                        } else {
                            FilledIconButton(
                                onClick = {
                                    val txt = inputText
                                    inputText = ""
                                    autoScrollEnabled = true
                                    onSendMessage(txt)
                                },
                                enabled = inputText.isNotBlank(),
                                colors = IconButtonDefaults.filledIconButtonColors(
                                    containerColor = DrexColors.CyanPrimary,
                                    disabledContainerColor = DrexColors.BgCardElevated
                                ),
                                modifier = Modifier.size(48.dp)
                            ) {
                                Icon(
                                    Icons.Rounded.ArrowUpward,
                                    contentDescription = "Send",
                                    tint = if (inputText.isNotBlank()) Color(0xFF042029) else DrexColors.TextMuted
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun EmptyChatHero(
    modelLoaded: Boolean,
    modelName: String,
    onOpenModels: () -> Unit,
    onQuickPrompt: (String) -> Unit
) {
    Column(
        modifier = Modifier.fillMaxSize().padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Box(
            modifier = Modifier
                .size(68.dp)
                .clip(CircleShape)
                .background(
                    Brush.linearGradient(listOf(DrexColors.CyanPrimary, DrexColors.IndigoAccent))
                ),
            contentAlignment = Alignment.Center
        ) {
            Icon(Icons.Rounded.Bolt, contentDescription = null, tint = Color(0xFF041520), modifier = Modifier.size(36.dp))
        }
        Spacer(Modifier.height(16.dp))
        Text("dreX_AI On-Device Engine", style = MaterialTheme.typography.headlineSmall)
        Spacer(Modifier.height(6.dp))
        Text(
            text = if (modelLoaded) "Running $modelName locally via DREX v3 ARM64"
            else "Download Qwen 2.5 0.5B from HuggingFace to chat 100% offline",
            style = MaterialTheme.typography.bodyMedium,
            color = DrexColors.TextSecondary
        )
        Spacer(Modifier.height(20.dp))

        if (!modelLoaded) {
            Button(
                onClick = onOpenModels,
                colors = ButtonDefaults.buttonColors(containerColor = DrexColors.CyanPrimary, contentColor = Color(0xFF042029)),
                shape = RoundedCornerShape(14.dp)
            ) {
                Icon(Icons.Rounded.CloudDownload, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
                Text("Get Qwen 2.5 0.5B", fontWeight = FontWeight.SemiBold)
            }
        } else {
            val suggestions = listOf(
                "Explain quantum entanglement in 3 simple sentences",
                "Write a fast Kotlin binary search function",
                "Give me 5 creative startup ideas using edge AI"
            )
            Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                suggestions.forEach { prompt ->
                    Surface(
                        color = DrexColors.BgCard,
                        shape = RoundedCornerShape(14.dp),
                        border = androidx.compose.foundation.BorderStroke(1.dp, DrexColors.BorderSubtle),
                        modifier = Modifier.fillMaxWidth().clickable { onQuickPrompt(prompt) }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(prompt, modifier = Modifier.weight(1f), fontSize = 13.sp, color = DrexColors.TextPrimary)
                            Icon(Icons.Rounded.NorthEast, contentDescription = null, tint = DrexColors.CyanPrimary, modifier = Modifier.size(16.dp))
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ChatBubble(msg: ChatMessage) {
    val isUser = msg.role == MessageRole.USER
    Column(
        modifier = Modifier.fillMaxWidth(),
        horizontalAlignment = if (isUser) Alignment.End else Alignment.Start
    ) {
        Box(
            modifier = Modifier
                .widthIn(max = 320.dp)
                .clip(
                    RoundedCornerShape(
                        topStart = 18.dp,
                        topEnd = 18.dp,
                        bottomStart = if (isUser) 18.dp else 4.dp,
                        bottomEnd = if (isUser) 4.dp else 18.dp
                    )
                )
                .background(if (isUser) DrexColors.UserBubble else DrexColors.AssistantBubble)
                .border(
                    1.dp,
                    if (isUser) DrexColors.CyanPrimary.copy(alpha = 0.35f) else DrexColors.BorderSubtle,
                    RoundedCornerShape(
                        topStart = 18.dp,
                        topEnd = 18.dp,
                        bottomStart = if (isUser) 18.dp else 4.dp,
                        bottomEnd = if (isUser) 4.dp else 18.dp
                    )
                )
                .padding(horizontal = 14.dp, vertical = 10.dp)
        ) {
            SelectionContainer {
                ReplyText(raw = msg.content, cursor = "")
            }
        }
        if (!isUser && msg.metrics != null) {
            Spacer(Modifier.height(4.dp))
            Text(
                text = String.format(
                    "TTFT %.0f ms • ITL %.1f ms • %.1f tok/s",
                    msg.metrics.ttftMs,
                    msg.metrics.itlMs,
                    msg.metrics.decodeTokSec
                ),
                fontFamily = FontFamily.Monospace,
                fontSize = 11.sp,
                color = DrexColors.TextMuted,
                modifier = Modifier.padding(start = 4.dp)
            )
        }
    }
}

@Composable
private fun StreamingBubble(text: String) {
    val infinite = rememberInfiniteTransition(label = "cursor")
    val alpha by infinite.animateFloat(
        initialValue = 0.25f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(480), RepeatMode.Reverse),
        label = "pulse"
    )
    Column(modifier = Modifier.fillMaxWidth(), horizontalAlignment = Alignment.Start) {
        Box(
            modifier = Modifier
                .widthIn(max = 320.dp)
                .clip(RoundedCornerShape(topStart = 18.dp, topEnd = 18.dp, bottomEnd = 18.dp, bottomStart = 4.dp))
                .background(DrexColors.AssistantBubble)
                .border(1.dp, DrexColors.CyanPrimary.copy(alpha = 0.4f), RoundedCornerShape(18.dp))
                .padding(horizontal = 14.dp, vertical = 10.dp)
        ) {
            if (text.isEmpty()) {
                Text(
                    text = "Thinking...",
                    style = MaterialTheme.typography.bodyLarge,
                    color = DrexColors.CyanPrimary.copy(alpha = alpha)
                )
            } else {
                ReplyText(raw = text, cursor = " ▌")
            }
        }
    }
}

/** Reply text; a reasoning model's <think> section is shown muted above the answer. */
@Composable
private fun ReplyText(raw: String, cursor: String) {
    val (thinking, answer) = splitThinking(raw)
    Column {
        if (thinking != null) {
            Text(
                text = if (answer.isEmpty()) "Thinking: $thinking$cursor" else "Thinking: $thinking",
                style = MaterialTheme.typography.bodySmall,
                color = DrexColors.TextSecondary
            )
            if (answer.isNotEmpty()) Spacer(Modifier.height(8.dp))
        }
        if (thinking == null || answer.isNotEmpty()) {
            Text(text = answer + cursor, style = MaterialTheme.typography.bodyLarge)
        }
    }
}
