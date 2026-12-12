package com.drex.ai.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

object DrexColors {
    val BgPrimary      = Color(0xFF070A11)
    val BgSurface      = Color(0xFF0F1522)
    val BgCard         = Color(0xFF151E30)
    val BgCardElevated = Color(0xFF1C273E)
    val BorderSubtle   = Color(0xFF26334D)
    val CyanPrimary    = Color(0xFF22D3EE)
    val IndigoAccent   = Color(0xFF818CF8)
    val EmeraldGood    = Color(0xFF34D399)
    val AmberWarn      = Color(0xFFFBBF24)
    val RoseError      = Color(0xFFFB7185)
    val TextPrimary    = Color(0xFFF1F5F9)
    val TextSecondary  = Color(0xFF94A3B8)
    val TextMuted      = Color(0xFF64748B)
    val UserBubble     = Color(0xFF164E63)
    val AssistantBubble = Color(0xFF131B2B)
}

private val DrexColorScheme = darkColorScheme(
    primary = DrexColors.CyanPrimary,
    onPrimary = Color(0xFF042029),
    secondary = DrexColors.IndigoAccent,
    onSecondary = Color(0xFF0C1029),
    tertiary = DrexColors.EmeraldGood,
    background = DrexColors.BgPrimary,
    onBackground = DrexColors.TextPrimary,
    surface = DrexColors.BgSurface,
    onSurface = DrexColors.TextPrimary,
    surfaceVariant = DrexColors.BgCard,
    onSurfaceVariant = DrexColors.TextSecondary,
    outline = DrexColors.BorderSubtle,
    error = DrexColors.RoseError
)

private val DrexTypography = Typography(
    headlineSmall = TextStyle(
        fontWeight = FontWeight.Bold,
        fontSize = 22.sp,
        letterSpacing = (-0.3).sp,
        color = DrexColors.TextPrimary
    ),
    titleMedium = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        color = DrexColors.TextPrimary
    ),
    bodyLarge = TextStyle(
        fontSize = 15.sp,
        lineHeight = 22.sp,
        color = DrexColors.TextPrimary
    ),
    bodyMedium = TextStyle(
        fontSize = 14.sp,
        lineHeight = 20.sp,
        color = DrexColors.TextSecondary
    ),
    labelMedium = TextStyle(
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        fontFamily = FontFamily.Monospace,
        color = DrexColors.TextSecondary
    ),
    labelSmall = TextStyle(
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        color = DrexColors.TextMuted
    )
)

@Composable
fun DrexTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = DrexColorScheme,
        typography = DrexTypography,
        content = content
    )
}

fun formatBytes(bytes: Long): String {
    if (bytes <= 0L) return "Unknown"
    val kb = bytes / 1024.0
    val mb = kb / 1024.0
    val gb = mb / 1024.0
    return when {
        gb >= 1.0 -> String.format("%.2f GB", gb)
        mb >= 1.0 -> String.format("%.1f MB", mb)
        else -> String.format("%.0f KB", kb)
    }
}
