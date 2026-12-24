package pk.roshni.ui

import androidx.compose.runtime.Composable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color

/**
 * The colours every screen draws with. High contrast is black, white and bright
 * yellow, above 7 to 1. Soft dark keeps the same layout with grey, off white and amber,
 * for people with some sight who find the bright pair painful. Both stay above 4.5 to 1
 * for text.
 */
data class Palette(
    val background: Color,
    val surface: Color,
    val bubble: Color,
    val outline: Color,
    val ink: Color,
    val muted: Color,
    val accent: Color,
    val onAccent: Color,
) {
    companion object {
        val HighContrast =
            Palette(
                background = Color(0xFF000000),
                surface = Color(0xFF1C1C1E),
                bubble = Color(0xE61C1C1E),
                outline = Color(0xFF8E8E93),
                ink = Color(0xFFFFFFFF),
                muted = Color(0xFFD1D1D6),
                accent = Color(0xFFFFD60A),
                onAccent = Color(0xFF000000),
            )

        val SoftDark =
            Palette(
                background = Color(0xFF121212),
                surface = Color(0xFF1F1F1F),
                bubble = Color(0xE61F1F1F),
                outline = Color(0xFF4A4A4A),
                ink = Color(0xFFE6E6E6),
                muted = Color(0xFFB0B0B0),
                accent = Color(0xFFE0B84C),
                onAccent = Color(0xFF1A1A1A),
            )
    }
}

val LocalPalette = staticCompositionLocalOf { Palette.HighContrast }

internal val BACKGROUND: Color
    @Composable @ReadOnlyComposable
    get() = LocalPalette.current.background
internal val SURFACE: Color
    @Composable @ReadOnlyComposable
    get() = LocalPalette.current.surface
internal val BUBBLE: Color
    @Composable @ReadOnlyComposable
    get() = LocalPalette.current.bubble
internal val OUTLINE: Color
    @Composable @ReadOnlyComposable
    get() = LocalPalette.current.outline
internal val INK: Color
    @Composable @ReadOnlyComposable
    get() = LocalPalette.current.ink
internal val MUTED: Color
    @Composable @ReadOnlyComposable
    get() = LocalPalette.current.muted
internal val ACCENT: Color
    @Composable @ReadOnlyComposable
    get() = LocalPalette.current.accent
internal val ON_ACCENT: Color
    @Composable @ReadOnlyComposable
    get() = LocalPalette.current.onAccent
