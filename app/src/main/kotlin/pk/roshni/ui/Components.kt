package pk.roshni.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

@Composable
internal fun ColumnScope.TopBar(
    controller: AppController,
    title: String,
    chip: String?,
) {
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
        Box(
            modifier =
                Modifier
                    .size(TOUCH)
                    .clip(CircleShape)
                    .combinedClickable(role = Role.Button) { controller.back() }
                    .semantics { contentDescription = "waapas" },
            contentAlignment = Alignment.Center,
        ) {
            Text(
                "←",
                color = INK,
                style = MaterialTheme.typography.headlineMedium,
                modifier =
                    Modifier
                        .clearAndSetSemantics {
                        },
            )
        }
        Text(
            title,
            color = INK,
            style = MaterialTheme.typography.titleLarge,
            fontWeight = FontWeight.Bold,
            modifier = Modifier.weight(1f).padding(start = GAP).semantics { heading() },
        )
        if (chip != null) {
            Text(
                chip,
                color = ON_ACCENT,
                style = MaterialTheme.typography.labelLarge,
                fontWeight = FontWeight.Bold,
                modifier = Modifier.background(ACCENT, CircleShape).padding(horizontal = GAP, vertical = SMALL),
            )
        }
    }
}

@Composable
internal fun ColumnScope.Title(
    urdu: String,
    english: String,
) {
    Column(modifier = Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
        Text(urdu, color = INK, style = MaterialTheme.typography.headlineMedium)
        Text(english, color = MUTED, style = MaterialTheme.typography.titleMedium)
    }
}

/** One full width control: glyph, Urdu name, English name and a line saying what it does. */
@Composable
internal fun BigRow(
    controller: AppController,
    control: Control,
    glyph: String,
    english: String,
    subtitle: String,
    primary: Boolean,
    urdu: String = control.label.urdu,
) {
    val focused = controller.focus == control
    val fill = if (primary) ACCENT else SURFACE
    val ink = if (primary) ON_ACCENT else INK
    Row(
        modifier =
            Modifier
                .fillMaxWidth()
                .heightIn(min = ROW_HEIGHT)
                .clip(SHAPE)
                .background(fill)
                .border(focusBorder(focused, primary), SHAPE)
                .controlTarget(controller, control)
                .padding(GAP),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            glyph,
            color = ink,
            style = MaterialTheme.typography.headlineMedium,
            fontWeight = FontWeight.Bold,
            modifier = Modifier.width(GLYPH).clearAndSetSemantics {},
        )
        Column(modifier = Modifier.weight(1f).clearAndSetSemantics {}) {
            Text(
                urdu,
                color = ink,
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold,
            )
            Text(english, color = ink, style = MaterialTheme.typography.titleMedium)
            if (subtitle.isNotEmpty()) {
                Text(
                    subtitle,
                    color = if (primary) ON_ACCENT else MUTED,
                    style = MaterialTheme.typography.bodyMedium,
                )
            }
        }
        Text(
            "›",
            color = ink,
            style = MaterialTheme.typography.headlineMedium,
            modifier = Modifier.clearAndSetSemantics {},
        )
    }
}

@Composable
internal fun InfoRow(
    glyph: String,
    title: String,
    text: String,
) {
    Row(
        modifier =
            Modifier
                .fillMaxWidth()
                .background(SURFACE, SHAPE)
                .border(THIN, OUTLINE, SHAPE)
                .padding(GAP),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(glyph, color = ACCENT, style = MaterialTheme.typography.headlineSmall, modifier = Modifier.width(GLYPH))
        Column {
            Text(title, color = INK, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
            Text(text, color = MUTED, style = MaterialTheme.typography.bodyMedium)
        }
    }
}

@Composable
internal fun RoundButton(
    controller: AppController,
    control: Control,
    glyph: String,
) {
    val focused = controller.focus == control
    Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.controlTarget(controller, control)) {
        Box(
            modifier =
                Modifier
                    .size(ROUND)
                    .clip(CircleShape)
                    .background(SURFACE)
                    .border(if (focused) THICK else THIN_YELLOW, if (focused) INK else ACCENT, CircleShape),
            contentAlignment = Alignment.Center,
        ) {
            Text(
                glyph,
                color = ACCENT,
                style = MaterialTheme.typography.displaySmall,
                fontWeight = FontWeight.Bold,
                modifier =
                    Modifier
                        .clearAndSetSemantics {
                        },
            )
        }
        Text(
            control.label.gloss,
            color = INK,
            style = MaterialTheme.typography.titleMedium,
            modifier =
                Modifier
                    .clearAndSetSemantics {
                    },
        )
        Text(
            "(${control.label.urdu})",
            color = MUTED,
            style = MaterialTheme.typography.bodyLarge,
            modifier =
                Modifier
                    .clearAndSetSemantics {
                    },
        )
    }
}

@Composable
internal fun YellowButton(
    controller: AppController,
    control: Control,
    english: String,
) {
    val focused = controller.focus == control
    Row(
        modifier =
            Modifier
                .fillMaxWidth()
                .heightIn(min = ROW_HEIGHT)
                .clip(PILL)
                .background(ACCENT)
                .border(if (focused) THICK else 0.dp, INK, PILL)
                .controlTarget(controller, control)
                .padding(GAP),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            "◀)",
            color = ON_ACCENT,
            style = MaterialTheme.typography.titleLarge,
            modifier =
                Modifier
                    .padding(
                        end = GAP,
                    ).clearAndSetSemantics {
                    },
        )
        Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.clearAndSetSemantics {}) {
            Text(
                english,
                color = ON_ACCENT,
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold,
            )
            Text("(${control.label.urdu})", color = ON_ACCENT, style = MaterialTheme.typography.bodyLarge)
        }
    }
}

/** Tap, TalkBack double tap and long press for help, named by the transliteration. */
internal fun Modifier.controlTarget(
    controller: AppController,
    control: Control,
): Modifier =
    this
        .combinedClickable(
            role = Role.Button,
            onLongClickLabel = HELP_LABEL,
            onLongClick = { controller.help(control) },
        ) { controller.press(control) }
        .semantics { contentDescription = control.label.transliteration }

@Composable
internal fun focusBorder(
    focused: Boolean,
    primary: Boolean,
) = when {
    focused -> BorderStroke(THICK, if (primary) INK else ACCENT)
    primary -> BorderStroke(0.dp, ACCENT)
    else -> BorderStroke(THIN, OUTLINE)
}

internal val SHAPE = RoundedCornerShape(16.dp)
internal val PILL = RoundedCornerShape(50)
internal val GAP = 12.dp
internal val SMALL = 4.dp
internal val THIN = 1.dp
internal val THIN_YELLOW = 3.dp
internal val THICK = 5.dp
internal val TOUCH = 56.dp
internal val ROUND = 76.dp
internal val GLYPH = 52.dp
internal val ROW_HEIGHT = 76.dp
internal const val HELP_LABEL = "madad"
