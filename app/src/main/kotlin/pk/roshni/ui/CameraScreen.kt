package pk.roshni.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import pk.roshni.core.phrase.Phrase
import pk.roshni.modes.ExploreTarget

@Composable
internal fun ColumnScope.CameraScreen(
    controller: AppController,
    mode: Mode,
    preview: @Composable () -> Unit,
    studyLine: String?,
    onStudyMark: () -> Unit,
    testingLine: String? = null,
) {
    val explore = mode == Mode.EXPLORE
    val read = mode == Mode.READ
    val expert = controller.profile == Profile.EXPERT
    TopBar(controller, if (read) "Read" else mode.label.gloss, if (expert) "Debug" else null)
    // Drawn for the observer only, TalkBack never reads it.
    if (testingLine != null) {
        Text(
            testingLine,
            color = ACCENT,
            style = MaterialTheme.typography.labelLarge,
            modifier = Modifier.fillMaxWidth().clearAndSetSemantics {},
        )
    }
    CameraView(controller, explore, preview, studyLine, onStudyMark, Modifier.weight(1f))
    if (explore && expert) ExpertPanel(controller)
    // The last control is the big button, the rest are round options above it,
    val controls = controller.controls
    if (controls.size > 1) {
        Row(horizontalArrangement = Arrangement.SpaceEvenly, modifier = Modifier.fillMaxWidth()) {
            for (option in controls.dropLast(1)) RoundButton(controller, option, glyphFor(option))
        }
    }
    val main = controls.lastOrNull() ?: Control.Capture(mode)
    val title =
        when {
            explore -> "Describe all"
            main == Control.NewPhoto -> "New photo"
            else -> "Read ${main.label.gloss.lowercase()}"
        }
    YellowButton(controller, main, title)
}

@Composable
private fun CameraView(
    controller: AppController,
    explore: Boolean,
    preview: @Composable () -> Unit,
    studyLine: String?,
    onStudyMark: () -> Unit,
    modifier: Modifier,
) {
    val expert = explore && controller.profile == Profile.EXPERT
    Box(
        modifier =
            modifier
                .fillMaxWidth()
                .clip(SHAPE)
                .background(SURFACE)
                .border(THIN, if (studyLine != null) ACCENT else OUTLINE, SHAPE),
        contentAlignment = Alignment.Center,
    ) {
        Box(
            modifier =
                Modifier
                    .aspectRatio(FRAME_ASPECT)
                    .pointerInput(explore, studyLine) {
                        detectTapGestures(
                            onTap = {
                                // A tap on the picture also counts towards a cancel.
                                if (explore) {
                                    controller.pickAt(it.x / size.width, it.y / size.height)
                                } else {
                                    controller.whileBusy()
                                }
                            },
                            onLongPress = { if (studyLine != null) onStudyMark() },
                        )
                    }.then(
                        if (studyLine != null) {
                            Modifier.clearAndSetSemantics { contentDescription = OBSERVER }
                        } else {
                            Modifier.clearAndSetSemantics {}
                        },
                    ),
        ) {
            preview()
            if (explore) BoxOverlay(controller, expert)
        }
        StatusBubble(controller, Modifier.align(Alignment.TopCenter).padding(GAP))
        if (studyLine != null) {
            Text(
                studyLine,
                color = ACCENT,
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.Bold,
                modifier =
                    Modifier
                        .align(Alignment.BottomStart)
                        .fillMaxWidth()
                        .background(BACKGROUND)
                        .padding(GAP),
            )
        }
    }
}

/**
 * Boxes over the picture, the same for every profile. Named boxes in the accent
 * colour, the chosen one thicker. Expert also sees unnamed boxes, labels and scores.
 */
@Composable
private fun BoxOverlay(
    controller: AppController,
    expert: Boolean,
) {
    val boxes = if (expert) controller.drawable else controller.named
    val chosen = controller.chosen
    val accent = ACCENT
    Canvas(modifier = Modifier.fillMaxSize()) {
        for (box in boxes) {
            val colour = if (box == chosen || !expert) accent else EXPERT_COLOURS[box.classIndex % EXPERT_COLOURS.size]
            val topLeft = Offset(box.left * size.width, box.top * size.height)
            val boxSize = Size((box.right - box.left) * size.width, (box.bottom - box.top) * size.height)
            val stroke = if (box == chosen) CHOSEN_STROKE else BOX_STROKE
            drawRect(colour, topLeft, boxSize, style = Stroke(width = stroke.toPx()))
            if (expert) {
                val paint =
                    android.graphics.Paint().apply {
                        color = android.graphics.Color.WHITE
                        textSize = LABEL_SIZE.toPx()
                        isFakeBoldText = true
                    }
                val text = "${controller.labelOf(box)} ${"%.2f".format(box.score)}"
                drawRect(
                    colour,
                    topLeft,
                    Size(
                        paint.measureText(text) + LABEL_PAD.toPx() * 2,
                        paint.textSize * LABEL_LINE,
                    ),
                )
                drawContext.canvas.nativeCanvas.drawText(
                    text,
                    topLeft.x + LABEL_PAD.toPx(),
                    topLeft.y + paint.textSize,
                    paint,
                )
            }
        }
    }
}

@Composable
private fun StatusBubble(
    controller: AppController,
    modifier: Modifier,
) {
    val caption = controller.caption
    val unsure = caption?.phrase in UNSURE
    Column(
        modifier =
            modifier
                .fillMaxWidth()
                .background(
                    BUBBLE,
                    SHAPE,
                ).border(THIN, if (unsure) ACCENT else OUTLINE, SHAPE)
                .padding(GAP),
    ) {
        when {
            controller.busy -> {
                Text(
                    "دیکھ رہا ہوں…",
                    color = ACCENT,
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                )
                Text("Scanning, please wait", color = MUTED, style = MaterialTheme.typography.bodyLarge)
            }
            caption != null -> {
                if (unsure) {
                    Text(
                        "I'm not very sure",
                        color = ACCENT,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                    )
                }
                Text(
                    caption.urdu,
                    color = INK,
                    style = MaterialTheme.typography.titleLarge,
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    caption.english,
                    color = MUTED,
                    style = MaterialTheme.typography.bodyLarge,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            else ->
                Text(
                    "Camera ready. Tap a button, the picture, or press volume up.",
                    color = MUTED,
                    style = MaterialTheme.typography.bodyLarge,
                )
        }
    }
}

@Composable
private fun ExpertPanel(controller: AppController) {
    Column(
        modifier =
            Modifier
                .fillMaxWidth()
                .background(SURFACE, SHAPE)
                .border(THIN, OUTLINE, SHAPE)
                .padding(GAP),
    ) {
        Text(
            "Objects: ${controller.drawable.size}",
            color = INK,
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.Bold,
        )
        for (line in controller.log.take(EXPERT_LINES)) {
            Text(
                line,
                color = MUTED,
                style = MaterialTheme.typography.bodySmall,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

/** Phrases that mean the app is unsure or found nothing, shown with the not very sure line. */
private val UNSURE =
    setOf(
        Phrase.EXPLORE_ONE_MAYBE,
        Phrase.EXPLORE_NOTHING,
        Phrase.EXPLORE_NOTHING_AT,
        Phrase.PRODUCT_MAYBE,
        Phrase.PRODUCT_UNKNOWN,
        Phrase.NOT_SURE_TRY_AGAIN,
        Phrase.NOTES_SOME,
        Phrase.NOTES_SPREAD,
        Phrase.NOTES_SEVERAL,
        Phrase.NOTE_ONE_ONLY,
        Phrase.NO_DATE,
        Phrase.NO_TEXT,
    )

private val EXPERT_COLOURS = listOf(Color(0xFF34C759), Color(0xFF0A84FF), Color(0xFFBF5AF2), Color(0xFFFF375F))
private val BOX_STROKE = 3.dp
private val CHOSEN_STROKE = 6.dp
private val LABEL_SIZE = 14.dp
private val LABEL_PAD = 4.dp
private const val LABEL_LINE = 1.3f
private const val EXPERT_LINES = 3
private const val OBSERVER = "observer"

private fun glyphFor(control: Control): String =
    when (control) {
        Control.Target(ExploreTarget.LEFT) -> "‹"
        Control.Target(ExploreTarget.RIGHT) -> "›"
        Control.Capture(Mode.NOTE) -> "Rs"
        Control.Capture(Mode.EXPIRY) -> "31"
        Control.Capture(Mode.READ) -> "Aa"
        Control.NextPart -> "›"
        Control.RepeatPart -> "↺"
        else -> "◉"
    }

/** Camera analysis frames are 4 by 3 and the phone is held upright, so the picture is 3 wide by 4 tall. */
private const val FRAME_ASPECT = 3f / 4f
