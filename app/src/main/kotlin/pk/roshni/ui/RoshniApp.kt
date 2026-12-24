package pk.roshni.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import pk.roshni.core.phrase.Phrase

/**
 * The whole app. First launch asks who uses it, then Home has Around me,
 * Read, Settings and How it works. Read holds banknote, text, and product and date.
 * High contrast or soft dark colours come from the setting, through [LocalPalette].
 *
 * Every control is one merged node named by its transliteration, clickable first and
 * named second, the order Spike C found TalkBack needs. Text drawn inside a control is
 * cleared from semantics so TalkBack reads one name. A long press asks for help.
 */
@Composable
fun RoshniApp(
    controller: AppController,
    preview: @Composable () -> Unit,
    studyLine: String? = null,
    onStudyMark: () -> Unit = {},
    testingLine: String? = null,
) {
    val palette = if (controller.highContrast) Palette.HighContrast else Palette.SoftDark
    CompositionLocalProvider(LocalPalette provides palette) {
        Column(
            modifier =
                Modifier
                    .fillMaxSize()
                    .background(BACKGROUND)
                    .systemBarsPadding()
                    .padding(GAP),
            verticalArrangement = Arrangement.spacedBy(GAP),
        ) {
            when (val screen = controller.screen) {
                Screen.Welcome -> WelcomeScreen(controller)
                Screen.Home -> HomeScreen(controller)
                is Screen.Camera -> CameraScreen(controller, screen.mode, preview, studyLine, onStudyMark, testingLine)
                Screen.Settings -> SettingsScreen(controller)
                Screen.HowItWorks -> HowItWorksScreen(controller)
                Screen.CameraError -> CameraErrorScreen(controller)
            }
        }
    }
}

@Composable
private fun Header() {
    Column(
        modifier = Modifier.fillMaxWidth().padding(vertical = GAP).semantics(mergeDescendants = true) { heading() },
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("روشنی", color = ACCENT, style = MaterialTheme.typography.displayMedium, fontWeight = FontWeight.Bold)
        Text("Roshni", color = INK, style = MaterialTheme.typography.headlineSmall)
        Text("See more. Hear more. Be independent.", color = MUTED, style = MaterialTheme.typography.bodyLarge)
    }
}

@Composable
private fun ColumnScope.WelcomeScreen(controller: AppController) {
    Header()
    Title("روشنی کون چلائے گا؟", "Who will use Roshni?")
    for (control in controller.controls) {
        val profile = (control as Control.PickProfile).profile
        BigRow(controller, control, profileGlyph(profile), profile.label.gloss, profileText(profile), primary = false)
    }
    Text(
        "You can change this later in Settings.",
        color = MUTED,
        style = MaterialTheme.typography.bodyLarge,
        modifier = Modifier.align(Alignment.CenterHorizontally),
    )
}

@Composable
private fun ColumnScope.HomeScreen(controller: AppController) {
    Column(
        modifier = Modifier.fillMaxWidth().verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(GAP),
    ) {
        Header()
        for (control in controller.controls) {
            val (glyph, subtitle) = details(control)
            BigRow(
                controller = controller,
                control = control,
                glyph = glyph,
                english = control.label.gloss,
                subtitle = subtitle,
                primary = control == Control.OpenMode(Mode.EXPLORE),
            )
        }
    }
}

private fun details(control: Control): Pair<String, String> =
    when (control) {
        is Control.OpenMode ->
            when (control.mode) {
                Mode.EXPLORE -> "◎" to "What is left, ahead and right"
                Mode.NOTE -> "Rs" to "Which banknote is this?"
                Mode.EXPIRY -> "31" to "Name the product, then turn it to find the date"
                Mode.READ -> "Aa" to "Read printed text"
                Mode.PRODUCT -> "□" to "Name a product"
                Mode.FIND -> "⌕" to "Find an item"
            }
        Control.OpenRead -> "Aa" to "Banknote, product and dates, text"
        Control.OpenSettings -> "⚙" to "Profile, voice, vibration, contrast"
        Control.OpenHowItWorks -> "?" to "Listen to how Roshni works"
        else -> "" to ""
    }

private fun profileGlyph(profile: Profile) =
    when (profile) {
        Profile.BLIND -> "◉"
        Profile.PARTIAL -> "◐"
        Profile.EXPERT -> "⚙"
    }

private fun profileText(profile: Profile) =
    when (profile) {
        Profile.BLIND -> "Tap once to hear, tap again to use"
        Profile.PARTIAL -> "One tap uses a button"
        Profile.EXPERT -> "Adds labels, scores and logs, for testing"
    }

/** The glyph, English name and value shown on a settings row. */
private fun settingRow(
    controller: AppController,
    control: Control,
): Triple<String, String, String> =
    when (control) {
        Control.CycleProfile ->
            Triple(
                profileGlyph(controller.profile),
                "Profile",
                controller.profile.label.gloss,
            )
        Control.CycleSpeed -> Triple("»", "Voice speed", controller.speed.english)
        Control.ToggleVibration -> Triple("≋", "Vibration", if (controller.vibration) "On" else "Off")
        Control.TestVibration -> {
            val way = controller.settings.vibrationRoute?.let { "${it.ordinal + 1}" } ?: "auto"
            Triple("∿", "Vibration test", "Way $way, tap until you feel it")
        }
        Control.ToggleTesting ->
            Triple("✎", "Testing mode", testingText(controller.settings.testing))
        Control.ExportTesting -> Triple("⇩", "Open data folder", "Download, Roshni study, a folder per participant")
        Control.CycleParticipant, Control.PreviousParticipant, Control.ToggleAimCheck, Control.CycleLanguage,
        Control.ToggleGlare,
        ->
            studyRow(controller, control)
        else ->
            Triple(
                "◐",
                "High contrast",
                if (controller.highContrast) "On, black and yellow" else "Off, soft dark",
            )
    }

@Composable
private fun ColumnScope.SettingsScreen(controller: AppController) {
    TopBar(controller, "Settings", null)
    // The expert profile has more rows than fit on one screen, so the list scrolls.
    Column(
        modifier = Modifier.weight(1f).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(GAP),
    ) {
        for (control in controller.controls) {
            val (glyph, name, value) = settingRow(controller, control)
            val spoken = controller.settings.spoken(control)
            val urdu = spoken?.let { (phrase, args) -> phrase.render(args) } ?: control.label.urdu
            BigRow(controller, control, glyph, name, value, primary = false, urdu = urdu)
        }
        InfoRow("Aa", "Text size", "Follows the phone's font size setting")
        InfoRow("i", "About", "Roshni works on the phone, with no internet")
    }
}

@Composable
private fun ColumnScope.HowItWorksScreen(controller: AppController) {
    TopBar(controller, "How it works", null)
    Column(
        modifier = Modifier.weight(1f).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(GAP),
    ) {
        InfoRow("◎", "Around me", "Press left, ahead or right, or describe all, and listen.")
        InfoRow(
            "Aa",
            "Read",
            "Banknote, product and dates, or text. For dates, turn the pack slowly until they are found.",
        )
        InfoRow(
            "♪",
            "Buttons",
            "Tap once to hear a name, tap again to use it. Hold for help. Volume down moves, volume up acts.",
        )
        InfoRow("⚙", "Settings", "Profile, voice speed, vibration and high contrast.")
    }
    YellowButton(controller, Control.ReadAloud, "Read again")
}

@Composable
private fun ColumnScope.CameraErrorScreen(controller: AppController) {
    TopBar(controller, "Camera", null)
    Spacer(Modifier.weight(1f))
    Column(modifier = Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
        Text("!", color = ACCENT, style = MaterialTheme.typography.displayLarge, fontWeight = FontWeight.Bold)
        Text(Phrase.CAMERA_UNAVAILABLE.urdu, color = INK, style = MaterialTheme.typography.headlineSmall)
        Text("Camera not available", color = INK, style = MaterialTheme.typography.titleLarge)
        Text(
            "Please check the camera permission, or try again.",
            color = MUTED,
            style = MaterialTheme.typography.bodyLarge,
        )
    }
    Spacer(Modifier.weight(1f))
    YellowButton(controller, Control.PhoneSettings, "Open phone settings")
    BigRow(controller, Control.TryAgain, "↻", "Try again", "", primary = false)
}
