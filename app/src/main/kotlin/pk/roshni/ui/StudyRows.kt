package pk.roshni.ui

/**
 * The glyph, name and value of the language row, the frame
 * check row, and the participant rows shown in the expert profile only.
 */
internal fun studyRow(
    controller: AppController,
    control: Control,
): Triple<String, String, String> =
    when (control) {
        Control.CycleLanguage -> Triple("Ab", "Language", controller.settings.language.english)
        Control.CycleParticipant -> {
            val who = controller.settings.participant
            Triple("#", "Participant", if (who == 0) "None" else "Participant $who, tap for the next")
        }
        Control.PreviousParticipant -> Triple("↶", "Previous participant", "Back one, to the same folder as before")
        Control.ToggleGlare ->
            Triple("☀", "Shine warning", if (controller.settings.glareWarning) "On, only for a real shine" else "Off")
        else -> Triple("◎", "Frame check", if (controller.settings.aimCheck) "On, one tick when in frame" else "Off")
    }

/** Photos leave the app's private space only while this is on, so it names consent. */
internal fun testingText(on: Boolean) =
    if (on) "On, saves photos to Download as you go" else "Off. Turn on after consent"
