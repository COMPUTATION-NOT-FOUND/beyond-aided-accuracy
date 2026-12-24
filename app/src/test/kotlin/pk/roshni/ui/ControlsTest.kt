package pk.roshni.ui

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import pk.roshni.core.phrase.Language
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.phrase.Spoken
import pk.roshni.haptic.Haptics
import pk.roshni.modes.ExploreTarget

/** D-061. Registry T-040. What each screen offers, and the settings that persist. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ControlsTest {
    private val all = listOf(Mode.EXPLORE, Mode.NOTE, Mode.EXPIRY, Mode.READ)

    @Test
    fun homeIsAroundMeReadSettingsAndHowItWorks() {
        assertEquals(
            listOf(Control.OpenMode(Mode.EXPLORE), Control.OpenRead, Control.OpenSettings, Control.OpenHowItWorks),
            controlsFor(Screen.Home, all),
        )
    }

    @Test
    fun readIsOneCameraWithBanknoteDatesAndTextOptions() {
        val read = Screen.Camera(Mode.READ)
        assertEquals(
            listOf(Control.Capture(Mode.NOTE), Control.Capture(Mode.EXPIRY), Control.Capture(Mode.READ)),
            controlsFor(read, all),
        )
        assertEquals(listOf(Control.Capture(Mode.READ)), controlsFor(read, listOf(Mode.READ)))
    }

    @Test
    fun withoutTheDetectorHomeHasNoAroundMe() {
        assertFalse(Control.OpenMode(Mode.EXPLORE) in controlsFor(Screen.Home, listOf(Mode.READ)))
    }

    @Test
    fun welcomeOffersEveryProfile() {
        assertEquals(Profile.entries.map { Control.PickProfile(it) }, controlsFor(Screen.Welcome, all))
    }

    @Test
    fun settingsIncludeTheContrastSwitch() {
        assertTrue(Control.ToggleContrast in controlsFor(Screen.Settings, all))
    }

    @Test
    fun insideAPageTheControlsWalkItAndVolumeUpRepeats() {
        val read = Screen.Camera(Mode.READ)
        val inside = controlsFor(read, all, reading = true)
        assertEquals(listOf(Control.NextPart, Control.RepeatPart, Control.NewPhoto), inside)
        assertEquals(Control.RepeatPart, mainActionFor(read, inside))
    }

    @Test
    fun outsideAPageVolumeUpCapturesAsBefore() {
        val read = Screen.Camera(Mode.READ)
        assertEquals(Control.Capture(Mode.READ), mainActionFor(read, controlsFor(read, all)))
    }

    @Test
    fun volumeUpDescribesAllInAroundMe() {
        val screen = Screen.Camera(Mode.EXPLORE)
        assertEquals(Control.Target(ExploreTarget.ALL), mainActionFor(screen, controlsFor(screen, all)))
    }

    @Test
    fun preferencesStartBlindHighContrastAndUnchosen() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val store = context.getSharedPreferences("controls_test", Context.MODE_PRIVATE)
        store.edit().clear().commit()
        val preferences = Preferences(store)
        assertEquals(Profile.BLIND, preferences.profile)
        assertTrue(preferences.highContrast)
        assertFalse(preferences.profileChosen)
        preferences.profile = Profile.EXPERT
        preferences.profileChosen = true
        preferences.highContrast = false
        val again = Preferences(store)
        assertEquals(Profile.EXPERT, again.profile)
        assertTrue(again.profileChosen)
        assertFalse(again.highContrast)
    }

    @Test
    fun thePhoneSpeechRateAppliesUntilASpeedIsPicked() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val store = context.getSharedPreferences("speed_test", Context.MODE_PRIVATE)
        store.edit().clear().commit()
        val rates = mutableListOf<Float>()
        val settings = LiveSettings(Preferences(store), Haptics(context), inStudy = false, applySpeed = { rates += it })
        assertTrue(rates.isEmpty())
        settings.change(Control.CycleSpeed)
        assertEquals(listOf(VoiceSpeed.FAST.rate), rates)
        LiveSettings(Preferences(store), Haptics(context), inStudy = false, applySpeed = { rates += it })
        assertEquals(listOf(VoiceSpeed.FAST.rate, VoiceSpeed.FAST.rate), rates)
    }

    @Test
    fun theLanguageRowSwitchesToEnglishAndIsKept() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val store = context.getSharedPreferences("language_test", Context.MODE_PRIVATE)
        store.edit().clear().commit()
        try {
            assertTrue(Control.CycleLanguage in controlsFor(Screen.Settings, all))
            val settings = LiveSettings(Preferences(store), Haptics(context), inStudy = false, applySpeed = {})
            assertEquals(Language.URDU, settings.language)
            assertEquals(Phrase.LANGUAGE_URDU, settings.spoken(Control.CycleLanguage)?.first)

            assertTrue(settings.change(Control.CycleLanguage))
            assertTrue(Spoken.english)
            assertEquals(Phrase.LANGUAGE_ENGLISH, settings.spoken(Control.CycleLanguage)?.first)
            assertEquals("normal", settings.spoken(Control.CycleSpeed)?.second?.get("speed"))

            Spoken.language = Language.URDU
            val restarted = LiveSettings(Preferences(store), Haptics(context), inStudy = false, applySpeed = {})
            assertEquals(Language.ENGLISH, restarted.language)
            assertTrue(Spoken.english)

            assertTrue(restarted.change(Control.CycleLanguage))
            assertFalse(Spoken.english)
        } finally {
            Spoken.language = Language.URDU
        }
    }

    @Test
    fun settingsStartWithWhatAUserChangesMost() {
        // D-085. Frame check is shown to everyone. The study rows come last.
        assertEquals(
            listOf(
                Control.CycleLanguage,
                Control.CycleSpeed,
                Control.ToggleVibration,
                Control.TestVibration,
                Control.ToggleAimCheck,
                Control.ToggleGlare,
                Control.ToggleContrast,
                Control.CycleProfile,
            ),
            controlsFor(Screen.Settings, all).take(8),
        )
    }

    @Test
    fun theFrameCheckIsOnUntilSwitchedOffAndPreviousParticipantStepsBack() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val store = context.getSharedPreferences("d085_test", Context.MODE_PRIVATE)
        store.edit().clear().commit()
        val seen = mutableListOf<Int>()
        val settings =
            LiveSettings(
                Preferences(store),
                Haptics(context),
                inStudy = false,
                applySpeed = {},
                hooks = TestingHooks(onParticipant = { seen += it }),
            )
        assertTrue(settings.aimCheck)
        settings.change(Control.ToggleAimCheck)
        assertFalse(Preferences(store).aimCheck)

        settings.change(Control.CycleParticipant)
        settings.change(Control.CycleParticipant)
        settings.change(Control.PreviousParticipant)
        assertEquals(1, settings.participant)
        settings.change(Control.PreviousParticipant)
        settings.change(Control.PreviousParticipant)
        assertEquals(Preferences.MAX_PARTICIPANT, settings.participant)
        assertEquals(listOf(0, 1, 2, 1, 0, Preferences.MAX_PARTICIPANT), seen)
    }

    @Test
    fun theShineWarningIsOnUntilSwitchedOffAndReachesTheHooks() {
        // D-096.
        val context: Context = ApplicationProvider.getApplicationContext()
        val store = context.getSharedPreferences("d096_test", Context.MODE_PRIVATE)
        store.edit().clear().commit()
        val seen = mutableListOf<Boolean>()
        val settings =
            LiveSettings(
                Preferences(store),
                Haptics(context),
                inStudy = false,
                applySpeed = {},
                hooks = TestingHooks(onGlare = { seen += it }),
            )
        assertTrue(settings.glareWarning)
        assertEquals(Phrase.GLARE_ON, settings.spoken(Control.ToggleGlare)?.first)
        settings.change(Control.ToggleGlare)
        assertFalse(Preferences(store).glareWarning)
        assertEquals(Phrase.GLARE_OFF, settings.spoken(Control.ToggleGlare)?.first)
        assertEquals(listOf(true, false), seen)
    }

    @Test
    fun theVibrationTestIsInSettingsForEveryProfile() {
        assertTrue(Control.TestVibration in controlsFor(Screen.Settings, all))
    }

    @Test
    fun eachVibrationTestTapPlaysTheNextWayAndKeepsIt() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val store = context.getSharedPreferences("vibration_test", Context.MODE_PRIVATE)
        store.edit().clear().commit()
        val haptics = Haptics(context)
        val played = mutableListOf<String>()
        haptics.onPlay = { played += it }
        val settings = LiveSettings(Preferences(store), haptics, inStudy = false, applySpeed = {})
        haptics.chosenRoute = Haptics.Route.WAVEFORM

        assertTrue(settings.change(Control.TestVibration))
        assertTrue(settings.change(Control.TestVibration))
        assertEquals(listOf("TEST_FULL", "TEST_TIMINGS"), played)
        assertEquals("3", settings.spoken(Control.TestVibration)?.second?.get("number"))

        val restarted = Haptics(context)
        LiveSettings(Preferences(store), restarted, inStudy = false, applySpeed = {})
        assertEquals(Haptics.Route.TIMINGS, restarted.route)
    }
}
