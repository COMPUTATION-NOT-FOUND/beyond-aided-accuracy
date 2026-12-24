package pk.roshni.speech

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.Voice
import androidx.test.core.app.ApplicationProvider
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowTextToSpeech
import pk.roshni.core.phrase.Language
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.phrase.Spoken
import java.util.Locale

/**
 * Backlog P2-02. Registry T-008.
 *
 * Robolectric's ShadowTextToSpeech stands in for the engine. These tests protect
 * the voice choice, the flush behaviour, and the rule that nothing is spoken
 * before the engine is ready.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class TtsSpeakerTest {
    private val context: Context = ApplicationProvider.getApplicationContext()

    @After
    fun reset() {
        Spoken.language = Language.URDU
        ShadowTextToSpeech.reset()
    }

    @Test
    fun englishModeSpeaksEnglishWithAnOfflineEnglishVoice() {
        Spoken.language = Language.ENGLISH
        val (speaker, shadow) = start(voice("en-US", true), voice("en-US", false), voice("ur-PK", false))
        assertTrue(speaker.isReady)
        assertEquals("en-US-local", shadow.currentVoice.name)
        speaker.speak(Phrase.NOTE_IS, mapOf("amount" to "five hundred"))
        assertEquals("This is a five hundred rupee note", shadow.lastSpokenText)
    }

    @Test
    fun theVoiceFollowsTheLanguageWhileRunning() {
        val (speaker, shadow) = start(voice("en-GB", false), voice("ur-PK", false))
        assertEquals("ur-PK-local", shadow.currentVoice.name)
        Spoken.language = Language.ENGLISH
        speaker.speak(Phrase.READY)
        assertEquals("en-GB-local", shadow.currentVoice.name)
        Spoken.language = Language.URDU
        speaker.speak(Phrase.READY)
        assertEquals("ur-PK-local", shadow.currentVoice.name)
        assertEquals(Phrase.READY.urdu, shadow.lastSpokenText)
    }

    @Test
    fun englishModeKeepsTheUrduVoiceWhenNoEnglishVoiceIsOffline() {
        Spoken.language = Language.ENGLISH
        val (speaker, shadow) = start(voice("en-US", true), voice("ur-PK", false))
        assertTrue(speaker.isReady)
        assertEquals("ur-PK-local", shadow.currentVoice.name)
    }

    private fun voice(
        tag: String,
        network: Boolean,
    ) = Voice(
        "$tag-${if (network) "net" else "local"}",
        Locale.forLanguageTag(tag),
        Voice.QUALITY_NORMAL,
        Voice.LATENCY_NORMAL,
        network,
        emptySet(),
    )

    private fun start(vararg voices: Voice): Pair<TtsSpeaker, ShadowTextToSpeech> {
        voices.forEach { ShadowTextToSpeech.addVoice(it) }
        var readyResult: Boolean? = null
        val speaker = TtsSpeaker(context) { readyResult = it }
        val shadow = shadowOf(ShadowTextToSpeech.getLastTextToSpeechInstance())
        shadow.onInitListener.onInit(TextToSpeech.SUCCESS)
        assertEquals(speaker.isReady, readyResult)
        return speaker to shadow
    }

    @Test
    fun googleEngineIsChosenWhenInstalled() {
        assertEquals(
            "com.google.android.tts",
            TtsSpeaker.chooseEngine(listOf("com.samsung.SMT", "com.google.android.tts")),
        )
        assertNull(TtsSpeaker.chooseEngine(listOf("com.samsung.SMT")))
        assertNull(TtsSpeaker.chooseEngine(emptyList()))
    }

    @Test
    fun prefersOfflinePakistaniUrduVoice() {
        val (speaker, shadow) = start(voice("ur-IN", false), voice("ur-PK", true), voice("ur-PK", false))
        assertTrue(speaker.isReady)
        assertEquals("ur-PK-local", shadow.currentVoice.name)
        assertEquals(Locale.forLanguageTag("ur-PK"), shadow.currentVoice.locale)
    }

    @Test
    fun fallsBackToOfflineIndianUrdu() {
        val (speaker, shadow) = start(voice("ur-PK", true), voice("ur-IN", false))
        assertTrue(speaker.isReady)
        assertEquals("ur-IN-local", shadow.currentVoice.name)
    }

    @Test
    fun notReadyWithoutAnOfflineUrduVoice() {
        val (speaker, shadow) = start(voice("en-US", false), voice("ur-PK", true))
        assertFalse(speaker.isReady)
        speaker.speak(Phrase.READY)
        assertNull(shadow.lastSpokenText)
    }

    @Test
    fun engineFailureIsNotReady() {
        ShadowTextToSpeech.addVoice(voice("ur-PK", false))
        var readyResult: Boolean? = null
        val speaker = TtsSpeaker(context) { readyResult = it }
        shadowOf(ShadowTextToSpeech.getLastTextToSpeechInstance()).onInitListener.onInit(TextToSpeech.ERROR)
        assertFalse(speaker.isReady)
        assertEquals(false, readyResult)
    }

    @Test
    fun speaksRenderedPhraseAndFlushesTheQueue() {
        val (speaker, shadow) = start(voice("ur-PK", false))
        speaker.speak(Phrase.NOTE_IS, mapOf("amount" to "پانچ سو"))
        assertEquals("یہ پانچ سو روپے کا نوٹ ہے", shadow.lastSpokenText)
        assertEquals(TextToSpeech.QUEUE_FLUSH, shadow.queueMode)
    }

    @Test
    fun printedPhoneNumbersAreSpokenDigitByDigit() {
        val (speaker, shadow) = start(voice("ur-PK", false))
        speaker.speak(Phrase.TEXT_READS, mapOf("text" to "0300"))
        assertEquals("لکھا ہے صفر تین صفر صفر", shadow.lastSpokenText)
    }

    @Test
    fun onlyTheTextSlotIsReworded() {
        val args = mapOf("text" to "12345", "date" to "12345")
        val spoken = TtsSpeaker.spokenArgs(args)
        assertEquals("12345", spoken["date"])
        assertEquals("ایک دو تین، چار پانچ", spoken["text"])
    }

    @Test
    fun stopStopsTheEngine() {
        val (speaker, shadow) = start(voice("ur-PK", false))
        speaker.speak(Phrase.READY)
        assertFalse(shadow.isStopped)
        speaker.stop()
        assertTrue(shadow.isStopped)
    }

    @Test
    fun shutdownMakesItNotReady() {
        val (speaker, shadow) = start(voice("ur-PK", false))
        speaker.shutdown()
        assertFalse(speaker.isReady)
        assertTrue(shadow.isShutdown)
    }

    @Test
    fun utteranceIdsMapBackToTheirPhrase() {
        assertEquals(Phrase.NOTE_IS, TtsSpeaker.phraseOf("NOTE_IS-12"))
        assertEquals(Phrase.HELP_NOTE, TtsSpeaker.phraseOf("HELP_NOTE-1"))
        assertEquals(null, TtsSpeaker.phraseOf("something-3"))
        assertEquals(null, TtsSpeaker.phraseOf(null))
    }
}
