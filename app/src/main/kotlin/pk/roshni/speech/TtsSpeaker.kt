package pk.roshni.speech

import android.content.Context
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import android.util.Log
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.phrase.Spoken
import pk.roshni.core.text.Abbreviations
import pk.roshni.core.text.SpokenDigits
import java.util.concurrent.ConcurrentHashMap

/**
 * Speaks through the device's TextToSpeech engine with a Pakistani Urdu voice.
 *
 * Asks for the Google engine by name when it is installed, then chooses an Urdu
 * voice that does not need the network, ur-PK first, ur-IN as a fallback. Spike A
 * found ur-pk-x-cfn-local on the Google engine. If no offline Urdu voice exists,
 * [isReady] stays false and the app falls back to the phrase clips once lands.
 * Utterances use QUEUE_FLUSH so a new answer replaces the old one. Logs carry phrase
 * names only, never rendered text.
 *
 * The voice is set without setting the language after it. Setting the language put the
 * engine back on its default ur-PK voice, which can be the network one, and answers then
 * waited on the network now and then, found by a tester on 2026-10-25. The voice in
 * use is logged once, and the delay from each call to the first sound is logged in ms.
 *
 * English mode, An offline English voice is found at start too. Before each
 * sentence the voice for the spoken language is put in place when it is not already.
 * Only offline voices are ever chosen, and the language is still never set.
 */
class TtsSpeaker(
    context: Context,
    private val onReady: (Boolean) -> Unit = {},
) : Speaker {
    private val engine: TextToSpeech =
        TextToSpeech(
            context.applicationContext,
            { status -> initialise(status) },
            chooseEngine(TextToSpeech(context.applicationContext, null).use { it.engines.map { e -> e.name } }),
        )
    private var utteranceCount = 0
    private val calledAt = ConcurrentHashMap<String, Long>()
    private var urduVoice: Voice? = null
    private var englishVoice: Voice? = null
    private var current: Voice? = null

    /**
     * Told when an utterance starts and ends, with its phrase, so the study log
     * can time press to first spoken word from the engine itself, not from the call.
     */
    var onProgress: (Phrase, Boolean) -> Unit = { _, _ -> }

    @Volatile
    override var isReady: Boolean = false
        private set

    private fun initialise(status: Int) {
        if (status != TextToSpeech.SUCCESS) {
            Log.w(TAG, "engine init failed, status $status")
            onReady(false)
            return
        }
        val offline = engine.voices.orEmpty().filter { !it.isNetworkConnectionRequired }
        urduVoice =
            offline
                .filter { it.locale.language == URDU }
                .sortedBy { if (it.locale.country == PAKISTAN) 0 else 1 }
                .firstOrNull()
        // The English mode uses an offline English voice when the phone has one.
        englishVoice =
            offline
                .filter { it.locale.language == ENGLISH }
                .sortedWith(
                    compareBy({
                        ENGLISH_COUNTRIES.indexOf(it.locale.country).takeIf { at ->
                            at >= 0
                        } ?: LAST
                    }, { it.name }),
                ).firstOrNull()
        val voice = wantedVoice()
        if (voice == null) {
            Log.w(TAG, "no offline urdu voice")
            onReady(false)
            return
        }
        use(voice)
        val used = engine.voice
        Log.i(TAG, "voice ${used?.name}, network ${used?.isNetworkConnectionRequired}")
        engine.setOnUtteranceProgressListener(
            object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    utteranceId?.let(calledAt::remove)?.let { called ->
                        Log.i(
                            TAG,
                            "start ${phraseOf(utteranceId)?.name} in ${SystemClock.elapsedRealtime() - called} ms",
                        )
                    }
                    report(utteranceId, started = true)
                }

                override fun onDone(utteranceId: String?) = report(utteranceId, started = false)

                /** A newer utterance flushed this one. It still ended, so the log gets its end. */
                override fun onStop(
                    utteranceId: String?,
                    interrupted: Boolean,
                ) {
                    utteranceId?.let(calledAt::remove)
                    report(utteranceId, started = false)
                }

                @Deprecated("Deprecated in Java")
                override fun onError(utteranceId: String?) {
                    utteranceId?.let(calledAt::remove)
                    report(utteranceId, started = false)
                }
            },
        )
        isReady = true
        Log.i(TAG, "ready with voice ${voice.name}")
        onReady(true)
    }

    /**
     * The voice for the spoken language. Urdu needs the Urdu voice, as before.
     * English falls back to the Urdu voice on a phone with no offline English voice.
     */
    private fun wantedVoice(): Voice? = if (Spoken.english) englishVoice ?: urduVoice else urduVoice ?: current

    private fun use(voice: Voice) {
        engine.voice = voice
        if (engine.voice?.name != voice.name) engine.voice = voice
        current = voice
    }

    override val isSpeaking: Boolean
        get() = isReady && engine.isSpeaking

    override fun speak(
        phrase: Phrase,
        args: Map<String, String>,
    ) {
        if (!isReady) {
            Log.w(TAG, "not ready, dropped ${phrase.name}")
            return
        }
        utteranceCount += 1
        // A phrase with a wrong slot, or an engine that died, loses one sentence and not the app.
        try {
            val wanted = wantedVoice()
            if (wanted != null && wanted.name != current?.name) {
                use(wanted)
                Log.i(TAG, "voice ${wanted.name}")
            }
            val text = phrase.render(spokenArgs(args))
            val id = "${phrase.name}-$utteranceCount"
            calledAt[id] = SystemClock.elapsedRealtime()
            val result = engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, id)
            if (result != TextToSpeech.SUCCESS) Log.w(TAG, "speak failed for ${phrase.name}, result $result")
        } catch (
            @Suppress("TooGenericExceptionCaught") error: Exception,
        ) {
            Log.e(TAG, "speak threw for ${phrase.name}", error)
        }
    }

    private fun report(
        utteranceId: String?,
        started: Boolean,
    ) {
        val phrase = phraseOf(utteranceId) ?: return
        onProgress(phrase, started)
    }

    /** The voice speed setting, 1 is the engine's normal rate. */
    fun setRate(rate: Float) {
        engine.setSpeechRate(rate)
    }

    override fun stop() {
        engine.stop()
    }

    override fun shutdown() {
        engine.shutdown()
        isReady = false
    }

    companion object {
        private const val TAG = "TtsSpeaker"
        private const val URDU = "ur"
        private const val PAKISTAN = "PK"
        private const val ENGLISH = "en"
        private const val LAST = 99

        /** English voices in order of choice. Any other offline English voice comes after these. */
        private val ENGLISH_COUNTRIES = listOf("GB", "US", "IN")
        private const val TEXT_SLOT = "text"
        const val GOOGLE_ENGINE = "com.google.android.tts"

        /**
         * The Google engine by name when it is installed, otherwise the device default.
         * Samsung phones default to Samsung TTS, which has no Urdu, while Google TTS sits
         * installed and unused. Found on a Galaxy A21s on 2026-09-20, Spike A phone run.
         */
        fun chooseEngine(installed: List<String>): String? = GOOGLE_ENGINE.takeIf { it in installed }

        /**
         * Printed text, the only slot that holds raw digits, is reworded for the voice
         * here and nowhere earlier, so captions and test logs keep what was printed.
         * Short forms such as Rs and ml are said as words first, money number first.
         */
        fun spokenArgs(args: Map<String, String>): Map<String, String> =
            args.mapValues { (slot, value) ->
                if (slot == TEXT_SLOT) SpokenDigits.forSpeech(Abbreviations.forSpeech(value)) else value
            }

        /** Utterance ids are the phrase name, a dash and a count. */
        fun phraseOf(utteranceId: String?): Phrase? {
            val name = utteranceId?.substringBeforeLast('-') ?: return null
            return Phrase.entries.firstOrNull { it.name == name }
        }

        private inline fun <T> TextToSpeech.use(block: (TextToSpeech) -> T): T =
            try {
                block(this)
            } finally {
                shutdown()
            }
    }
}
