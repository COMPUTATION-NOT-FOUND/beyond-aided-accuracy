package pk.roshni.core.tier

/** Which recogniser produced the score. Currency has stricter rules than the rest. */
enum class Feature { NOTE, PRODUCT, TEXT, FIND }

/** The haptic cue that goes with a tier. UNKNOWN shares the LOW cue on purpose. */
enum class HapticCue { HIGH, MEDIUM, LOW }

/**
 * What the app is allowed to say about a result.
 *
 * HIGH speaks the answer. MEDIUM speaks a hedged answer. LOW speaks not sure and
 * nothing else. UNKNOWN means the recogniser itself rejected the input, and the app
 * says it does not know this item. Currency never produces MEDIUM, see
 */
enum class Tier(
    val cue: HapticCue,
) {
    HIGH(HapticCue.HIGH),
    MEDIUM(HapticCue.MEDIUM),
    LOW(HapticCue.LOW),
    UNKNOWN(HapticCue.LOW),
}

/** Calibrated score cut points for one feature. Both in 0 to 1, medium no higher than high. */
data class Thresholds(
    val high: Double,
    val medium: Double,
) {
    init {
        require(high in 0.0..1.0 && medium in 0.0..1.0) { "thresholds must be in 0..1" }
        require(medium <= high) { "medium must not exceed high" }
    }
}

/**
 * Thresholds per feature plus where the numbers came from, so the report can cite it.
 * [source] is a report path or a decision ID, never a guess dressed as a fact.
 */
data class TierConfig(
    val thresholds: Map<Feature, Thresholds>,
    val source: String,
) {
    init {
        require(thresholds.keys.containsAll(Feature.entries)) { "every feature needs thresholds" }
    }

    companion object {
        /**
         * Placeholder numbers until tune them on held out unknown
         * sets. Deliberately conservative. Anything built on these must be retuned
         * before a participant sees it, and the source string says so.
         */
        val PROVISIONAL =
            TierConfig(
                thresholds =
                    mapOf(
                        Feature.NOTE to Thresholds(high = 0.95, medium = 0.95),
                        Feature.PRODUCT to Thresholds(high = 0.90, medium = 0.70),
                        Feature.TEXT to Thresholds(high = 0.85, medium = 0.60),
                        Feature.FIND to Thresholds(high = 0.90, medium = 0.70),
                    ),
                source = "provisional, not tuned, replace with the P3-05 and P4-04 reports",
            )
    }
}

/**
 * One pure function so the safety rules cannot drift between features.
 */
object TierPolicy {
    fun tierFor(
        feature: Feature,
        calibratedScore: Double,
        rejected: Boolean,
        config: TierConfig,
    ): Tier {
        require(calibratedScore in 0.0..1.0) { "calibrated score must be in 0..1" }
        if (rejected) return Tier.UNKNOWN
        val t = config.thresholds.getValue(feature)
        return when {
            calibratedScore >= t.high -> Tier.HIGH
            feature == Feature.NOTE -> Tier.LOW
            calibratedScore >= t.medium -> Tier.MEDIUM
            else -> Tier.LOW
        }
    }
}
