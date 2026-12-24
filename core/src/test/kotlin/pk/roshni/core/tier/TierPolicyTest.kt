package pk.roshni.core.tier

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

/** Backlog P2-05. Registry T-006. Every branch of the policy. */
class TierPolicyTest {
    private val config =
        TierConfig(
            thresholds =
                mapOf(
                    Feature.NOTE to Thresholds(high = 0.9, medium = 0.9),
                    Feature.PRODUCT to Thresholds(high = 0.8, medium = 0.5),
                    Feature.TEXT to Thresholds(high = 0.8, medium = 0.5),
                    Feature.FIND to Thresholds(high = 0.8, medium = 0.5),
                ),
            source = "test",
        )

    private fun tier(
        feature: Feature,
        score: Double,
        rejected: Boolean = false,
    ) = TierPolicy.tierFor(feature, score, rejected, config)

    @Test
    fun rejectedIsUnknownWhateverTheScore() {
        for (feature in Feature.entries) {
            assertEquals(Tier.UNKNOWN, tier(feature, 1.0, rejected = true))
            assertEquals(Tier.UNKNOWN, tier(feature, 0.0, rejected = true))
        }
    }

    @Test
    fun noteHasOnlyHighAndLow() {
        assertEquals(Tier.HIGH, tier(Feature.NOTE, 0.9))
        assertEquals(Tier.HIGH, tier(Feature.NOTE, 1.0))
        assertEquals(Tier.LOW, tier(Feature.NOTE, 0.899))
        assertEquals(Tier.LOW, tier(Feature.NOTE, 0.6))
        assertEquals(Tier.LOW, tier(Feature.NOTE, 0.0))
    }

    @Test
    fun noteNeverReturnsMedium() {
        var score = 0.0
        while (score <= 1.0) {
            assertEquals("score $score", false, tier(Feature.NOTE, score) == Tier.MEDIUM)
            score += 0.01
        }
    }

    @Test
    fun otherFeaturesHaveThreeTiers() {
        for (feature in listOf(Feature.PRODUCT, Feature.TEXT, Feature.FIND)) {
            assertEquals(Tier.HIGH, tier(feature, 0.8))
            assertEquals(Tier.MEDIUM, tier(feature, 0.79))
            assertEquals(Tier.MEDIUM, tier(feature, 0.5))
            assertEquals(Tier.LOW, tier(feature, 0.49))
            assertEquals(Tier.LOW, tier(feature, 0.0))
        }
    }

    @Test
    fun unknownSharesTheLowCue() {
        assertEquals(HapticCue.LOW, Tier.UNKNOWN.cue)
        assertEquals(HapticCue.LOW, Tier.LOW.cue)
        assertEquals(HapticCue.MEDIUM, Tier.MEDIUM.cue)
        assertEquals(HapticCue.HIGH, Tier.HIGH.cue)
    }

    @Test
    fun scoreOutsideUnitIntervalIsRejected() {
        assertThrows(IllegalArgumentException::class.java) { tier(Feature.PRODUCT, 1.01) }
        assertThrows(IllegalArgumentException::class.java) { tier(Feature.PRODUCT, -0.01) }
    }

    @Test
    fun thresholdsMustBeOrderedAndInRange() {
        assertThrows(IllegalArgumentException::class.java) { Thresholds(high = 0.5, medium = 0.6) }
        assertThrows(IllegalArgumentException::class.java) { Thresholds(high = 1.5, medium = 0.5) }
    }

    @Test
    fun configMustCoverEveryFeature() {
        assertThrows(IllegalArgumentException::class.java) {
            TierConfig(mapOf(Feature.NOTE to Thresholds(0.9, 0.9)), "test")
        }
    }

    @Test
    fun provisionalConfigSaysItIsProvisional() {
        assertEquals(true, TierConfig.PROVISIONAL.source.contains("provisional"))
        assertEquals(
            TierConfig.PROVISIONAL.thresholds
                .getValue(Feature.NOTE)
                .high,
            TierConfig.PROVISIONAL.thresholds
                .getValue(Feature.NOTE)
                .medium,
            0.0,
        )
    }
}
