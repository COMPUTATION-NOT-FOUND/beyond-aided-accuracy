package pk.roshni.modes

import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.tier.Tier
import pk.roshni.core.urdu.UrduWords
import pk.roshni.flow.Answer
import pk.roshni.text.TextBlock
import pk.roshni.text.TextBox
import pk.roshni.text.TextSource
import java.time.LocalDate

/**
 * Backlog P5-03, P5-04, P5-05. Registry T-018.
 *
 * Fake text source, real parser and Urdu words. Protects the tier rules, the no
 * verdict rule, the two readings path, and the largest block rule for Read.
 */
class HandlersTest {
    private val today = LocalDate.of(2026, 9, 20)
    private val frame = RgbaFrame(2, 2, ByteArray(16))

    private fun source(vararg blocks: TextBlock?): TextSource =
        object : TextSource {
            override suspend fun read(frame: RgbaFrame): List<TextBlock>? =
                if (blocks.size == 1 && blocks[0] == null) null else blocks.filterNotNull()
        }

    /** One list of blocks per frame. The last frame repeats. */
    private fun frames(vararg pages: List<TextBlock>): TextSource =
        object : TextSource {
            private var next = 0

            override suspend fun read(frame: RgbaFrame): List<TextBlock> = pages[minOf(next++, pages.size - 1)]
        }

    private suspend fun ExpiryHandler.twoFrames(): Answer {
        answer(frame)
        return answer(frame)
    }

    private fun page(vararg lines: String): List<TextBlock> =
        lines.mapIndexed { n, line ->
            TextBlock(line, 100, 0.9f, TextBox(100f, 100f + n * 60f, 700f, 130f + n * 60f))
        }

    private fun expiry(vararg blocks: TextBlock?) = ExpiryHandler(source(*blocks), today = { today })

    private fun productDate(
        name: String?,
        vararg blocks: TextBlock?,
    ) = ExpiryHandler(source(*blocks), today = { today }, namer = { name })

    @Test
    fun productAndDateSaysTheNameBeforeTheDate() =
        runTest {
            val answer = productDate("دودھ", TextBlock("EXP 25/04/2027", 100)).twoFrames()
            assertEquals(Phrase.PRODUCT_DATE, answer.phrase)
            assertEquals("دودھ", answer.args["name"])
            assertEquals(Tier.HIGH, answer.tier)
        }

    @Test
    fun expiryAndManufactureAreBothSaid() =
        runTest {
            val blocks = arrayOf(TextBlock("MFG 15/03/2026", 100), TextBlock("EXP 25/04/2027", 100))
            assertEquals(Phrase.DATES_BOTH, expiry(*blocks).answer(frame).phrase)
            val named = productDate("دودھ", *blocks).answer(frame)
            assertEquals(Phrase.PRODUCT_DATES_BOTH, named.phrase)
            assertEquals(UrduWords.date(java.time.LocalDate.of(2026, 3, 15)), named.args["made"])
        }

    @Test
    fun productAndDateAsksToTurnThatProduct() =
        runTest {
            val answer = productDate("دودھ", TextBlock("Olpers milk", 100)).answer(frame)
            assertEquals(Phrase.NO_DATE, answer.phrase)
            assertEquals(Phrase.PRODUCT_TURN, answer.searchPrompt)
            assertEquals(mapOf("name" to "دودھ"), answer.searchArgs)
        }

    @Test
    fun anUnnamedProductFallsBackToThePlainDate() =
        runTest {
            assertEquals(Phrase.DATE_READS, productDate(null, TextBlock("EXP 25/04/2027", 100)).answer(frame).phrase)
            assertEquals(Phrase.TURN_PACK, productDate(null, TextBlock("milk", 100)).answer(frame).searchPrompt)
        }

    @Test
    fun labelledExpiryDateIsHighAndSpokenWithRelative() =
        runTest {
            val answer = expiry(TextBlock("EXP 25/04/2026", 100)).twoFrames()
            assertEquals(Phrase.DATE_READS, answer.phrase)
            assertEquals(Tier.HIGH, answer.tier)
            assertFalse(answer.wantsMore)
            assertEquals("پچیس اپریل دو ہزار چھبیس", answer.args["date"])
            assertEquals("چار مہینے پہلے", answer.args["relative"])
        }

    @Test
    fun oneFrameOfALabelledDateIsMediumAndLooksAgain() =
        runTest {
            val answer = expiry(TextBlock("EXP 25/04/2026", 100)).answer(frame)
            assertEquals(Tier.MEDIUM, answer.tier)
            assertTrue(answer.wantsMore)
        }

    @Test
    fun twoGoodFramesOutvoteAMisreadYear() =
        runTest {
            val wrong = listOf(TextBlock("EXP 13 MAR 2026", 100))
            val right = listOf(TextBlock("EXP 13 MAR 2028", 100))
            val handler = ExpiryHandler(frames(wrong, right, right), today = { today })
            handler.answer(frame)
            assertTrue(handler.answer(frame).wantsMore)
            val answer = handler.answer(frame)
            assertEquals(UrduWords.date(LocalDate.of(2028, 3, 13)), answer.args["date"])
            assertEquals(Tier.HIGH, answer.tier)
            assertFalse(answer.wantsMore)
        }

    @Test
    fun framesThatNeverAgreeStopAndStayMedium() =
        runTest {
            val pages = (1..4).map { listOf(TextBlock("EXP 13 MAR 202$it", 100)) }
            val handler = ExpiryHandler(frames(*pages.toTypedArray()), today = { today })
            repeat(3) { assertTrue(handler.answer(frame).wantsMore) }
            val answer = handler.answer(frame)
            assertFalse(answer.wantsMore)
            assertEquals(Tier.MEDIUM, answer.tier)
        }

    @Test
    fun aNewPressForgetsTheVotesOfTheLastPack() =
        runTest {
            val handler = expiry(TextBlock("EXP 25/04/2026", 100))
            handler.twoFrames()
            handler.startPress()
            assertEquals(Tier.MEDIUM, handler.answer(frame).tier)
        }

    @Test
    fun aDateSplitAcrossPiecesOfOneRowIsJoined() =
        runTest {
            val blocks =
                listOf(
                    TextBlock("EXP", 100, 0.9f, TextBox(100f, 100f, 180f, 130f)),
                    TextBlock("15 July", 100, 0.9f, TextBox(200f, 100f, 320f, 130f)),
                    TextBlock("2027", 100, 0.9f, TextBox(340f, 100f, 420f, 130f)),
                )
            val answer = ExpiryHandler(frames(blocks), today = { today }).answer(frame)
            assertEquals(UrduWords.date(LocalDate.of(2027, 7, 15)), answer.args["date"])
        }

    @Test
    fun unlabelledSingleDateIsMedium() =
        runTest {
            val answer = expiry(TextBlock("25/04/2027", 100)).answer(frame)
            assertEquals(Phrase.DATE_READS, answer.phrase)
            assertEquals(Tier.MEDIUM, answer.tier)
            assertEquals("سات مہینے بعد", answer.args["relative"])
        }

    @Test
    fun monthOnlyDateSpeaksMonthAndYearAndCountsToMonthEnd() =
        runTest {
            val answer = expiry(TextBlock("EXP 10/2026", 100)).answer(frame)
            assertEquals("اکتوبر دو ہزار چھبیس", answer.args["date"])
            assertEquals("ایک مہینے بعد", answer.args["relative"])
        }

    @Test
    fun ambiguousDateSpeaksBothReadingsAsMedium() =
        runTest {
            val answer = expiry(TextBlock("EXP 03/04/2026", 100)).answer(frame)
            assertEquals(Phrase.DATE_TWO_READINGS, answer.phrase)
            assertEquals(Tier.MEDIUM, answer.tier)
            assertEquals(setOf("تین اپریل دو ہزار چھبیس", "چار مارچ دو ہزار چھبیس"), answer.args.values.toSet())
        }

    @Test
    fun manufactureAndOtherDatePicksTheOther() =
        runTest {
            val answer = expiry(TextBlock("MFG 15/01/2026", 50), TextBlock("15/01/2027", 50)).answer(frame)
            assertEquals(Phrase.DATE_READS, answer.phrase)
            assertEquals("پندرہ جنوری دو ہزار ستائیس", answer.args["date"])
        }

    @Test
    fun twoUnlabelledDatesSpeakTheTwoLatest() =
        runTest {
            val answer = expiry(TextBlock("15/01/2025 15/01/2026 15/01/2027", 50)).answer(frame)
            assertEquals(Phrase.DATE_TWO_READINGS, answer.phrase)
            assertEquals("پندرہ جنوری دو ہزار ستائیس", answer.args["first"])
            assertEquals("پندرہ جنوری دو ہزار چھبیس", answer.args["second"])
        }

    @Test
    fun noDateIsLow() =
        runTest {
            val answer = expiry(TextBlock("Olpers full cream milk", 100)).answer(frame)
            assertEquals(Phrase.NO_DATE, answer.phrase)
            assertEquals(Tier.LOW, answer.tier)
            assertEquals(Phrase.TURN_PACK, answer.searchPrompt)
        }

    @Test
    fun recogniserFailureIsNotSure() =
        runTest {
            val answer = expiry(null).answer(frame)
            assertEquals(Phrase.NOT_SURE_TRY_AGAIN, answer.phrase)
            assertEquals(Tier.LOW, answer.tier)
        }

    @Test
    fun expiryNeverSpeaksAVerdict() =
        runTest {
            for (text in listOf("EXP 01/01/2020", "EXP 01/01/2030", "BEST BEFORE 09/2026")) {
                val answer = expiry(TextBlock(text, 100)).answer(frame)
                val spoken = answer.phrase.render(answer.args)
                for (verdict in listOf("خراب", "محفوظ", "ٹھیک")) {
                    assertFalse("'$spoken' contains $verdict", spoken.contains(verdict))
                }
            }
        }

    @Test
    fun readSpeaksBlocksTopToBottomUpToTheWordLimit() =
        runTest {
            val handler =
                ReadHandler(
                    source(
                        TextBlock("OLPERS", 300),
                        TextBlock("FULL  CREAM\nMILK", 200),
                        TextBlock("EXP 25/04/2026", 900),
                    ),
                    maxWords = 4,
                    today = { today },
                )
            assertEquals(Tier.MEDIUM, handler.answer(frame).tier)
            val answer = handler.answer(frame)
            assertEquals(Phrase.DATE_THEN_TEXT, answer.phrase)
            assertEquals(Tier.HIGH, answer.tier)
            assertEquals("OLPERS FULL CREAM MILK", answer.args["text"])
            assertEquals(UrduWords.date(LocalDate.of(2026, 4, 25)), answer.args["date"])
        }

    @Test
    fun readWithoutADateSpeaksTheTextOnly() =
        runTest {
            val answer = ReadHandler(source(TextBlock("OLPERS MILK", 100)), today = { today }).answer(frame)
            assertEquals(Phrase.TEXT_READS, answer.phrase)
            assertEquals("OLPERS MILK", answer.args["text"])
        }

    @Test
    fun readWithNoTextIsLow() =
        runTest {
            assertEquals(Phrase.NO_TEXT, ReadHandler(source()).answer(frame).phrase)
            assertEquals(Phrase.NO_TEXT, ReadHandler(source(TextBlock("   ", 10))).answer(frame).phrase)
        }

    @Test
    fun readDropsBlocksTheRecogniserDoesNotTrust() =
        runTest {
            val handler = ReadHandler(source(TextBlock("Jvaw lIl", 200, 0.3f), TextBlock("OLPERS MILK", 100, 0.9f)))
            assertEquals("OLPERS MILK", handler.answer(frame).args["text"])
        }

    @Test
    fun readOfMostlyNoiseIsNotSure() =
        runTest {
            val answer = ReadHandler(source(TextBlock("lIl Jvw ~~ x MILK", 200))).answer(frame)
            assertEquals(Phrase.NOT_SURE_TRY_AGAIN, answer.phrase)
            assertEquals(Tier.LOW, answer.tier)
        }

    @Test
    fun readOfOnlyUntrustedTextIsNotSure() =
        runTest {
            val answer = ReadHandler(source(TextBlock("OLPERS", 200, 0.2f)), today = { today }).answer(frame)
            assertEquals(Phrase.NOT_SURE_TRY_AGAIN, answer.phrase)
        }

    @Test
    fun readDropsTheOddJunkWordButKeepsTheRest() =
        runTest {
            val answer = ReadHandler(source(TextBlock("FULL CREAM lIl MILK", 200)), today = { today }).answer(frame)
            assertEquals("FULL CREAM MILK", answer.args["text"])
        }

    private val longPage =
        page(
            "Shan Foods Private Limited makes good spice mixes for home cooks",
            "Ingredients are salt and chilli and garlic and ginger and cumin",
            "Keep in a cool dry place away from the sun and the damp",
        )

    @Test
    fun aLongPageIsSaidOnePartAtATimeFromMemory() =
        runTest {
            val source = CountingSource(longPage)
            val handler = ReadHandler(source, today = { today })
            val first = handler.answer(frame)
            assertEquals(Phrase.TEXT_READS_MORE, first.phrase)
            assertTrue(handler.isOpen)
            val reads = source.reads
            assertEquals(first, handler.repeat()?.copy(wantsMore = true))
            val second = handler.next()
            assertEquals(Phrase.PART_READS, second.phrase)
            assertEquals(second, handler.repeat())
            handler.next()
            assertEquals(Phrase.READ_FINISHED, handler.next().phrase)
            assertFalse(handler.isOpen)
            assertNull(handler.repeat())
            assertEquals(reads, source.reads)
        }

    @Test
    fun aLongPageWithFactsStartsWithItsSummaryThenPartOne() =
        runTest {
            val page =
                page(
                    "Shan Foods Private Limited makes good spice mixes for home cooks",
                    "Ingredients are salt and chilli and garlic and ginger and cumin",
                    "Price: Rs 250",
                )
            val handler = ReadHandler(CountingSource(page), today = { today })
            val first = handler.answer(frame)
            assertEquals(Phrase.SUMMARY_READS, first.phrase)
            assertTrue(first.args.getValue("text").endsWith("Price: Rs 250"))
            val second = handler.next()
            assertEquals(Phrase.PART_READS, second.phrase)
            assertTrue(second.args.getValue("text").startsWith("Shan Foods"))
        }

    @Test
    fun aShortPageOpensNoPage() =
        runTest {
            val handler = ReadHandler(source(TextBlock("OLPERS MILK", 100)), today = { today })
            handler.answer(frame)
            assertFalse(handler.isOpen)
        }

    @Test
    fun aLaterPressOnTheSamePageKeepsThePlace() =
        runTest {
            val handler = ReadHandler(frames(longPage), today = { today })
            handler.answer(frame)
            val place = handler.next().args["text"]
            handler.startPress()
            val again = handler.answer(frame)
            assertEquals(Phrase.PART_READS, again.phrase)
            assertEquals(place, again.args["text"])
        }

    @Test
    fun aPressOnAnotherPageStartsAgain() =
        runTest {
            val other = page("National White Karahi masala", "Net weight forty grams only")
            val handler = ReadHandler(frames(longPage, other), today = { today })
            handler.answer(frame)
            handler.next()
            handler.startPress()
            val answer = handler.answer(frame)
            assertEquals(Phrase.TEXT_READS, answer.phrase)
            assertTrue(answer.args.getValue("text").startsWith("National"))
        }

    @Test
    fun aHandThatMovesInsideOnePressKeepsTheVotes() =
        runTest {
            val one = page("Shan Foods Limited", "EXP 13 MAR 2028")
            val other = page("Ingredients salt chilli garlic", "EXP 13 MAR 2028")
            val handler = ReadHandler(frames(one, other), today = { today })
            handler.answer(frame)
            val answer = handler.answer(frame)
            assertEquals(Tier.HIGH, answer.tier)
            assertFalse(answer.wantsMore)
        }

    @Test
    fun theDateRowIsNotSaidAgainAsText() =
        runTest {
            val handler = ReadHandler(frames(page("OLPERS MILK", "EXP 25/04/2027")), today = { today })
            handler.answer(frame)
            val answer = handler.answer(frame)
            assertEquals(Phrase.DATE_THEN_TEXT, answer.phrase)
            assertEquals("OLPERS MILK", answer.args["text"])
        }

    @Test
    fun readStopsLookingAfterTheMostFrames() =
        runTest {
            val pages = (1..4).map { page("Plain words number $it", "EXP 13 MAR 202$it") }
            val handler = ReadHandler(frames(*pages.toTypedArray()), today = { today })
            repeat(3) { assertTrue(handler.answer(frame).wantsMore) }
            assertFalse(handler.answer(frame).wantsMore)
        }

    private class CountingSource(
        private val blocks: List<TextBlock>,
    ) : TextSource {
        var reads = 0

        override suspend fun read(frame: RgbaFrame): List<TextBlock> {
            reads += 1
            return blocks
        }
    }

    @Test
    fun readWithRecogniserFailureIsNotSure() =
        runTest {
            assertEquals(Phrase.NOT_SURE_TRY_AGAIN, ReadHandler(source(null)).answer(frame).phrase)
        }
}
