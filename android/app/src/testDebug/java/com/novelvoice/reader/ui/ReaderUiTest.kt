package com.novelvoice.reader.ui

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Text
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.swipeLeft
import androidx.compose.ui.test.swipeRight
import androidx.compose.ui.unit.dp
import com.novelvoice.reader.data.TimelineSegment
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class ReaderUiTest {
    @get:Rule val compose = createComposeRule()

    private val pages = List(5) { ReaderPage(it, it == 0, emptyList()) }
    private val mounted = mutableListOf<Int>()
    private val changes = mutableListOf<Pair<Int, Boolean>>()
    private var current by mutableIntStateOf(0)
    private var followPage by mutableStateOf<Int?>(null)

    private fun showPager() {
        compose.setContent {
            CoverPageReader(
                pages, current, ReaderThemeMode.PAPER,
                hasPrevChapter = false, hasNextChapter = false,
                prevChapterTitle = "", nextChapterTitle = "",
                isChromeVisible = false, isListeningMode = false, hasPendingListenConfirm = false,
                followPage = followPage,
                onPageChanged = { index, manual ->
                    changes.add(index to manual)
                    current = index
                },
                onPrevChapter = {}, onNextChapter = {}, onToggleChrome = {},
                onDismissPendingListen = {}, onBoundaryToast = {},
                modifier = Modifier.testTag("reader"),
            ) { page, _ ->
                DisposableEffect(page.pageIndex) {
                    mounted.add(page.pageIndex)
                    onDispose { }
                }
                Box(Modifier.fillMaxSize()) { Text("page " + page.pageIndex) }
            }
        }
    }

    @Test fun audioJumpShowsOnlyDestinationAndKeepsItsComposition() {
        showPager()
        compose.runOnIdle { followPage = 3 }
        compose.onNodeWithText("page 3").assertExists()
        compose.runOnIdle { followPage = 4 }
        compose.onNodeWithText("page 4").assertExists()
        compose.runOnIdle { followPage = 1 }
        compose.onNodeWithText("page 1").assertExists()
        compose.runOnIdle {
            assertEquals(listOf(0, 3, 4, 1), mounted)
            assertEquals(listOf(3 to false, 4 to false, 1 to false), changes)
        }
    }

    @Test fun fingerTurnsAreManualAndCannotGoPastStart() {
        showPager()
        val reader = compose.onNodeWithTag("reader")
        reader.performTouchInput { swipeRight() }
        reader.performTouchInput { swipeLeft() }
        reader.performTouchInput { swipeRight() }
        compose.runOnIdle {
            assertEquals(listOf(1 to true, 0 to true), changes)
            assertEquals(listOf(0, 1, 0), mounted)
        }
    }

    @Test fun aCancelledOrShortDragReturnsToTheSameComposedPage() {
        showPager()
        val reader = compose.onNodeWithTag("reader")
        reader.performTouchInput {
            down(center)
            moveBy(Offset(-width * 0.4f, 0f))
            cancel()
        }
        reader.performTouchInput {
            down(center)
            moveBy(Offset(-width * 0.1f, 0f), 200)
            up()
        }
        compose.onNodeWithText("page 0").assertExists()
        compose.onNodeWithText("page 1").assertDoesNotExist()
        compose.runOnIdle {
            assertTrue(changes.isEmpty())
            assertEquals(1, mounted.count { it == 0 })
        }
    }

    @Test fun audioAdvancingMidTurnIsNotLost() {
        showPager()
        compose.mainClock.autoAdvance = false
        compose.runOnUiThread { followPage = 2 }
        // BoxWithConstraints subcomposes during the Android layout pass. Flush
        // that pass between frames while the Compose animation clock is paused.
        repeat(6) {
            compose.mainClock.advanceTimeByFrame()
            compose.waitForIdle()
        }
        compose.runOnIdle {
            assertEquals(listOf(0, 2), mounted)
            assertTrue("first turn should still be moving", changes.isEmpty())
        }
        compose.onNodeWithText("page 2").assertExists()
        compose.onNodeWithText("page 1").assertDoesNotExist()
        compose.runOnUiThread { followPage = 4 }
        compose.mainClock.autoAdvance = true
        compose.onNodeWithText("page 4").assertExists()
        compose.runOnIdle { assertEquals(listOf(2 to false, 4 to false), changes) }
    }

    @Test fun highlightingAndBookmarksDoNotShiftNextSentence() {
        var active by mutableStateOf(false)
        var marked by mutableStateOf(false)
        compose.setContent {
            Column(Modifier.width(260.dp)) {
                SegmentBlock(
                    seg = TimelineSegment(1, text = "这段文字需要换行，朗读时也不能让下一句上下移动。"),
                    isActive = active, isPendingConfirm = false, isBookmarked = marked,
                    settings = ReaderSettings(), onTapWithFraction = {}, onLongPress = {},
                )
                Text("下一句")
            }
        }
        fun bounds() = compose.onNodeWithText("下一句").fetchSemanticsNode().boundsInRoot
        val original = bounds()
        compose.runOnIdle { active = true }
        assertEquals(original, bounds())
        compose.runOnIdle { marked = true }
        assertEquals(original, bounds())
        compose.runOnIdle { active = false }
        assertEquals(original, bounds())
    }
}
