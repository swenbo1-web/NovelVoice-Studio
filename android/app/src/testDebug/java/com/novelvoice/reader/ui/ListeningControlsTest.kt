package com.novelvoice.reader.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.test.click
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.swipe
import androidx.compose.ui.unit.dp
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class ListeningControlsTest {
    @get:Rule val compose = createComposeRule()

    private var settings by mutableStateOf(ReaderSettings())
    private var small by mutableStateOf(false)
    private var visible by mutableStateOf(true)
    private var showLocate by mutableStateOf(false)
    private var saves = 0
    private val clicks = mutableListOf<String>()
    private val labels = listOf("暂停听书", "打开听书面板", "退出听书")

    private fun showControls() {
        compose.setContent {
            Box(
                (if (small) Modifier.size(230.dp, 170.dp) else Modifier.fillMaxSize()).testTag("screen")
            ) {
                Box(Modifier.fillMaxSize().clickable { clicks.add("正文") })
                if (visible) {
                    ListeningControls(
                        settings = settings,
                        isPlaying = true, showLocateButton = showLocate, onLocate = {
                            clicks.add("定位")
                            showLocate = false
                        },
                        onPositionChange = {
                            saves++
                            settings = settings.copy(listeningPosition = it)
                        },
                        onTogglePlayPause = { clicks.add(labels[0]) },
                        onOpenPanel = { clicks.add(labels[1]) },
                        onStopListening = { clicks.add(labels[2]) },
                    )
                }
            }
        }
    }

    private fun button(i: Int) = compose.onNodeWithContentDescription(labels[i])

    @Test fun locateSharesTheFloatingPlayerAndDisappearsAfterFollowingResumes() {
        showControls()
        compose.runOnIdle { small = true; showLocate = true }
        val locate = compose.onNodeWithContentDescription("定位当前句")
        locate.performTouchInput { click() }
        locate.assertDoesNotExist()
        button(0).assertExists()
        compose.runOnIdle { assertEquals(listOf("定位"), clicks) }
    }

    @Test fun draggingAnyControlMovesItWithoutClickingAndSavesOnlyOnRelease() {
        showControls()
        for (i in labels.indices) {
            val before = button(i).fetchSemanticsNode().boundsInRoot.center
            button(i).performTouchInput {
                val direction = if (i == 1) 1f else -1f
                swipe(center, center + Offset(width * 1.4f, height * 2f) * direction, 360)
            }
            val after = button(i).fetchSemanticsNode().boundsInRoot.center
            compose.runOnIdle {
                assertTrue(
                    "control $i moved from $before to $after, saved ${settings.listeningPosition} ($saves writes), clicks $clicks",
                    if (i == 1) after.x > before.x && after.y > before.y
                    else after.x < before.x && after.y < before.y,
                )
                assertEquals(i + 1, saves)
                assertTrue(clicks.isEmpty())
            }
        }
        val placed = button(0).fetchSemanticsNode().boundsInRoot
        compose.runOnIdle { visible = false }
        compose.runOnIdle { visible = true }
        assertEquals(placed, button(0).fetchSemanticsNode().boundsInRoot)
    }

    @Test fun cancelledDragLeavesSavedPositionAndPlaybackAlone() {
        showControls()
        val before = button(2).fetchSemanticsNode().boundsInRoot
        button(2).performTouchInput {
            down(center)
            moveBy(Offset(-90f, -120f))
            cancel()
        }
        assertEquals(before, button(2).fetchSemanticsNode().boundsInRoot)
        compose.runOnIdle {
            assertEquals(0, saves)
            assertTrue(clicks.isEmpty())
        }
    }

    @Test fun tapsStillWorkAndEmptySpaceReachesTheReader() {
        showControls()
        for (i in labels.indices) button(i).performTouchInput { click() }
        compose.onNodeWithTag("screen").performTouchInput { click(center) }
        compose.runOnIdle {
            assertEquals(labels + "正文", clicks)
            assertEquals(0, saves)
        }
    }

    @Test fun dragStaysInsideBoundsAndSurvivesSmallerViewport() {
        showControls()
        button(0).performTouchInput { swipe(center, center - Offset(4000f, 4000f), 500) }
        compose.runOnIdle {
            assertEquals(ListeningPosition(0f, 0f), settings.listeningPosition)
            small = true
        }
        button(2).performTouchInput { swipe(center, center + Offset(4000f, 4000f), 500) }
        val bounds = compose.onNodeWithTag("screen").fetchSemanticsNode().boundsInRoot
        val right = button(2).fetchSemanticsNode().boundsInRoot
        compose.runOnIdle {
            assertEquals(ListeningPosition(1f, 1f), settings.listeningPosition)
            assertTrue(right.right < bounds.right && right.bottom < bounds.bottom)
            assertTrue(clicks.isEmpty())
        }
    }
}
