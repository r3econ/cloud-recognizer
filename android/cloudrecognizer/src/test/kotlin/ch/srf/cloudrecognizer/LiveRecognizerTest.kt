package ch.srf.cloudrecognizer

import ch.srf.cloudrecognizer.RecognitionResult.State
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import java.util.concurrent.CountDownLatch
import kotlin.concurrent.thread

class LiveRecognizerTest {
    private var now = 0.0

    private fun frame(label: String, brightness: Float = 120f) =
        FrameAnalysis(Fixtures.labels().map { if (it == label) 1f else 0f }.toFloatArray(), brightness)

    private fun <F> live(analyze: (F) -> FrameAnalysis) =
        LiveRecognizer(Fixtures.labels(), Fixtures.config(), analyze, { now })

    @Test
    fun rateLimitsToMaxFramesPerSecond() {
        val live = live<FrameAnalysis> { it }  // bundled maxFramesPerSecond = 5
        assertNotNull(live.process(frame("cumulus")))
        now = 0.1
        assertNull(live.process(frame("cumulus")))
        now = 0.2
        assertNotNull(live.process(frame("cumulus")))
    }

    @Test
    fun dropsFrameWhileBusy() {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val first = frame("cumulus")
        val live = live<Int> { n ->
            if (n == 1) {
                entered.countDown()
                release.await()
            }
            first
        }
        val worker = thread { live.process(1) }
        entered.await()
        now = 1.0  // well past the rate limit: only the busy flag can drop this frame
        assertNull(live.process(2))
        release.countDown()
        worker.join()
    }

    @Test
    fun smoothsAcrossFrames() {
        val live = live<FrameAnalysis> { it }
        live.process(frame("cumulus"))
        now = 0.2
        val result = checkNotNull(live.process(frame("stratus")))
        assertEquals(State.CLOUD, result.state)
        assertEquals(
            listOf(CloudPrediction(CloudType.CUMULUS, 0.5f), CloudPrediction(CloudType.STRATUS, 0.5f)),
            result.predictions.take(2),
        )
    }

    @Test
    fun darkFrameClearsHistory() {
        val live = live<FrameAnalysis> { it }
        live.process(frame("cumulus"))
        now = 0.2
        assertEquals(State.NOT_SKY, live.process(frame("cumulus", brightness = 5f))?.state)
        now = 0.4
        assertEquals(CloudPrediction(CloudType.STRATUS, 1f), live.process(frame("stratus"))?.predictions?.first())
    }

    @Test
    fun analyzeErrorReturnsNull() {
        val good = frame("cumulus")
        val live = live<Int> { n -> if (n == 0) throw CloudRecognizerException("unreadable") else good }
        assertNull(live.process(0))
        now = 0.2
        assertNotNull(live.process(1))
    }

    @Test
    fun recordsInferenceTime() {
        val live = live<FrameAnalysis> { it }
        assertNull(live.lastInferenceMillis)
        live.process(frame("cumulus"))
        assertNotNull(live.lastInferenceMillis)
    }
}
