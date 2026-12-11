package ch.srf.cloudrecognizer.ui

import android.view.Surface
import ch.srf.cloudrecognizer.CloudPrediction
import ch.srf.cloudrecognizer.CloudType
import ch.srf.cloudrecognizer.RecognitionResult
import ch.srf.cloudrecognizer.RecognitionResult.State
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OverlayTest {
    @Test
    fun presenterCloud() {
        val result = RecognitionResult(
            State.CLOUD,
            listOf(
                CloudPrediction(CloudType.CUMULUS, 0.874f),
                CloudPrediction(CloudType.STRATOCUMULUS, 0.061f),
                CloudPrediction(CloudType.ALTOCUMULUS, 0.03f),
            ),
        )
        assertEquals(
            CloudCameraOverlay.Cloud(
                CloudCameraLine(CloudType.CUMULUS, 87),
                listOf(CloudCameraLine(CloudType.STRATOCUMULUS, 6), CloudCameraLine(CloudType.ALTOCUMULUS, 3)),
            ),
            ResultPresenter.overlay(result, CameraPermission.GRANTED),
        )
    }

    @Test
    fun presenterUncertainShowsHedgedGuess() {
        val result = RecognitionResult(
            State.UNCERTAIN,
            listOf(
                CloudPrediction(CloudType.STRATUS, 0.28f),
                CloudPrediction(CloudType.ALTOSTRATUS, 0.21f),
                CloudPrediction(CloudType.NIMBOSTRATUS, 0.14f),
            ),
        )
        assertEquals(
            CloudCameraOverlay.Maybe(
                CloudCameraLine(CloudType.STRATUS, 28),
                listOf(CloudCameraLine(CloudType.ALTOSTRATUS, 21), CloudCameraLine(CloudType.NIMBOSTRATUS, 14)),
            ),
            ResultPresenter.overlay(result, CameraPermission.GRANTED),
        )
    }

    @Test
    fun presenterClearSkyNotSkyAndNoResult() {
        assertEquals(
            CloudCameraOverlay.ClearSky,
            ResultPresenter.overlay(RecognitionResult(State.CLEAR_SKY, emptyList()), CameraPermission.GRANTED),
        )
        assertEquals(
            CloudCameraOverlay.PointAtSky,
            ResultPresenter.overlay(RecognitionResult(State.NOT_SKY, emptyList()), CameraPermission.GRANTED),
        )
        assertEquals(CloudCameraOverlay.PointAtSky, ResultPresenter.overlay(null, CameraPermission.NOT_DETERMINED))
    }

    @Test
    fun presenterPermissionDenied() {
        assertEquals(
            CloudCameraOverlay.PermissionNeeded,
            ResultPresenter.overlay(RecognitionResult(State.CLEAR_SKY, emptyList()), CameraPermission.DENIED),
        )
    }

    @Test
    fun secondaryLinesForCustomCards() {
        val runnerUp = CloudCameraLine(CloudType.ALTOSTRATUS, 21)
        val maybe = CloudCameraOverlay.Maybe(CloudCameraLine(CloudType.STRATUS, 28), listOf(runnerUp))
        assertEquals(listOf(runnerUp), maybe.secondary)
        assertTrue(CloudCameraOverlay.ClearSky.secondary.isEmpty())
    }

    @Test
    fun rotationFollowsHowThePhoneIsHeld() {
        assertEquals(Surface.ROTATION_0, CameraSession.surfaceRotation(10))
        assertEquals(Surface.ROTATION_270, CameraSession.surfaceRotation(90))
        assertEquals(Surface.ROTATION_180, CameraSession.surfaceRotation(180))
        assertEquals(Surface.ROTATION_90, CameraSession.surfaceRotation(270))
        assertEquals(Surface.ROTATION_0, CameraSession.surfaceRotation(350))
        assertNull(CameraSession.surfaceRotation(-1))  // flat, e.g. pointed straight up: keep the last rotation
    }
}
