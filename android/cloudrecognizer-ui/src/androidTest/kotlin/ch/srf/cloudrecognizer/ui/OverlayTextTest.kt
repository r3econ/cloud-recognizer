package ch.srf.cloudrecognizer.ui

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import ch.srf.cloudrecognizer.CloudType
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class OverlayTextTest {
    private val context = InstrumentationRegistry.getInstrumentation().context

    @Test
    fun copyIsExact() {
        val primary = CloudCameraLine(CloudType.STRATUS, 28)
        val runnerUp = CloudCameraLine(CloudType.ALTOSTRATUS, 21)
        assertEquals("Stratus · 28%", CloudCameraOverlay.Cloud(primary, listOf(runnerUp)).title(context))
        assertEquals("Maybe Stratus · 28%", CloudCameraOverlay.Maybe(primary, listOf(runnerUp)).title(context))
        assertEquals("Altostratus · 21%", runnerUp.text(context))
        assertEquals("Clear sky", CloudCameraOverlay.ClearSky.title(context))
        assertEquals("Point at the sky", CloudCameraOverlay.PointAtSky.title(context))
        assertEquals("Camera access is needed to recognize clouds.", CloudCameraOverlay.PermissionNeeded.title(context))
        assertEquals("Open Settings", context.getString(R.string.cloudrecognizer_open_settings))
    }
}
