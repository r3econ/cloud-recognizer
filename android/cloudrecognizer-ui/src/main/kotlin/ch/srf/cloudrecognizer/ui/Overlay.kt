package ch.srf.cloudrecognizer.ui

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.Settings
import ch.srf.cloudrecognizer.CloudPrediction
import ch.srf.cloudrecognizer.CloudType
import ch.srf.cloudrecognizer.RecognitionResult
import kotlin.math.roundToInt

internal enum class CameraPermission { NOT_DETERMINED, GRANTED, DENIED }

/** One line of the overlay: a cloud type and its confidence as a whole percentage. */
data class CloudCameraLine(
    val type: CloudType,
    /** The model's confidence, 0–100. Not accuracy: label it as confidence if you show it. */
    val percent: Int,
) {
    internal constructor(prediction: CloudPrediction) : this(prediction.type, (prediction.confidence * 100).roundToInt())

    /** "Cumulus · 87%", localized. */
    fun text(context: Context): String = OverlayText.line(context, this)
}

/** What the camera screen currently has to say, for the card at the bottom of [CloudCameraScreen]. */
sealed interface CloudCameraOverlay {
    /** A confident answer, with up to two runner-ups. */
    data class Cloud(val primary: CloudCameraLine, override val secondary: List<CloudCameraLine>) : CloudCameraOverlay

    /** Sky, but the model isn't sure: best guesses, shown as "Maybe …". */
    data class Maybe(val primary: CloudCameraLine, override val secondary: List<CloudCameraLine>) : CloudCameraOverlay

    data object ClearSky : CloudCameraOverlay

    /** Not sky, too dark, or no answer yet. */
    data object PointAtSky : CloudCameraOverlay

    /** Camera access was denied. Offer a way to [openAppSettings], or the user has no way to allow the camera. */
    data object PermissionNeeded : CloudCameraOverlay

    /** The runner-ups under the main line; empty unless [Cloud] or [Maybe]. */
    val secondary: List<CloudCameraLine>
        get() = emptyList()

    /**
     * The main line the default card shows, localized: "Cumulus · 87%", "Maybe Stratus · 28%", "Clear sky",
     * "Point at the sky" or "Camera access is needed to recognize clouds."
     */
    fun title(context: Context): String = when (this) {
        is Cloud -> OverlayText.line(context, primary)
        is Maybe -> OverlayText.maybeLine(context, primary)
        ClearSky -> context.getString(R.string.cloudrecognizer_clear_sky)
        PointAtSky -> context.getString(R.string.cloudrecognizer_point_at_sky)
        PermissionNeeded -> context.getString(R.string.cloudrecognizer_permission_needed)
    }
}

/** Opens this app's page in the system settings, where the user can allow the camera. */
fun openAppSettings(context: Context) {
    val intent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", context.packageName, null))
    context.startActivity(intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
}

internal object ResultPresenter {
    fun overlay(result: RecognitionResult?, permission: CameraPermission): CloudCameraOverlay {
        if (permission == CameraPermission.DENIED) return CloudCameraOverlay.PermissionNeeded
        if (result == null) return CloudCameraOverlay.PointAtSky
        return when (result.state) {
            RecognitionResult.State.CLEAR_SKY -> CloudCameraOverlay.ClearSky
            RecognitionResult.State.NOT_SKY -> CloudCameraOverlay.PointAtSky
            RecognitionResult.State.CLOUD, RecognitionResult.State.UNCERTAIN -> {
                val first = result.predictions.firstOrNull() ?: return CloudCameraOverlay.PointAtSky
                val primary = CloudCameraLine(first)
                val secondary = result.predictions.drop(1).map { CloudCameraLine(it) }
                if (result.state == RecognitionResult.State.CLOUD) {
                    CloudCameraOverlay.Cloud(primary, secondary)
                } else {
                    CloudCameraOverlay.Maybe(primary, secondary)
                }
            }
        }
    }
}

internal object OverlayText {
    /** "Cumulus · 87%": the percentage is the model's confidence, never labelled as accuracy. */
    fun line(context: Context, line: CloudCameraLine) = "${line.type.displayName(context)} · ${line.percent}%"

    /** "Maybe Stratus · 28%": a sky the model isn't sure about. */
    fun maybeLine(context: Context, line: CloudCameraLine): String =
        context.getString(R.string.cloudrecognizer_maybe_line, line.type.displayName(context), line.percent)
}
