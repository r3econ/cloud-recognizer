package ch.srf.cloudrecognizer.ui

import android.content.Context
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import ch.srf.cloudrecognizer.CameraFrame
import ch.srf.cloudrecognizer.CloudRecognizer
import ch.srf.cloudrecognizer.CloudRecognizerException
import ch.srf.cloudrecognizer.LiveRecognizer
import ch.srf.cloudrecognizer.RecognitionResult
import java.io.Closeable
import java.util.concurrent.Executors
import kotlin.math.roundToInt

/**
 * Wires CameraX to the recognizer: a preview plus RGBA frames for analysis, bound to [lifecycleOwner] so the camera
 * runs only while the screen is started. [onResult] gets the answer and a debug caption, on the main thread.
 */
internal class CameraSession(
    private val context: Context,
    lifecycleOwner: LifecycleOwner,
    previewView: PreviewView,
    private val onResult: (RecognitionResult, String?) -> Unit,
) : Closeable {
    private val mainExecutor = ContextCompat.getMainExecutor(context)
    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
    private val analysis = ImageAnalysis.Builder()
        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
        .build()

    /** Follows how the phone is held, also under the system's rotation lock, so frames arrive with the sky upright. */
    private val orientation = object : OrientationEventListener(context) {
        override fun onOrientationChanged(degrees: Int) {
            surfaceRotation(degrees)?.let { analysis.targetRotation = it }
        }
    }
    private var provider: ProcessCameraProvider? = null
    private var closed = false

    // Used on the analysis thread only.
    private var recognizer: CloudRecognizer? = null
    private var live: LiveRecognizer<CameraFrame>? = null
    private var loadFailed = false

    init {
        analysis.setAnalyzer(analysisExecutor) { image -> image.use(::analyze) }
        orientation.enable()
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (closed) return@addListener
            try {
                provider = future.get().apply {
                    bindToLifecycle(lifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                }
            } catch (e: Exception) {
                // No usable back camera: the screen keeps saying "Point at the sky".
            }
        }, mainExecutor)
    }

    private fun analyze(image: ImageProxy) {
        val live = live ?: load() ?: return
        val plane = image.planes[0]
        val frame = CameraFrame(plane.buffer, image.width, image.height, plane.rowStride, image.imageInfo.rotationDegrees)
        val result = live.process(frame) ?: return
        val caption = live.lastInferenceMillis?.let { "Model ${recognizer?.modelVersion} · ${it.roundToInt()} ms" }
        mainExecutor.execute { if (!closed) onResult(result, caption) }
    }

    private fun load(): LiveRecognizer<CameraFrame>? {
        if (loadFailed) return null
        return try {
            val recognizer = CloudRecognizer.create(context).also { recognizer = it }
            LiveRecognizer.camera(recognizer).also { live = it }
        } catch (e: CloudRecognizerException) {
            loadFailed = true
            null
        }
    }

    override fun close() {
        closed = true
        orientation.disable()
        provider?.unbind(preview, analysis)
        analysis.clearAnalyzer()
        analysisExecutor.execute { recognizer?.close() }  // after any frame still being analyzed
        analysisExecutor.shutdown()
    }

    companion object {
        /** The display rotation for how the phone is held; null when it lies flat (e.g. pointed straight up): keep the last. */
        fun surfaceRotation(degrees: Int): Int? = when (degrees) {
            OrientationEventListener.ORIENTATION_UNKNOWN -> null
            in 45 until 135 -> Surface.ROTATION_270
            in 135 until 225 -> Surface.ROTATION_180
            in 225 until 315 -> Surface.ROTATION_90
            else -> Surface.ROTATION_0
        }
    }
}
