package ch.srf.cloudrecognizer

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONException
import java.io.Closeable
import java.io.IOException
import java.nio.ByteBuffer

/**
 * One RGBA_8888 camera frame and how far it must be turned clockwise to be upright. With CameraX
 * (`ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888`) that is `planes[0].buffer`, `planes[0].rowStride` and
 * `imageInfo.rotationDegrees`. The buffer is read in place: analyze the frame before closing the image.
 */
class CameraFrame(
    val rgba: ByteBuffer,
    val width: Int,
    val height: Int,
    val rowStride: Int,
    val rotationDegreesClockwise: Int,
)

/**
 * Recognizes the cloud type in a photo or camera frame, entirely on the device. Thread-safe: load it once and share
 * it, and [close] it when you're done to free the model.
 */
class CloudRecognizer internal constructor(
    private val runner: ModelRunner,
    internal val labels: List<String>,
    val modelVersion: String,
    internal val config: RecognizerConfig,
) : Closeable {
    init {
        if (runner.outputCount != labels.size) {
            runner.close()
            throw CloudRecognizerException("the model has ${runner.outputCount} outputs but there are ${labels.size} labels")
        }
    }

    /**
     * [rotationDegreesClockwise]: how far the stored pixels must be turned clockwise to be upright (0, 90, 180, 270).
     * `ImageDecoder` applies a photo's EXIF orientation itself; `BitmapFactory` doesn't.
     */
    fun classify(bitmap: Bitmap, rotationDegreesClockwise: Int = 0): RecognitionResult =
        decide(analyze(bitmap, rotationDegreesClockwise))

    fun analyze(bitmap: Bitmap, rotationDegreesClockwise: Int = 0): FrameAnalysis =
        analyzeTensor(ImagePreprocessor.inputTensor(bitmap, rotationDegreesClockwise, config.inputSize))

    fun analyze(frame: CameraFrame): FrameAnalysis = analyzeTensor(ImagePreprocessor.inputTensor(frame, config.inputSize))

    override fun close() {
        runner.close()
    }

    internal fun decide(analysis: FrameAnalysis): RecognitionResult =
        RecognitionDecider.decide(analysis.probabilities, labels, analysis.meanBrightness, config)

    private fun analyzeTensor(tensor: FloatArray) =
        FrameAnalysis(runner.run(tensor), ImagePreprocessor.meanBrightness(tensor))

    companion object {
        /** Loads the bundled model, labels and settings. Reads about 6 MB: call it off the main thread. */
        @JvmStatic
        fun create(context: Context): CloudRecognizer {
            val assets = context.assets
            val (labels, config) = try {
                BundledResources.labels(assets) to BundledResources.config(assets)
            } catch (e: IOException) {
                throw CloudRecognizerException("the bundled model files are missing", e)
            } catch (e: JSONException) {
                throw CloudRecognizerException("the bundled model files are unreadable", e)
            }
            val model = try {
                BundledResources.model(assets)
            } catch (e: IOException) {
                throw CloudRecognizerException("the bundled model is missing", e)
            }
            return CloudRecognizer(LiteRtModelRunner(model), labels.labels, labels.modelVersion, config)
        }
    }
}
