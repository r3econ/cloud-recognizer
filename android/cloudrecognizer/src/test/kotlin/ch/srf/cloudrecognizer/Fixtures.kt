package ch.srf.cloudrecognizer

import org.json.JSONArray
import org.json.JSONObject
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO

/** The synced contract fixtures (model/fixtures). JSON ships as test resources; images only in androidTest. */
internal object Fixtures {
    private val images = File("src/androidTest/assets/fixtures")
    private val assets = File("src/main/assets/${BundledResources.FOLDER}")

    fun json(name: String): String =
        checkNotNull(javaClass.classLoader?.getResource("fixtures/$name")) { "fixture not found: $name" }.readText()

    fun image(path: String): BufferedImage = checkNotNull(ImageIO.read(File(images, path))) { "unreadable: $path" }

    fun asset(name: String) = File(assets, name)

    fun labels() = ModelLabels.parse(asset("labels.json").readText()).labels

    fun config() = RecognizerConfig.parse(asset("recognizer_config.json").readText())

    /** RGB values 0–255 in row-major HWC order, as stored. */
    fun rgbFloats(image: BufferedImage): FloatArray {
        val out = FloatArray(image.width * image.height * 3)
        for (y in 0 until image.height) {
            for (x in 0 until image.width) {
                val c = image.getRGB(x, y)
                val o = (y * image.width + x) * 3
                out[o] = ((c shr 16) and 0xFF).toFloat()
                out[o + 1] = ((c shr 8) and 0xFF).toFloat()
                out[o + 2] = (c and 0xFF).toFloat()
            }
        }
        return out
    }
}

internal fun JSONArray.floats() = FloatArray(length()) { getDouble(it).toFloat() }

internal fun JSONArray.objects() = List(length()) { getJSONObject(it) }

internal fun JSONArray.strings() = List(length()) { getString(it) }

internal fun JSONObject.config() = RecognizerConfig.parse(getJSONObject("config").toString())

internal fun stateNamed(name: String) = when (name) {
    "cloud" -> RecognitionResult.State.CLOUD
    "uncertain" -> RecognitionResult.State.UNCERTAIN
    "clear_sky" -> RecognitionResult.State.CLEAR_SKY
    else -> RecognitionResult.State.NOT_SKY
}

internal class FakeRunner(override val outputCount: Int) : ModelRunner {
    override val inputCount = 224 * 224 * 3
    var closed = false

    override fun run(input: FloatArray) = FloatArray(outputCount)

    override fun close() {
        closed = true
    }
}
