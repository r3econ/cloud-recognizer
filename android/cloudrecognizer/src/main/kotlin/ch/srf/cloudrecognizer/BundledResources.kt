package ch.srf.cloudrecognizer

import android.content.res.AssetManager
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Runtime settings shared with iOS (`recognizer_config.json`). */
internal data class RecognizerConfig(
    val inputSize: Int,
    val minConfidence: Float,
    val minMeanBrightness: Float,
    val smoothingWindowSeconds: Double,
    val maxFramesPerSecond: Double,
    val topK: Int,
) {
    companion object {
        fun parse(json: String): RecognizerConfig = JSONObject(json).let {
            RecognizerConfig(
                inputSize = it.getInt("inputSize"),
                minConfidence = it.getDouble("minConfidence").toFloat(),
                minMeanBrightness = it.getDouble("minMeanBrightness").toFloat(),
                smoothingWindowSeconds = it.getDouble("smoothingWindowSeconds"),
                maxFramesPerSecond = it.getDouble("maxFramesPerSecond"),
                topK = it.getInt("topK"),
            )
        }
    }
}

/** The model's output order (`labels.json`). */
internal data class ModelLabels(val modelVersion: String, val labels: List<String>) {
    companion object {
        fun parse(json: String): ModelLabels = JSONObject(json).let {
            val labels = it.getJSONArray("labels")
            ModelLabels(it.getString("modelVersion"), List(labels.length()) { i -> labels.getString(i) })
        }
    }
}

/** The library's assets (model, labels, config, model card, NOTICE), kept in their own folder so host apps can't shadow them. */
internal object BundledResources {
    const val FOLDER = "cloudrecognizer"

    fun config(assets: AssetManager) = RecognizerConfig.parse(text(assets, "recognizer_config.json"))

    fun labels(assets: AssetManager) = ModelLabels.parse(text(assets, "labels.json"))

    /** A direct buffer, as LiteRT needs; read rather than memory-mapped so it works when the host app compresses assets. */
    fun model(assets: AssetManager): ByteBuffer {
        val bytes = assets.open("$FOLDER/cloud_classifier.tflite").use { it.readBytes() }
        return ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes).apply { rewind() }
    }

    private fun text(assets: AssetManager, name: String) =
        assets.open("$FOLDER/$name").use { it.readBytes().decodeToString() }
}
