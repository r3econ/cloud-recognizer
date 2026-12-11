package ch.srf.cloudrecognizer

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * The pinned resampler: a port of `resize_weights` in training/cloudrec/preprocess.py (PIL BILINEAR's antialiased
 * tent filter, kept in float). Platform scalers differ enough to change answers, so none is used.
 */
internal class Resampler(val inSize: Int, val outSize: Int) {
    /** Per output pixel: the first input index it reads, and the weights from there on. */
    val first = IntArray(outSize)
    val weights: Array<FloatArray>

    init {
        val scale = inSize.toDouble() / outSize
        val filterScale = max(scale, 1.0)
        val support = filterScale
        weights = Array(outSize) { i ->
            val center = (i + 0.5) * scale
            val lo = max((center - support + 0.5).toInt(), 0)
            val hi = min((center + support + 0.5).toInt(), inSize)
            val w = DoubleArray(max(hi - lo, 0)) { k -> max(0.0, 1 - abs((lo + k - center + 0.5) / filterScale)) }
            val total = w.sum()
            first[i] = lo
            FloatArray(w.size) { k -> (if (total != 0.0) w[k] / total else w[k]).toFloat() }
        }
    }

    /** The same weights seen from the input side: for each input index, the outputs it feeds and with what weight. */
    fun contributions(): Pair<Array<IntArray>, Array<FloatArray>> {
        val counts = IntArray(inSize)
        for (i in 0 until outSize) for (k in weights[i].indices) counts[first[i] + k]++
        val outputs = Array(inSize) { IntArray(counts[it]) }
        val outputWeights = Array(inSize) { FloatArray(counts[it]) }
        val filled = IntArray(inSize)
        for (i in 0 until outSize) {
            for (k in weights[i].indices) {
                val j = first[i] + k
                outputs[j][filled[j]] = i
                outputWeights[j][filled[j]] = weights[i][k]
                filled[j]++
            }
        }
        return outputs to outputWeights
    }
}

/**
 * Center-crop square → pinned resize → rotate clockwise, producing the model's 224×224×3 float input (0–255).
 * The crop is read one row at a time, so a large photo never needs a full-size copy.
 */
internal object ImagePreprocessor {
    private val validRotations = setOf(0, 90, 180, 270)

    /** Fills crop row `y` as three planar float channels, each as long as the crop is wide. */
    private fun interface RowReader {
        fun read(y: Int, r: FloatArray, g: FloatArray, b: FloatArray)
    }

    fun inputTensor(bitmap: Bitmap, rotationDegreesClockwise: Int, size: Int): FloatArray {
        // Hardware bitmaps, ImageDecoder's default, can't be read pixel by pixel.
        val readable = if (bitmap.config == Bitmap.Config.HARDWARE) {
            bitmap.copy(Bitmap.Config.ARGB_8888, false) ?: throw CloudRecognizerException("could not read the bitmap")
        } else {
            bitmap
        }
        return inputTensor(readable.width, readable.height, rotationDegreesClockwise, size) { x, y, count, argb ->
            readable.getPixels(argb, 0, count, x, y, count, 1)
        }
    }

    /** ARGB pixels, delivered by [readRow]: `count` pixels starting at `x`, `y`. */
    fun inputTensor(
        width: Int,
        height: Int,
        rotationDegreesClockwise: Int,
        size: Int,
        readRow: (x: Int, y: Int, count: Int, argb: IntArray) -> Unit,
    ): FloatArray {
        checkRotation(rotationDegreesClockwise)
        val s = min(width, height)
        if (s <= 0) throw CloudRecognizerException("the image is empty")
        val left = (width - s) / 2
        val top = (height - s) / 2
        val row = IntArray(s)
        return resize(s, size, rotationDegreesClockwise) { y, r, g, b ->
            readRow(left, top + y, s, row)
            for (x in 0 until s) {
                val c = row[x]
                r[x] = ((c shr 16) and 0xFF).toFloat()
                g[x] = ((c shr 8) and 0xFF).toFloat()
                b[x] = (c and 0xFF).toFloat()
            }
        }
    }

    /** Camera frames: RGBA_8888, read in place. */
    fun inputTensor(frame: CameraFrame, size: Int): FloatArray {
        checkRotation(frame.rotationDegreesClockwise)
        val s = min(frame.width, frame.height)
        val left = (frame.width - s) / 2
        val top = (frame.height - s) / 2
        val buffer = frame.rgba.duplicate().apply { clear() }  // own position; the caller's buffer is left as it was
        if (s <= 0 || buffer.capacity().toLong() < (top + s - 1).toLong() * frame.rowStride + (left + s) * 4L) {
            throw CloudRecognizerException("the frame buffer doesn't match the frame size")
        }
        val row = ByteArray(s * 4)
        return resize(s, size, frame.rotationDegreesClockwise) { y, r, g, b ->
            buffer.position((top + y) * frame.rowStride + left * 4)
            buffer.get(row)
            for (x in 0 until s) {
                r[x] = (row[4 * x].toInt() and 0xFF).toFloat()
                g[x] = (row[4 * x + 1].toInt() and 0xFF).toFloat()
                b[x] = (row[4 * x + 2].toInt() and 0xFF).toFloat()
            }
        }
    }

    fun meanBrightness(tensor: FloatArray): Float {
        if (tensor.isEmpty()) return 0f
        var sum = 0.0
        for (value in tensor) sum += value
        return (sum / tensor.size).toFloat()
    }

    private fun checkRotation(degrees: Int) {
        if (degrees !in validRotations) throw CloudRecognizerException("rotation must be 0, 90, 180 or 270, not $degrees")
    }

    /**
     * Horizontal pass row by row, as each row arrives; each resized row is then added straight into the output rows
     * it feeds (the vertical pass), so only the output is kept in memory.
     */
    private fun resize(side: Int, size: Int, rotation: Int, read: RowReader): FloatArray {
        val resampler = Resampler(side, size)
        val (rowOutputs, rowWeights) = resampler.contributions()
        val rgb = Array(3) { FloatArray(side) }
        val horizontal = Array(3) { FloatArray(size) }
        val planes = Array(3) { FloatArray(size * size) }
        for (y in 0 until side) {
            val outputs = rowOutputs[y]
            if (outputs.isEmpty()) continue
            read.read(y, rgb[0], rgb[1], rgb[2])
            for (c in 0..2) resampleRow(rgb[c], resampler, horizontal[c])
            for (k in outputs.indices) {
                val w = rowWeights[y][k]
                val base = outputs[k] * size
                for (c in 0..2) {
                    val src = horizontal[c]
                    val dst = planes[c]
                    for (j in 0 until size) dst[base + j] += w * src[j]
                }
            }
        }
        return interleave(planes, size, rotation)
    }

    private fun resampleRow(src: FloatArray, resampler: Resampler, out: FloatArray) {
        for (i in out.indices) {
            val weights = resampler.weights[i]
            val first = resampler.first[i]
            var sum = 0f
            for (k in weights.indices) sum += src[first + k] * weights[k]
            out[i] = sum
        }
    }

    /** Planar channels → HWC, rotated clockwise by index remapping. */
    private fun interleave(planes: Array<FloatArray>, n: Int, degrees: Int): FloatArray {
        val out = FloatArray(n * n * 3)
        for (i in 0 until n) {
            for (j in 0 until n) {
                val source = when (degrees) {
                    90 -> (n - 1 - j) * n + i
                    180 -> (n - 1 - i) * n + (n - 1 - j)
                    270 -> j * n + (n - 1 - i)
                    else -> i * n + j
                }
                val o = (i * n + j) * 3
                out[o] = planes[0][source]
                out[o + 1] = planes[1][source]
                out[o + 2] = planes[2][source]
            }
        }
        return out
    }
}
