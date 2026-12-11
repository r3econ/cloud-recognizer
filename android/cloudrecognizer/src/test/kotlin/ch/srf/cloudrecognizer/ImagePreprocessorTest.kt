package ch.srf.cloudrecognizer

import org.json.JSONArray
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.awt.image.BufferedImage
import java.nio.ByteBuffer
import kotlin.math.abs

class ImagePreprocessorTest {
    private fun tensor(image: BufferedImage, rotation: Int) =
        ImagePreprocessor.inputTensor(image.width, image.height, rotation, 224) { x, y, count, argb ->
            image.getRGB(x, y, count, 1, argb, 0, count)
        }

    /** The image as an RGBA_8888 buffer with padded rows, as CameraX delivers it. */
    private fun cameraFrame(image: BufferedImage, rotation: Int, padding: Int = 64): CameraFrame {
        val rowStride = image.width * 4 + padding
        val buffer = ByteBuffer.allocateDirect(rowStride * image.height)
        for (y in 0 until image.height) {
            for (x in 0 until image.width) {
                val c = image.getRGB(x, y)
                buffer.position(y * rowStride + x * 4)
                buffer.put((c shr 16).toByte()).put((c shr 8).toByte()).put(c.toByte()).put(0xFF.toByte())
            }
        }
        buffer.position(0)
        return CameraFrame(buffer, image.width, image.height, rowStride, rotation)
    }

    @Test
    fun preprocessedTensorsMatchReference() {
        val fixtures = JSONArray(Fixtures.json("expected_pipeline.json")).objects()
        assertTrue(fixtures.isNotEmpty())
        for (e in fixtures) {
            val file = e.getString("file")
            val tensor = tensor(Fixtures.image("images/$file"), e.getInt("rotationDegreesClockwise"))
            val reference = Fixtures.rgbFloats(Fixtures.image("preprocessed/${e.getString("preprocessed")}"))
            assertEquals(file, reference.size, tensor.size)
            val maxDiff = tensor.indices.maxOf { abs(tensor[it] - reference[it]) }
            assertTrue("$file: max diff $maxDiff", maxDiff <= 1f)
        }
    }

    @Test
    fun cameraFramesMatchImages() {
        val image = Fixtures.image("images/camera.png")
        for (rotation in listOf(0, 90, 180, 270)) {
            val frame = cameraFrame(image, rotation)
            assertArrayEquals(tensor(image, rotation), ImagePreprocessor.inputTensor(frame, 224), 0f)
            assertEquals("leaves the caller's buffer as it was", 0, frame.rgba.position())
        }
    }

    @Test
    fun invalidRotationThrows() {
        val image = Fixtures.image("images/cumulus.png")
        assertThrows(CloudRecognizerException::class.java) { tensor(image, 45) }
        assertThrows(CloudRecognizerException::class.java) { ImagePreprocessor.inputTensor(cameraFrame(image, 45), 224) }
    }

    @Test
    fun shortFrameBufferThrows() {
        val frame = CameraFrame(ByteBuffer.allocateDirect(100), 640, 480, 640 * 4, 90)
        assertThrows(CloudRecognizerException::class.java) { ImagePreprocessor.inputTensor(frame, 224) }
    }
}
