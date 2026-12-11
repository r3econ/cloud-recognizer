package ch.srf.cloudrecognizer

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.junit.AfterClass
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.Test
import org.junit.runner.RunWith
import java.nio.ByteBuffer
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs

@RunWith(AndroidJUnit4::class)
class CloudRecognizerTest {
    companion object {
        private val context get() = InstrumentationRegistry.getInstrumentation().context
        private lateinit var recognizer: CloudRecognizer

        @BeforeClass
        @JvmStatic
        fun load() {
            recognizer = CloudRecognizer.create(context)
        }

        @AfterClass
        @JvmStatic
        fun close() {
            recognizer.close()
        }

        fun fixture(name: String) = context.assets.open("fixtures/$name").use { it.readBytes() }

        fun bitmap(name: String): Bitmap {
            val bytes = fixture(name)
            return BitmapFactory.decodeByteArray(bytes, 0, bytes.size, BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inScaled = false
            })
        }

        /** RGB values 0–255 in row-major HWC order, as stored. */
        fun rgbFloats(bitmap: Bitmap): FloatArray {
            val argb = IntArray(bitmap.width * bitmap.height)
            bitmap.getPixels(argb, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
            return FloatArray(argb.size * 3) { i ->
                val c = argb[i / 3]
                when (i % 3) {
                    0 -> Color.red(c)
                    1 -> Color.green(c)
                    else -> Color.blue(c)
                }.toFloat()
            }
        }

        fun rgbaFrame(bitmap: Bitmap, rotation: Int): CameraFrame {
            val buffer = ByteBuffer.allocateDirect(bitmap.byteCount)
            bitmap.copyPixelsToBuffer(buffer)  // ARGB_8888 bitmaps store R, G, B, A bytes
            return CameraFrame(buffer, bitmap.width, bitmap.height, bitmap.rowBytes, rotation)
        }

        fun FloatArray.argmax() = indices.maxWith(compareBy<Int> { this[it] }.thenByDescending { it })
    }

    @Test
    fun tensorFixturesMatchReference() {
        val runner = LiteRtModelRunner(BundledResources.model(context.assets))
        val expected = JSONArray(fixture("expected_tensor.json").decodeToString())
        assertTrue(expected.length() > 0)
        for (i in 0 until expected.length()) {
            val e = expected.getJSONObject(i)
            val out = runner.run(rgbFloats(bitmap("tensors/${e.getString("file")}")))
            val reference = e.getJSONArray("probabilities")
            assertEquals(reference.length(), out.size)
            val maxDiff = out.indices.maxOf { abs(out[it] - reference.getDouble(it).toFloat()) }
            assertTrue("${e.getString("file")}: max diff $maxDiff", maxDiff < 1e-3f)
        }
        runner.close()
    }

    @Test
    fun runnerReportsShapesAndRejectsWrongInput() {
        val runner = LiteRtModelRunner(BundledResources.model(context.assets))
        assertEquals(224 * 224 * 3, runner.inputCount)
        assertEquals(BundledResources.labels(context.assets).labels.size, runner.outputCount)
        assertThrows(CloudRecognizerException::class.java) { runner.run(floatArrayOf(0f, 1f, 2f)) }
        runner.close()
    }

    @Test
    fun pipelineFixturesMatchReference() {
        val fixtures = JSONArray(fixture("expected_pipeline.json").decodeToString())
        for (i in 0 until fixtures.length()) {
            val e = fixtures.getJSONObject(i)
            val file = e.getString("file")
            val rotation = e.getInt("rotationDegreesClockwise")
            val image = bitmap("images/$file")
            val analysis = recognizer.analyze(image, rotation)
            val reference = e.getJSONArray("probabilities")
            val maxDiff = analysis.probabilities.indices.maxOf {
                abs(analysis.probabilities[it] - reference.getDouble(it).toFloat())
            }
            assertTrue("$file: max diff $maxDiff", maxDiff < 0.05f)
            if (!e.getBoolean("robust")) continue  // exact label/state only where resize differences can't flip them
            assertEquals(file, e.getString("topLabel"), recognizer.labels[analysis.probabilities.argmax()])
            val state = recognizer.classify(image, rotation).state
            assertEquals(file, e.getString("state"), state.name.lowercase())
        }
    }

    @Test
    fun cameraFramesMatchBitmaps() {
        val image = bitmap("images/camera.png")
        val a = recognizer.analyze(image, 90)
        val b = recognizer.analyze(rgbaFrame(image, 90))
        assertTrue(a.probabilities.indices.all { abs(a.probabilities[it] - b.probabilities[it]) < 0.02f })
    }

    @Test
    fun concurrentClassify() {
        val image = bitmap("images/cumulus.png")
        val expected = recognizer.classify(image)
        val pool = Executors.newFixedThreadPool(8)
        val results = pool.invokeAll(List(8) { Callable { recognizer.classify(image) } }).map { it.get() }
        pool.shutdown()
        assertTrue(results.all { it == expected })
    }

    @Test
    fun largeImageClassifies() {
        val photo = Bitmap.createBitmap(4032, 3024, Bitmap.Config.ARGB_8888).apply { eraseColor(Color.rgb(180, 180, 180)) }
        recognizer.classify(photo)  // a 12 MP photo
        val hardware = photo.copy(Bitmap.Config.HARDWARE, false)
        recognizer.classify(hardware)  // ImageDecoder's default
    }

    @Test
    fun invalidRotationThrows() {
        val image = Bitmap.createBitmap(10, 10, Bitmap.Config.ARGB_8888)
        assertThrows(CloudRecognizerException::class.java) { recognizer.classify(image, 45) }
    }

    @Test
    fun cloudNamesAreLatin() {
        assertEquals("Cumulus", CloudType.CUMULUS.displayName(context))
        assertEquals("Cirrocumulus", CloudType.CIRROCUMULUS.displayName(context))
        assertEquals("Contrail", CloudType.CONTRAIL.displayName(context))
    }
}
