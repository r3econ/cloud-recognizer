package ch.srf.cloudrecognizer

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelFilesTest {
    @Test
    fun bundledLabelsAreKnown() {
        val ids = Fixtures.labels()
        assertTrue("clear_sky" in ids && "not_sky" in ids)
        for (id in ids - setOf("clear_sky", "not_sky")) assertNotNull(id, CloudType.fromId(id))
        assertEquals(11, CloudType.entries.size)
    }

    @Test
    fun bundledConfigParses() {
        val config = Fixtures.config()
        assertEquals(224, config.inputSize)
        assertEquals(3, config.topK)
        assertEquals(1.0, config.smoothingWindowSeconds, 0.0)
    }

    @Test
    fun modelCardAndNoticeAreBundled() {
        for (name in listOf("cloud_classifier.tflite", "MODEL_CARD.md", "NOTICE")) {
            assertTrue(name, Fixtures.asset(name).isFile)
        }
    }

    @Test
    fun mismatchedLabelsThrowAndCloseTheRunner() {
        val runner = FakeRunner(outputCount = 13)
        assertThrows(CloudRecognizerException::class.java) {
            CloudRecognizer(runner, listOf("a"), "x", Fixtures.config())
        }
        assertTrue(runner.closed)
    }
}
