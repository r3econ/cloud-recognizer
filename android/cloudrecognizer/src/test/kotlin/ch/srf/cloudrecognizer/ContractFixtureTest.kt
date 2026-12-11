package ch.srf.cloudrecognizer

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ContractFixtureTest {
    @Test
    fun decisionCasesMatchReference() {
        val fixture = JSONObject(Fixtures.json("decision_cases.json"))
        val labels = fixture.getJSONArray("labels").strings()
        val config = fixture.config()
        val cases = fixture.getJSONArray("cases").objects()
        assertTrue(cases.size >= 8)
        for (c in cases) {
            val name = c.getString("name")
            val expected = c.getJSONObject("expected")
            val expectedPredictions = expected.getJSONArray("predictions").objects()
            val result = RecognitionDecider.decide(
                c.getJSONArray("probabilities").floats(),
                labels,
                c.getDouble("meanBrightness").toFloat(),
                config,
            )
            assertEquals(name, stateNamed(expected.getString("state")), result.state)
            assertEquals(name, expectedPredictions.map { it.getString("label") }, result.predictions.map { it.type.id })
            for ((p, e) in result.predictions.zip(expectedPredictions)) {
                assertEquals(name, e.getDouble("confidence").toFloat(), p.confidence, 1e-6f)
            }
        }
    }

    @Test
    fun smoothingCasesMatchReference() {
        val fixture = JSONObject(Fixtures.json("smoothing_cases.json"))
        val cases = fixture.getJSONArray("cases").objects()
        assertTrue(cases.size >= 3)
        for (c in cases) {
            val smoother = ProbabilitySmoother(fixture.getDouble("windowSeconds"))
            var out = FloatArray(0)
            for (frame in c.getJSONArray("frames").objects()) {
                out = smoother.add(frame.getJSONArray("probabilities").floats(), frame.getDouble("t"))
            }
            assertArrayEquals(c.getString("name"), c.getJSONArray("expectedSmoothed").floats(), out, 1e-6f)
        }
    }

    @Test
    fun smootherResetClearsHistory() {
        val smoother = ProbabilitySmoother(1.0)
        smoother.add(floatArrayOf(1f, 0f), 0.0)
        smoother.reset()
        assertArrayEquals(floatArrayOf(0f, 1f), smoother.add(floatArrayOf(0f, 1f), 0.5), 0f)
    }
}
