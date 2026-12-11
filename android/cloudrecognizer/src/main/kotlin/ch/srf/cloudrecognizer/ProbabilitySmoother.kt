package ch.srf.cloudrecognizer

/** Mean of the probability vectors seen within the last [windowSeconds]. A port of the reference `Smoother`. */
internal class ProbabilitySmoother(private val windowSeconds: Double) {
    private class Frame(val t: Double, val probabilities: FloatArray)

    private val frames = ArrayDeque<Frame>()

    fun add(probabilities: FloatArray, t: Double): FloatArray {
        if (frames.isNotEmpty() && t < frames.last().t) reset()  // clock went backwards: start over
        frames.addLast(Frame(t, probabilities.copyOf()))
        frames.removeAll { t - it.t >= windowSeconds }
        val sum = FloatArray(probabilities.size)
        for (frame in frames) {
            for (i in sum.indices) sum[i] += frame.probabilities[i]
        }
        return FloatArray(sum.size) { sum[it] / frames.size }
    }

    fun reset() {
        frames.clear()
    }
}
