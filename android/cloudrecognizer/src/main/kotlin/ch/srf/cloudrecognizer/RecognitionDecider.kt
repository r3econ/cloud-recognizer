package ch.srf.cloudrecognizer

import ch.srf.cloudrecognizer.RecognitionResult.State

/**
 * Turns model probabilities into a result. A port of the reference `decide()` in training/cloudrec/decision.py;
 * `decision_cases.json` keeps the two in step.
 */
internal object RecognitionDecider {
    const val CLEAR_SKY_LABEL = "clear_sky"
    const val NOT_SKY_LABEL = "not_sky"

    private val notSky = RecognitionResult(State.NOT_SKY, emptyList())

    fun decide(
        probabilities: FloatArray,
        labels: List<String>,
        meanBrightness: Float,
        config: RecognizerConfig,
    ): RecognitionResult {
        val p = probabilities
        if (!(meanBrightness >= config.minMeanBrightness) || p.isEmpty() || p.size != labels.size) return notSky
        var top = 0
        for (i in 1 until p.size) if (p[i] > p[top]) top = i  // first maximum: lower index wins ties
        if (labels[top] == NOT_SKY_LABEL) return notSky
        if (labels[top] == CLEAR_SKY_LABEL) return RecognitionResult(State.CLEAR_SKY, emptyList())
        val predictions = labels.indices
            .filter { labels[it] != CLEAR_SKY_LABEL && labels[it] != NOT_SKY_LABEL }
            .sortedWith { a, b -> if (p[a] != p[b]) p[b].compareTo(p[a]) else a.compareTo(b) }
            .take(config.topK)
            .mapNotNull { i -> CloudType.fromId(labels[i])?.let { CloudPrediction(it, p[i]) } }
        // Sky, but no cloud type is confident enough: still offer the best guesses, marked as uncertain.
        return RecognitionResult(if (p[top] < config.minConfidence) State.UNCERTAIN else State.CLOUD, predictions)
    }
}
