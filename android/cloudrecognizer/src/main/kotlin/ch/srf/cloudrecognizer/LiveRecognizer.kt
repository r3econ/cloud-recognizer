package ch.srf.cloudrecognizer

/**
 * Feeds a stream of frames to the recognizer: skips frames while one is being analyzed or faster than the configured
 * frame rate, and smooths results over about a second so the answer doesn't flicker. Thread-safe.
 */
class LiveRecognizer<F> internal constructor(
    private val labels: List<String>,
    private val config: RecognizerConfig,
    private val analyze: (F) -> FrameAnalysis,
    private val clock: () -> Double,
) {
    constructor(recognizer: CloudRecognizer, analyze: (F) -> FrameAnalysis) :
        this(recognizer.labels, recognizer.config, analyze, { System.nanoTime() / 1e9 })

    private val lock = Any()
    private var busy = false
    private var lastProcessedAt: Double? = null
    private val smoother = ProbabilitySmoother(config.smoothingWindowSeconds)
    private var inferenceMillis: Double? = null

    /** How long the last analyzed frame took, for diagnostics. */
    val lastInferenceMillis: Double?
        get() = synchronized(lock) { inferenceMillis }

    /** Returns null when the frame was skipped (busy, too soon, or unreadable). */
    fun process(frame: F): RecognitionResult? {
        val now = clock()
        synchronized(lock) {
            val tooSoon = lastProcessedAt?.let { now - it < 1 / config.maxFramesPerSecond } ?: false
            if (busy || tooSoon) return null
            busy = true
            lastProcessedAt = now
        }

        val started = System.nanoTime()
        val analysis = try {
            analyze(frame)
        } catch (e: Exception) {
            null
        }
        val elapsed = (System.nanoTime() - started) / 1e6

        synchronized(lock) {
            busy = false
            if (analysis == null) return null
            inferenceMillis = elapsed
            if (analysis.meanBrightness < config.minMeanBrightness) {
                smoother.reset()  // lens covered: don't let the old sky leak into the next answer
                return RecognitionResult(RecognitionResult.State.NOT_SKY, emptyList())
            }
            val smoothed = smoother.add(analysis.probabilities, now)
            return RecognitionDecider.decide(smoothed, labels, analysis.meanBrightness, config)
        }
    }

    companion object {
        /** A live recognizer for RGBA_8888 camera frames. */
        @JvmStatic
        fun camera(recognizer: CloudRecognizer): LiveRecognizer<CameraFrame> = LiveRecognizer(recognizer) { recognizer.analyze(it) }
    }
}
