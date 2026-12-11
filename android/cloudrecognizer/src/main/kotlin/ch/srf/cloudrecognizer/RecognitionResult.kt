package ch.srf.cloudrecognizer

/** One candidate cloud type and how confident the model is (0…1). Not an accuracy. */
data class CloudPrediction(val type: CloudType, val confidence: Float)

/** What the recognizer concluded about one photo or camera frame. */
data class RecognitionResult(
    val state: State,
    /** Ranked, highest confidence first. Empty unless [state] is [State.CLOUD] or [State.UNCERTAIN]. */
    val predictions: List<CloudPrediction>,
) {
    enum class State {
        /** A cloud type was recognized; see [predictions]. */
        CLOUD,

        /** Sky, but no cloud type is confident enough; [predictions] holds the best guesses. */
        UNCERTAIN,

        /** Sky without clouds. */
        CLEAR_SKY,

        /** Not sky, or too dark. */
        NOT_SKY,
    }
}

/** The model's view of one image: probabilities in label order, and how bright the preprocessed input was. */
class FrameAnalysis(val probabilities: FloatArray, val meanBrightness: Float)

class CloudRecognizerException(message: String, cause: Throwable? = null) : Exception(message, cause)
