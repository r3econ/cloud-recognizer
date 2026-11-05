/// One candidate cloud type and how confident the model is (0…1). Not an accuracy.
public struct CloudPrediction: Equatable, Sendable {
    public let type: CloudType
    public let confidence: Float

    public init(type: CloudType, confidence: Float) {
        self.type = type
        self.confidence = confidence
    }
}

/// What the recognizer concluded about one photo or camera frame.
public struct RecognitionResult: Equatable, Sendable {
    public enum State: Equatable, Sendable {
        /// A cloud type was recognized; see `predictions`.
        case cloud
        /// Sky without clouds.
        case clearSky
        /// Not sky, too dark, or no answer confident enough.
        case notSky
    }

    public let state: State
    /// Ranked, highest confidence first. Empty unless `state` is `.cloud`.
    public let predictions: [CloudPrediction]

    public init(state: State, predictions: [CloudPrediction]) {
        self.state = state
        self.predictions = predictions
    }
}

public enum CloudRecognizerError: Error, Equatable {
    case resourceMissing(String)
    case invalidModelOutput(expected: Int, actual: Int)
    case preprocessingFailed
    case runtime(String)
}
