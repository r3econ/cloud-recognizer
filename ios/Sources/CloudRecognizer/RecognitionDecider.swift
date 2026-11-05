/// Turns model probabilities into a result. A port of the reference `decide()` in training/cloudrec/decision.py;
/// `decision_cases.json` keeps the two in step.
enum RecognitionDecider {
    static let clearSkyLabel = "clear_sky"
    static let notSkyLabel = "not_sky"

    static func decide(probabilities p: [Float], labels: [String], meanBrightness: Float,
                       config: RecognizerConfig) -> RecognitionResult {
        let notSky = RecognitionResult(state: .notSky, predictions: [])
        guard meanBrightness >= config.minMeanBrightness, !p.isEmpty, p.count == labels.count else { return notSky }
        var top = 0
        for i in p.indices.dropFirst() where p[i] > p[top] { top = i }  // first maximum: lower index wins ties
        if labels[top] == notSkyLabel { return notSky }
        if labels[top] == clearSkyLabel { return RecognitionResult(state: .clearSky, predictions: []) }
        let ranked = labels.indices
            .filter { labels[$0] != clearSkyLabel && labels[$0] != notSkyLabel }
            .sorted { p[$0] != p[$1] ? p[$0] > p[$1] : $0 < $1 }
            .prefix(config.topK)
        let predictions = ranked.compactMap { i in
            CloudType(rawValue: labels[i]).map { CloudPrediction(type: $0, confidence: p[i]) }
        }
        // Sky, but no cloud type is confident enough: still offer the best guesses, marked as uncertain.
        return RecognitionResult(state: p[top] < config.minConfidence ? .uncertain : .cloud, predictions: predictions)
    }
}
