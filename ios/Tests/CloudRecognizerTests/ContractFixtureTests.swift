@testable import CloudRecognizer
import Testing

struct DecisionFixture: Decodable {
    struct Prediction: Decodable { let label: String; let confidence: Float }
    struct Expected: Decodable {
        let state: String
        let predictions: [Prediction]
        var recognitionState: RecognitionResult.State { .init(fixtureName: state) }
    }
    struct Case: Decodable {
        let name: String
        let probabilities: [Float]
        let meanBrightness: Float
        let expected: Expected
    }
    let labels: [String]
    let config: RecognizerConfig
    let cases: [Case]
}

struct SmoothingFixture: Decodable {
    struct Frame: Decodable { let t: Double; let probabilities: [Float] }
    struct Case: Decodable { let name: String; let frames: [Frame]; let expectedSmoothed: [Float] }
    let labels: [String]
    let windowSeconds: Double
    let cases: [Case]
}

extension RecognitionResult.State {
    init(fixtureName: String) {
        switch fixtureName {
        case "cloud": self = .cloud
        case "uncertain": self = .uncertain
        case "clear_sky": self = .clearSky
        default: self = .notSky
        }
    }
}

@Test func decisionCasesMatchReference() throws {
    let fixture = try Fixtures.json("decision_cases.json", as: DecisionFixture.self)
    #expect(fixture.cases.count >= 8)
    for c in fixture.cases {
        let result = RecognitionDecider.decide(probabilities: c.probabilities, labels: fixture.labels,
                                               meanBrightness: c.meanBrightness, config: fixture.config)
        #expect(result.state == c.expected.recognitionState, "\(c.name)")
        #expect(result.predictions.map(\.type.rawValue) == c.expected.predictions.map(\.label), "\(c.name)")
        for (p, e) in zip(result.predictions, c.expected.predictions) {
            #expect(abs(p.confidence - e.confidence) < 1e-6, "\(c.name)")
        }
    }
}

@Test func smoothingCasesMatchReference() throws {
    let fixture = try Fixtures.json("smoothing_cases.json", as: SmoothingFixture.self)
    #expect(fixture.cases.count >= 3)
    for c in fixture.cases {
        var smoother = ProbabilitySmoother(windowSeconds: fixture.windowSeconds)
        var out: [Float] = []
        for frame in c.frames { out = smoother.add(frame.probabilities, at: frame.t) }
        #expect(out.count == c.expectedSmoothed.count, "\(c.name)")
        #expect(zip(out, c.expectedSmoothed).allSatisfy { abs($0 - $1) < 1e-6 }, "\(c.name)")
    }
}

@Test func smootherResetClearsHistory() {
    var smoother = ProbabilitySmoother(windowSeconds: 1)
    _ = smoother.add([1, 0], at: 0)
    smoother.reset()
    #expect(smoother.add([0, 1], at: 0.5) == [0, 1])
}
