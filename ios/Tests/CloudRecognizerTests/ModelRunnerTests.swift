@testable import CloudRecognizer
import Foundation
import Testing

struct TensorFixture: Decodable {
    let file: String
    let probabilities: [Float]
}

func bundledModelURL() throws -> URL {
    try BundledResources.url("cloud_classifier", "tflite")
}

@Test func tensorFixturesMatchReference() throws {
    let runner = try LiteRTModelRunner(modelURL: try bundledModelURL())
    let expected = try Fixtures.json("expected_tensor.json", as: [TensorFixture].self)
    #expect(!expected.isEmpty)
    for e in expected {
        let out = try runner.run(PNGPixels.rgbFloats(try Fixtures.url("tensors/\(e.file)")))
        #expect(out.count == e.probabilities.count)
        let maxDiff = zip(out, e.probabilities).map { abs($0 - $1) }.max() ?? .infinity
        #expect(maxDiff < 1e-3, "\(e.file): max diff \(maxDiff)")
    }
}

@Test func wrongInputSizeThrows() throws {
    let runner = try LiteRTModelRunner(modelURL: try bundledModelURL())
    #expect(throws: CloudRecognizerError.self) { try runner.run([0, 1, 2]) }
}

@Test func reportsShapes() throws {
    let runner = try LiteRTModelRunner(modelURL: try bundledModelURL())
    #expect(runner.inputCount == 224 * 224 * 3)
    #expect(runner.outputCount == (try ModelLabels.bundled().labels.count))
}
