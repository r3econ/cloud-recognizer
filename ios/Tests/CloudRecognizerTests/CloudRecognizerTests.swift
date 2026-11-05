@testable import CloudRecognizer
import CoreVideo
import Foundation
import ImageIO
import Testing
import UIKit

struct PipelineFixture: Decodable {
    let file: String
    let rotationDegreesClockwise: Int
    let probabilities: [Float]
    let topLabel: String
    let state: String
    let robust: Bool
    let preprocessed: String
    var recognitionState: RecognitionResult.State { .init(fixtureName: state) }
}

func cgImage(_ url: URL) throws -> CGImage {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw Fixtures.Missing(name: url.path) }
    return image
}

func solidImage(width: Int, height: Int, gray: UInt8) -> CGImage {
    let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    let level = CGFloat(gray) / 255
    context.setFillColor(red: level, green: level, blue: level, alpha: 1)
    context.fill(CGRect(x: 0, y: 0, width: width, height: height))
    return context.makeImage()!
}

func bgraPixelBuffer(from image: CGImage) throws -> CVPixelBuffer {
    var buffer: CVPixelBuffer?
    CVPixelBufferCreate(nil, image.width, image.height, kCVPixelFormatType_32BGRA, nil, &buffer)
    guard let buffer else { throw CloudRecognizerError.preprocessingFailed }
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: image.width, height: image.height,
                            bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                            space: image.colorSpace ?? CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
    context?.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
    return buffer
}

struct FakeRunner: ModelRunner {
    let outputCount: Int
    var inputCount: Int { 224 * 224 * 3 }
    func run(_ input: [Float]) throws -> [Float] { [Float](repeating: 0, count: outputCount) }
}

extension Array where Element == Float {
    var argmax: Int { indices.max { self[$0] < self[$1] || (self[$0] == self[$1] && $0 > $1) } ?? 0 }
}

@Test func preprocessedTensorsMatchReference() throws {
    for e in try Fixtures.json("expected_pipeline.json", as: [PipelineFixture].self) {
        let tensor = try ImagePreprocessor.inputTensor(from: try cgImage(Fixtures.url("images/\(e.file)")),
                                                      rotationDegreesClockwise: e.rotationDegreesClockwise, size: 224)
        let reference = PNGPixels.rgbFloats(try Fixtures.url("preprocessed/\(e.preprocessed)"))
        #expect(tensor.count == reference.count, "\(e.file)")
        let maxDiff = zip(tensor, reference).map { abs($0 - $1) }.max() ?? .infinity
        #expect(maxDiff <= 1.0, "\(e.file): max diff \(maxDiff)")
    }
}

@Test func pipelineFixturesMatchReference() throws {
    let recognizer = try CloudRecognizer()
    let labels = try ModelLabels.bundled().labels
    for e in try Fixtures.json("expected_pipeline.json", as: [PipelineFixture].self) {
        let image = try cgImage(Fixtures.url("images/\(e.file)"))
        let analysis = try recognizer.analyze(image, rotationDegreesClockwise: e.rotationDegreesClockwise)
        let maxDiff = zip(analysis.probabilities, e.probabilities).map { abs($0 - $1) }.max() ?? .infinity
        #expect(maxDiff < 0.05, "\(e.file): max diff \(maxDiff)")
        guard e.robust else { continue }  // exact label/state only where resize differences can't flip them
        #expect(labels[analysis.probabilities.argmax] == e.topLabel, "\(e.file)")
        #expect(try recognizer.classify(image, rotationDegreesClockwise: e.rotationDegreesClockwise).state == e.recognitionState,
                "\(e.file)")
    }
}

@Test func pixelBufferMatchesCGImage() throws {
    let recognizer = try CloudRecognizer()
    let image = try cgImage(Fixtures.url("images/camera.png"))
    let a = try recognizer.analyze(image, rotationDegreesClockwise: 90)
    let b = try recognizer.analyze(try bgraPixelBuffer(from: image), rotationDegreesClockwise: 90)
    #expect(zip(a.probabilities, b.probabilities).allSatisfy { abs($0 - $1) < 0.02 })
}

@Test func concurrentClassify() async throws {
    let recognizer = try CloudRecognizer()
    let image = try cgImage(Fixtures.url("images/cumulus.png"))
    let expected = try recognizer.classify(image)
    let results = try await withThrowingTaskGroup(of: RecognitionResult.self) { group in
        for _ in 0..<8 { group.addTask { try recognizer.classify(image) } }
        return try await group.reduce(into: []) { $0.append($1) }
    }
    #expect(results.count == 8 && results.allSatisfy { $0 == expected })
}

@Test func largeImageClassifies() throws {
    let result = try CloudRecognizer().classify(solidImage(width: 4032, height: 3024, gray: 180))  // a 12 MP photo
    #expect([.cloud, .uncertain, .clearSky, .notSky].contains(result.state))
}

@Test func invalidRotationThrows() throws {
    #expect(throws: CloudRecognizerError.self) {
        try CloudRecognizer().classify(solidImage(width: 10, height: 10, gray: 100), rotationDegreesClockwise: 45)
    }
}

@Test func uiImageOrientationMapping() {
    #expect(CloudRecognizer.rotationDegrees(for: .up) == 0 && CloudRecognizer.rotationDegrees(for: .right) == 90)
    #expect(CloudRecognizer.rotationDegrees(for: .down) == 180 && CloudRecognizer.rotationDegrees(for: .left) == 270)
    #expect(CloudRecognizer.rotationDegrees(for: .rightMirrored) == 90)
}

@Test func mismatchedLabelsThrow() {
    #expect(throws: CloudRecognizerError.self) {
        try CloudRecognizer(runner: FakeRunner(outputCount: 13), labels: ["a"], modelVersion: "x", config: try .bundled())
    }
}
