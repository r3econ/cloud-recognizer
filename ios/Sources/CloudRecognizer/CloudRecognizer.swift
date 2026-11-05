import CoreGraphics
import CoreVideo
import UIKit

/// The model's view of one image: probabilities in label order, and how bright the preprocessed input was.
public struct FrameAnalysis: Sendable {
    public let probabilities: [Float]
    public let meanBrightness: Float
}

/// Recognizes the cloud type in a photo or camera frame, entirely on the device. Safe to share across threads.
public final class CloudRecognizer: Sendable {
    public let modelVersion: String
    let labels: [String]
    let config: RecognizerConfig
    private let runner: ModelRunner

    /// Loads the bundled model, labels and settings.
    public convenience init() throws {
        let labels = try ModelLabels.bundled()
        try self.init(runner: LiteRTModelRunner(modelURL: BundledResources.url("cloud_classifier", "tflite")),
                      labels: labels.labels, modelVersion: labels.modelVersion, config: .bundled())
    }

    init(runner: ModelRunner, labels: [String], modelVersion: String, config: RecognizerConfig) throws {
        guard runner.outputCount == labels.count else {
            throw CloudRecognizerError.invalidModelOutput(expected: labels.count, actual: runner.outputCount)
        }
        self.runner = runner
        self.labels = labels
        self.modelVersion = modelVersion
        self.config = config
    }

    /// `rotationDegreesClockwise`: how far the stored pixels must be turned clockwise to be upright (0, 90, 180, 270).
    public func classify(_ image: CGImage, rotationDegreesClockwise: Int = 0) throws -> RecognitionResult {
        decide(try analyze(image, rotationDegreesClockwise: rotationDegreesClockwise))
    }

    public func classify(_ image: UIImage) throws -> RecognitionResult {
        guard let cgImage = image.cgImage else { throw CloudRecognizerError.preprocessingFailed }
        return try classify(cgImage, rotationDegreesClockwise: Self.rotationDegrees(for: image.imageOrientation))
    }

    public func analyze(_ image: CGImage, rotationDegreesClockwise: Int) throws -> FrameAnalysis {
        try analyze(ImagePreprocessor.inputTensor(from: image, rotationDegreesClockwise: rotationDegreesClockwise,
                                                  size: config.inputSize))
    }

    /// Camera frames in 32BGRA.
    public func analyze(_ pixelBuffer: CVPixelBuffer, rotationDegreesClockwise: Int) throws -> FrameAnalysis {
        try analyze(ImagePreprocessor.inputTensor(from: pixelBuffer, rotationDegreesClockwise: rotationDegreesClockwise,
                                                  size: config.inputSize))
    }

    func decide(_ analysis: FrameAnalysis) -> RecognitionResult {
        RecognitionDecider.decide(probabilities: analysis.probabilities, labels: labels,
                                  meanBrightness: analysis.meanBrightness, config: config)
    }

    private func analyze(_ tensor: [Float]) throws -> FrameAnalysis {
        FrameAnalysis(probabilities: try runner.run(tensor), meanBrightness: ImagePreprocessor.meanBrightness(tensor))
    }

    static func rotationDegrees(for orientation: UIImage.Orientation) -> Int {
        switch orientation {
        case .right, .rightMirrored: 90
        case .down, .downMirrored: 180
        case .left, .leftMirrored: 270
        default: 0
        }
    }
}
