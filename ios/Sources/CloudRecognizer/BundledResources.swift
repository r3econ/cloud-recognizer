import Foundation

extension Bundle {
    /// The package's resource bundle (model, labels, config, model card, NOTICE, cloud names).
    static var cloudRecognizer: Bundle { .module }
}

enum BundledResources {
    static func url(_ name: String, _ ext: String) throws -> URL {
        guard let url = Bundle.cloudRecognizer.url(forResource: name, withExtension: ext, subdirectory: "ModelFiles") else {
            throw CloudRecognizerError.resourceMissing("\(name).\(ext)")
        }
        return url
    }

    static func decode<T: Decodable>(_ type: T.Type, from name: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(contentsOf: url(name, "json")))
    }
}

/// Runtime settings shared with Android (`recognizer_config.json`).
struct RecognizerConfig: Decodable, Equatable, Sendable {
    let inputSize: Int
    let minConfidence: Float
    let minMeanBrightness: Float
    let smoothingWindowSeconds: Double
    let maxFramesPerSecond: Double
    let topK: Int

    static func bundled() throws -> RecognizerConfig {
        try BundledResources.decode(RecognizerConfig.self, from: "recognizer_config")
    }
}

/// The model's output order (`labels.json`).
struct ModelLabels: Decodable, Sendable {
    let modelVersion: String
    let labels: [String]

    static func bundled() throws -> ModelLabels {
        try BundledResources.decode(ModelLabels.self, from: "labels")
    }
}
