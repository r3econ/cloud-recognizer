import Foundation
import TensorFlowLiteC

/// Runs the model on one preprocessed input (224×224×3 floats, 0–255) and returns its probabilities.
protocol ModelRunner: Sendable {
    var inputCount: Int { get }
    var outputCount: Int { get }
    func run(_ input: [Float]) throws -> [Float]
}

/// LiteRT (TensorFlow Lite) through its C API. Calls are serialized; the interpreter isn't thread-safe.
final class LiteRTModelRunner: ModelRunner, @unchecked Sendable {
    let inputCount: Int
    let outputCount: Int
    private let model: OpaquePointer
    private let interpreter: OpaquePointer
    private let lock = NSLock()

    init(modelURL: URL, threadCount: Int = 2) throws {
        guard let model = TfLiteModelCreateFromFile(modelURL.path) else {
            throw CloudRecognizerError.runtime("could not load model at \(modelURL.lastPathComponent)")
        }
        let options = TfLiteInterpreterOptionsCreate()
        defer { TfLiteInterpreterOptionsDelete(options) }
        TfLiteInterpreterOptionsSetNumThreads(options, Int32(threadCount))
        guard let interpreter = TfLiteInterpreterCreate(model, options) else {
            TfLiteModelDelete(model)
            throw CloudRecognizerError.runtime("could not create interpreter")
        }
        guard TfLiteInterpreterAllocateTensors(interpreter) == kTfLiteOk else {
            TfLiteInterpreterDelete(interpreter)
            TfLiteModelDelete(model)
            throw CloudRecognizerError.runtime("could not allocate tensors")
        }
        self.model = model
        self.interpreter = interpreter
        inputCount = TfLiteTensorByteSize(TfLiteInterpreterGetInputTensor(interpreter, 0)) / MemoryLayout<Float>.size
        outputCount = TfLiteTensorByteSize(TfLiteInterpreterGetOutputTensor(interpreter, 0)) / MemoryLayout<Float>.size
    }

    deinit {
        TfLiteInterpreterDelete(interpreter)
        TfLiteModelDelete(model)
    }

    func run(_ input: [Float]) throws -> [Float] {
        guard input.count == inputCount else {
            throw CloudRecognizerError.runtime("expected \(inputCount) input values, got \(input.count)")
        }
        lock.lock()
        defer { lock.unlock() }
        let copiedIn = input.withUnsafeBytes { bytes in
            TfLiteTensorCopyFromBuffer(TfLiteInterpreterGetInputTensor(interpreter, 0), bytes.baseAddress, bytes.count)
        }
        guard copiedIn == kTfLiteOk, TfLiteInterpreterInvoke(interpreter) == kTfLiteOk else {
            throw CloudRecognizerError.runtime("inference failed")
        }
        var output = [Float](repeating: 0, count: outputCount)
        let copiedOut = output.withUnsafeMutableBytes { bytes in
            TfLiteTensorCopyToBuffer(TfLiteInterpreterGetOutputTensor(interpreter, 0), bytes.baseAddress, bytes.count)
        }
        guard copiedOut == kTfLiteOk else { throw CloudRecognizerError.runtime("could not read output") }
        return output
    }
}
