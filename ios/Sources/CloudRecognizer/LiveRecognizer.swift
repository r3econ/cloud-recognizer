import CoreVideo
import Foundation

/// One camera frame and how far it must be turned clockwise to be upright.
public struct CameraFrame: @unchecked Sendable {  // CVPixelBuffer is immutable while we read it
    public let pixelBuffer: CVPixelBuffer
    public let rotationDegreesClockwise: Int

    public init(pixelBuffer: CVPixelBuffer, rotationDegreesClockwise: Int) {
        self.pixelBuffer = pixelBuffer
        self.rotationDegreesClockwise = rotationDegreesClockwise
    }
}

/// Feeds a stream of frames to the recognizer: skips frames while one is being analyzed or faster than
/// `maxFramesPerSecond`, and smooths results over about a second so the answer doesn't flicker.
public final class LiveRecognizer<Frame>: @unchecked Sendable {  // mutable state is guarded by `lock`
    private let labels: [String]
    private let config: RecognizerConfig
    private let analyze: @Sendable (Frame) throws -> FrameAnalysis
    private let clock: @Sendable () -> Double
    private let lock = NSLock()
    private var busy = false
    private var lastProcessedAt: Double?
    private var smoother: ProbabilitySmoother
    private var inferenceMilliseconds: Double?

    public convenience init(recognizer: CloudRecognizer,
                            analyze: @escaping @Sendable (Frame) throws -> FrameAnalysis,
                            clock: @escaping @Sendable () -> Double = { ProcessInfo.processInfo.systemUptime }) {
        self.init(labels: recognizer.labels, config: recognizer.config, analyze: analyze, clock: clock)
    }

    init(labels: [String], config: RecognizerConfig, analyze: @escaping @Sendable (Frame) throws -> FrameAnalysis,
         clock: @escaping @Sendable () -> Double) {
        self.labels = labels
        self.config = config
        self.analyze = analyze
        self.clock = clock
        smoother = ProbabilitySmoother(windowSeconds: config.smoothingWindowSeconds)
    }

    /// How long the last analyzed frame took, for diagnostics.
    public var lastInferenceMilliseconds: Double? { lock.withLock { inferenceMilliseconds } }

    /// Returns nil when the frame was skipped (busy, too soon, or unreadable).
    public func process(_ frame: Frame) -> RecognitionResult? {
        let now = clock()
        lock.lock()
        let tooSoon = lastProcessedAt.map { now - $0 < 1 / config.maxFramesPerSecond } ?? false
        if busy || tooSoon {
            lock.unlock()
            return nil
        }
        busy = true
        lastProcessedAt = now
        lock.unlock()

        let started = ProcessInfo.processInfo.systemUptime
        let analysis = try? analyze(frame)
        let elapsed = (ProcessInfo.processInfo.systemUptime - started) * 1000

        lock.lock()
        defer {
            busy = false
            lock.unlock()
        }
        guard let analysis else { return nil }
        inferenceMilliseconds = elapsed
        if analysis.meanBrightness < config.minMeanBrightness {
            smoother.reset()  // lens covered: don't let the old sky leak into the next answer
            return RecognitionResult(state: .notSky, predictions: [])
        }
        let smoothed = smoother.add(analysis.probabilities, at: now)
        return RecognitionDecider.decide(probabilities: smoothed, labels: labels,
                                         meanBrightness: analysis.meanBrightness, config: config)
    }
}

extension LiveRecognizer where Frame == CameraFrame {
    /// A live recognizer for 32BGRA camera frames.
    public static func camera(_ recognizer: CloudRecognizer) -> LiveRecognizer<CameraFrame> {
        LiveRecognizer(recognizer: recognizer) { frame in
            try recognizer.analyze(frame.pixelBuffer, rotationDegreesClockwise: frame.rotationDegreesClockwise)
        }
    }
}
