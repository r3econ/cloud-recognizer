@testable import CloudRecognizer
import Foundation
import Testing

final class ManualClock: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Double = 0
    var t: Double {
        get { lock.withLock { value } }
        set { lock.withLock { value = newValue } }
    }
}

private func frame(_ label: String, brightness: Float = 120) throws -> FrameAnalysis {
    let labels = try ModelLabels.bundled().labels
    return FrameAnalysis(probabilities: labels.map { $0 == label ? 1 : 0 }, meanBrightness: brightness)
}

private func makeLive(_ clock: ManualClock) throws -> LiveRecognizer<FrameAnalysis> {
    LiveRecognizer(labels: try ModelLabels.bundled().labels, config: try .bundled(), analyze: { $0 }, clock: { clock.t })
}

@Test func rateLimitsToMaxFramesPerSecond() throws {
    let clock = ManualClock()
    let live = try makeLive(clock)  // bundled maxFramesPerSecond = 5
    #expect(live.process(try frame("cumulus")) != nil)
    clock.t = 0.1
    #expect(live.process(try frame("cumulus")) == nil)
    clock.t = 0.2
    #expect(live.process(try frame("cumulus")) != nil)
}

@Test func dropsFrameWhileBusy() throws {
    let clock = ManualClock()
    let entered = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
    let first = try frame("cumulus")
    let live = LiveRecognizer<Int>(labels: try ModelLabels.bundled().labels, config: try .bundled(), analyze: { n in
        if n == 1 { entered.signal(); release.wait() }
        return first
    }, clock: { clock.t })
    let done = DispatchSemaphore(value: 0)
    DispatchQueue.global().async { _ = live.process(1); done.signal() }
    entered.wait()
    clock.t = 1.0  // well past the rate limit: only the busy flag can drop this frame
    #expect(live.process(2) == nil)
    release.signal()
    done.wait()
}

@Test func smoothsAcrossFrames() throws {
    let clock = ManualClock()
    let live = try makeLive(clock)
    _ = live.process(try frame("cumulus"))
    clock.t = 0.2
    let result = try #require(live.process(try frame("stratus")))
    #expect(result.state == .cloud)
    #expect(Array(result.predictions.prefix(2)) == [CloudPrediction(type: .cumulus, confidence: 0.5),
                                                     CloudPrediction(type: .stratus, confidence: 0.5)])
}

@Test func darkFrameClearsHistory() throws {
    let clock = ManualClock()
    let live = try makeLive(clock)
    _ = live.process(try frame("cumulus"))
    clock.t = 0.2
    #expect(live.process(try frame("cumulus", brightness: 5))?.state == .notSky)
    clock.t = 0.4
    #expect(live.process(try frame("stratus"))?.predictions.first == CloudPrediction(type: .stratus, confidence: 1))
}

@Test func analyzeErrorReturnsNil() throws {
    let clock = ManualClock()
    let good = try frame("cumulus")
    let live = LiveRecognizer<Int>(labels: try ModelLabels.bundled().labels, config: try .bundled(), analyze: { n in
        if n == 0 { throw CloudRecognizerError.preprocessingFailed }
        return good
    }, clock: { clock.t })
    #expect(live.process(0) == nil)
    clock.t = 0.2
    #expect(live.process(1) != nil)
}

@Test func recordsInferenceTime() throws {
    let live = try makeLive(ManualClock())
    #expect(live.lastInferenceMilliseconds == nil)
    _ = live.process(try frame("cumulus"))
    #expect(live.lastInferenceMilliseconds != nil)
}
