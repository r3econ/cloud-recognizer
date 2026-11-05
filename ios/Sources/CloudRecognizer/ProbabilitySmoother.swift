/// Mean of the probability vectors seen within the last `windowSeconds`. A port of the reference `Smoother`.
struct ProbabilitySmoother: Sendable {
    let windowSeconds: Double
    private var frames: [(t: Double, probabilities: [Float])] = []

    init(windowSeconds: Double) {
        self.windowSeconds = windowSeconds
    }

    mutating func add(_ probabilities: [Float], at t: Double) -> [Float] {
        if let last = frames.last, t < last.t { reset() }  // clock went backwards: start over
        frames.append((t, probabilities))
        frames.removeAll { t - $0.t >= windowSeconds }
        var sum = [Float](repeating: 0, count: probabilities.count)
        for frame in frames {
            for i in sum.indices { sum[i] += frame.probabilities[i] }
        }
        let count = Float(frames.count)
        return sum.map { $0 / count }
    }

    mutating func reset() {
        frames.removeAll()
    }
}
