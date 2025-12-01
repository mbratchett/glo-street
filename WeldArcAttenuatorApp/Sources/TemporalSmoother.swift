import Foundation

/// Exponential moving average for stabilizing thresholds.
struct TemporalSmoother {
    private let alpha: Float
    private var state: Float?

    init(alpha: Float) {
        self.alpha = alpha
    }

    mutating func update(value: Float) -> Float {
        if let current = state {
            let next = (1 - alpha) * current + alpha * value
            state = next
            return next
        } else {
            state = value
            return value
        }
    }
}
