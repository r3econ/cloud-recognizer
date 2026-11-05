import UIKit

enum CameraRotation {
    /// Back-camera frames arrive in the sensor's landscape orientation; this is how far to turn them clockwise
    /// so the sky is upright for the device orientation the user holds.
    static func degreesForBackCamera(_ orientation: UIDeviceOrientation, fallback: Int) -> Int {
        switch orientation {
        case .portrait: 90
        case .landscapeLeft: 0
        case .landscapeRight: 180
        case .portraitUpsideDown: 270
        default: fallback  // face up/down or unknown: keep the last known rotation
        }
    }
}

/// The current frame rotation, written on the main thread and read on the camera queue.
final class RotationBox: @unchecked Sendable {
    private let lock = NSLock()
    private var degrees = 90

    var value: Int {
        get { lock.withLock { degrees } }
        set { lock.withLock { degrees = newValue } }
    }
}
