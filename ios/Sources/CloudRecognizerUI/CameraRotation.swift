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

    /// Device orientation from the accelerometer's gravity vector (in g), which keeps working when the user has
    /// Portrait Orientation Lock on. When the phone points steeply up or down (gravity mostly along z), the last
    /// orientation is kept.
    static func orientation(gravityX x: Double, gravityY y: Double, previous: UIDeviceOrientation) -> UIDeviceOrientation {
        guard max(abs(x), abs(y)) >= 0.5 else { return previous }
        if abs(y) >= abs(x) { return y < 0 ? .portrait : .portraitUpsideDown }
        return x < 0 ? .landscapeLeft : .landscapeRight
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

/// The camera runs only while the screen is visible and the app is active.
struct CameraLifecycle: Equatable {
    var visible = false
    var active = true
    var shouldRun: Bool { visible && active }
}
