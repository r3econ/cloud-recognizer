import AVFoundation
import CloudRecognizer
import CoreMotion
import UIKit

/// Wires the camera to the recognizer and publishes what the overlay shows.
/// (`ObservableObject` because the package supports iOS 15; `@Observable` needs iOS 17.)
@MainActor
final class CloudCameraModel: ObservableObject {
    @Published private(set) var overlay: CloudCameraOverlay = .pointAtSky
    @Published private(set) var debugInfo: String?
    let camera = CameraSession()
    private var lifecycle = CameraLifecycle()
    private var running = false
    private var starting = false
    private var recognizer: CloudRecognizer?
    private var live: LiveRecognizer<CameraFrame>?
    private var permission: CameraPermission = .notDetermined
    private let rotation = RotationBox()
    private let motion = CMMotionManager()
    private var deviceOrientation: UIDeviceOrientation = .portrait

    func setVisible(_ visible: Bool) {
        lifecycle.visible = visible
        apply()
    }

    func setActive(_ active: Bool) {
        lifecycle.active = active
        apply()
    }

    /// Starts or stops the camera to match `lifecycle`. Safe to call repeatedly; one start runs at a time.
    private func apply() {
        if lifecycle.shouldRun {
            guard !running, !starting else { return }
            starting = true
            Task { await start() }
        } else if running {
            stop()
        }
    }

    private func start() async {
        permission = await Self.requestPermission()
        starting = false
        overlay = ResultPresenter.overlay(for: nil, permission: permission)
        // The screen may have been left (or the app backgrounded) while the permission prompt was up.
        guard lifecycle.shouldRun, !running, permission == .authorized,
              let live = makeLiveRecognizer(), let recognizer else { return }
        running = true
        startOrientationUpdates()
        let rotation = self.rotation, version = recognizer.modelVersion
        camera.setFrameHandler { [weak self] pixelBuffer in
            let frame = CameraFrame(pixelBuffer: pixelBuffer, rotationDegreesClockwise: rotation.value)
            guard let result = live.process(frame) else { return }
            let milliseconds = live.lastInferenceMilliseconds
            Task { @MainActor in self?.show(result, milliseconds: milliseconds, modelVersion: version) }
        }
        camera.start()
    }

    private func stop() {
        running = false
        camera.setFrameHandler(nil)
        camera.stop()
        motion.stopAccelerometerUpdates()
    }

    private func makeLiveRecognizer() -> LiveRecognizer<CameraFrame>? {
        if let live { return live }
        guard let recognizer = try? CloudRecognizer() else { return nil }
        self.recognizer = recognizer
        live = .camera(recognizer)
        return live
    }

    private func show(_ result: RecognitionResult, milliseconds: Double?, modelVersion: String) {
        guard running else { return }
        overlay = ResultPresenter.overlay(for: result, permission: permission)
        debugInfo = milliseconds.map { "Model \(modelVersion) · \(Int($0.rounded())) ms" }
    }

    /// Orientation from the accelerometer, because device-orientation notifications stop under orientation lock.
    private func startOrientationUpdates() {
        guard motion.isAccelerometerAvailable else { return }  // e.g. the simulator: keep portrait
        motion.accelerometerUpdateInterval = 0.2
        motion.startAccelerometerUpdates(to: .main) { [weak self] data, _ in
            guard let data else { return }
            MainActor.assumeIsolated { self?.updateOrientation(gravityX: data.acceleration.x, gravityY: data.acceleration.y) }
        }
    }

    private func updateOrientation(gravityX: Double, gravityY: Double) {
        deviceOrientation = CameraRotation.orientation(gravityX: gravityX, gravityY: gravityY, previous: deviceOrientation)
        rotation.value = CameraRotation.degreesForBackCamera(deviceOrientation, fallback: rotation.value)
    }

    private static func requestPermission() async -> CameraPermission {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: .authorized
        case .notDetermined: await AVCaptureDevice.requestAccess(for: .video) ? .authorized : .denied
        default: .denied
        }
    }
}
