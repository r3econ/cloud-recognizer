import AVFoundation
import CloudRecognizer
import UIKit

/// Wires the camera to the recognizer and publishes what the overlay shows.
/// (`ObservableObject` because the package supports iOS 15; `@Observable` needs iOS 17.)
@MainActor
final class CloudCameraModel: ObservableObject {
    @Published private(set) var overlay: Overlay = .pointAtSky
    @Published private(set) var debugInfo: String?
    let camera = CameraSession()
    private var recognizer: CloudRecognizer?
    private var live: LiveRecognizer<CameraFrame>?
    private var permission: CameraPermission = .notDetermined
    private let rotation = RotationBox()
    private var orientationObserver: NSObjectProtocol?
    private var running = false

    func start() async {
        guard !running else { return }
        permission = await Self.requestPermission()
        overlay = ResultPresenter.overlay(for: nil, permission: permission)
        guard permission == .authorized, let live = makeLiveRecognizer(), let recognizer else { return }
        running = true
        UIDevice.current.beginGeneratingDeviceOrientationNotifications()
        updateRotation()
        orientationObserver = NotificationCenter.default.addObserver(
            forName: UIDevice.orientationDidChangeNotification, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.updateRotation() }
            }
        let rotation = self.rotation, version = recognizer.modelVersion
        camera.onFrame = { [weak self] pixelBuffer in
            let frame = CameraFrame(pixelBuffer: pixelBuffer, rotationDegreesClockwise: rotation.value)
            guard let result = live.process(frame) else { return }
            let milliseconds = live.lastInferenceMilliseconds
            Task { @MainActor in self?.show(result, milliseconds: milliseconds, modelVersion: version) }
        }
        camera.start()
    }

    func stop() {
        guard running else { return }
        running = false
        camera.stop()
        if let orientationObserver { NotificationCenter.default.removeObserver(orientationObserver) }
        orientationObserver = nil
        UIDevice.current.endGeneratingDeviceOrientationNotifications()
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

    private func updateRotation() {
        rotation.value = CameraRotation.degreesForBackCamera(UIDevice.current.orientation, fallback: rotation.value)
    }

    private static func requestPermission() async -> CameraPermission {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: .authorized
        case .notDetermined: await AVCaptureDevice.requestAccess(for: .video) ? .authorized : .denied
        default: .denied
        }
    }
}
