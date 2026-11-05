import AVFoundation
import SwiftUI

/// Full-bleed live camera preview that follows the interface orientation.
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }

        override init(frame: CGRect) {
            super.init(frame: frame)
            // The preview connection only exists once the session runs; lay out again then to apply the rotation.
            NotificationCenter.default.addObserver(self, selector: #selector(sessionDidStart),
                                                   name: AVCaptureSession.didStartRunningNotification, object: nil)
        }

        required init?(coder: NSCoder) { fatalError("not used") }

        /// Posted on the capture session's background queue, so it must not be main-actor isolated
        /// (Swift 6 traps on the isolation check); hop to the main actor before touching the view.
        @objc private nonisolated func sessionDidStart(_ notification: Notification) {
            Task { @MainActor [weak self] in self?.setNeedsLayout() }
        }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }  // swiftlint:disable:this force_cast

        override func layoutSubviews() {
            super.layoutSubviews()
            guard let connection = previewLayer.connection,
                  let orientation = window?.windowScene?.interfaceOrientation else { return }
            if #available(iOS 17, *) {
                let angle: CGFloat = switch orientation {
                case .landscapeLeft: 180
                case .landscapeRight: 0
                case .portraitUpsideDown: 270
                default: 90
                }
                if connection.isVideoRotationAngleSupported(angle) { connection.videoRotationAngle = angle }
            } else if connection.isVideoOrientationSupported {
                connection.videoOrientation = switch orientation {
                case .landscapeLeft: .landscapeLeft
                case .landscapeRight: .landscapeRight
                case .portraitUpsideDown: .portraitUpsideDown
                default: .portrait
                }
            }
        }
    }
}
