import AVFoundation
@testable import CloudRecognizerUI
import Testing

/// AVFoundation posts didStartRunningNotification on the session's background queue; the preview must not trap.
@MainActor
@Test func previewSurvivesSessionStartNotificationFromBackgroundQueue() async {
    let view = CameraPreview.PreviewView(frame: .zero)
    await Task.detached {
        NotificationCenter.default.post(name: AVCaptureSession.didStartRunningNotification, object: nil)
    }.value
    _ = view  // keep the observer alive while the notification is delivered
}
