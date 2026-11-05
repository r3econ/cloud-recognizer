import AVFoundation

/// The back camera delivering 32BGRA frames on a background queue.
final class CameraSession: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    // `session` is configured and started only on `sessionQueue`; the frame handler is guarded by `handlerLock`
    // because frames keep arriving on `frameQueue` while the main thread may replace it.
    let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "ch.srf.cloudrecognizer.camera.session")
    private let frameQueue = DispatchQueue(label: "ch.srf.cloudrecognizer.camera.frames")
    private let handlerLock = NSLock()
    private var frameHandler: (@Sendable (CVPixelBuffer) -> Void)?
    private var configured = false

    func setFrameHandler(_ handler: (@Sendable (CVPixelBuffer) -> Void)?) {
        handlerLock.withLock { frameHandler = handler }
    }

    func start() {
        sessionQueue.async { [self] in
            configureIfNeeded()
            if !session.isRunning { session.startRunning() }
        }
    }

    func stop() {
        sessionQueue.async { [self] in
            if session.isRunning { session.stopRunning() }
        }
    }

    private func configureIfNeeded() {
        guard !configured else { return }
        configured = true
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else { return }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: frameQueue)
        if session.canAddOutput(output) { session.addOutput(output) }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer),
              let handler = handlerLock.withLock({ frameHandler }) else { return }
        handler(pixelBuffer)
    }
}
