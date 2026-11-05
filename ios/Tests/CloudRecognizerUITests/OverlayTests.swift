import CloudRecognizer
@testable import CloudRecognizerUI
import Testing
import UIKit

@Test func presenterCloud() {
    let result = RecognitionResult(state: .cloud, predictions: [
        CloudPrediction(type: .cumulus, confidence: 0.874),
        CloudPrediction(type: .stratocumulus, confidence: 0.061),
        CloudPrediction(type: .altocumulus, confidence: 0.03),
    ])
    #expect(ResultPresenter.overlay(for: result, permission: .authorized) ==
            .cloud(primary: OverlayLine(type: .cumulus, percent: 87),
                   secondary: [OverlayLine(type: .stratocumulus, percent: 6), OverlayLine(type: .altocumulus, percent: 3)]))
    #expect(OverlayText.line(OverlayLine(type: .cumulus, percent: 87)) == "Cumulus · 87%")
}

@Test func presenterClearSky() {
    #expect(ResultPresenter.overlay(for: RecognitionResult(state: .clearSky, predictions: []), permission: .authorized) == .clearSky)
}

@Test func presenterNotSkyAndNoResult() {
    #expect(ResultPresenter.overlay(for: RecognitionResult(state: .notSky, predictions: []), permission: .authorized) == .pointAtSky)
    #expect(ResultPresenter.overlay(for: nil, permission: .notDetermined) == .pointAtSky)
}

@Test func presenterPermissionDenied() {
    #expect(ResultPresenter.overlay(for: RecognitionResult(state: .clearSky, predictions: []), permission: .denied) == .permissionNeeded)
}

@Test func copyIsExact() {
    #expect(OverlayText.pointAtSky == "Point at the sky" && OverlayText.clearSky == "Clear sky")
    #expect(OverlayText.permissionNeeded == "Camera access is needed to recognize clouds.")
    #expect(OverlayText.openSettings == "Open Settings")
}

@Test func backCameraDegrees() {
    #expect(CameraRotation.degreesForBackCamera(.portrait, fallback: 0) == 90)
    #expect(CameraRotation.degreesForBackCamera(.landscapeLeft, fallback: 0) == 0)
    #expect(CameraRotation.degreesForBackCamera(.landscapeRight, fallback: 0) == 180)
    #expect(CameraRotation.degreesForBackCamera(.portraitUpsideDown, fallback: 0) == 270)
    #expect(CameraRotation.degreesForBackCamera(.faceUp, fallback: 90) == 90)
}
