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
            .cloud(primary: CloudCameraLine(type: .cumulus, percent: 87),
                   secondary: [CloudCameraLine(type: .stratocumulus, percent: 6), CloudCameraLine(type: .altocumulus, percent: 3)]))
    #expect(OverlayText.line(CloudCameraLine(type: .cumulus, percent: 87)) == "Cumulus · 87%")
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

@Test func presenterUncertainShowsHedgedGuess() {
    let result = RecognitionResult(state: .uncertain, predictions: [
        CloudPrediction(type: .stratus, confidence: 0.28),
        CloudPrediction(type: .altostratus, confidence: 0.21),
        CloudPrediction(type: .nimbostratus, confidence: 0.14),
    ])
    #expect(ResultPresenter.overlay(for: result, permission: .authorized) ==
            .maybe(primary: CloudCameraLine(type: .stratus, percent: 28),
                   secondary: [CloudCameraLine(type: .altostratus, percent: 21), CloudCameraLine(type: .nimbostratus, percent: 14)]))
    #expect(OverlayText.maybeLine(CloudCameraLine(type: .stratus, percent: 28)) == "Maybe Stratus · 28%")
}

@Test func overlayTitleAndSecondaryForCustomCards() {
    let primary = CloudCameraLine(type: .stratus, percent: 28), runnerUp = CloudCameraLine(type: .altostratus, percent: 21)
    #expect(CloudCameraOverlay.cloud(primary: primary, secondary: [runnerUp]).title == "Stratus · 28%")
    #expect(CloudCameraOverlay.maybe(primary: primary, secondary: [runnerUp]).title == "Maybe Stratus · 28%")
    #expect(CloudCameraOverlay.maybe(primary: primary, secondary: [runnerUp]).secondary == [runnerUp])
    #expect(CloudCameraOverlay.clearSky.title == "Clear sky" && CloudCameraOverlay.clearSky.secondary.isEmpty)
    #expect(CloudCameraOverlay.pointAtSky.title == "Point at the sky")
    #expect(CloudCameraOverlay.permissionNeeded.title == "Camera access is needed to recognize clouds.")
    #expect(runnerUp.text == "Altostratus · 21%")
}
