import CloudRecognizer
import Foundation

enum CameraPermission: Equatable {
    case notDetermined, authorized, denied
}

/// One line of the overlay: a cloud type and its confidence as a whole percentage.
struct OverlayLine: Equatable {
    let type: CloudType
    let percent: Int

    init(type: CloudType, percent: Int) {
        self.type = type
        self.percent = percent
    }

    init(_ prediction: CloudPrediction) {
        self.init(type: prediction.type, percent: Int((prediction.confidence * 100).rounded()))
    }
}

/// What the bottom overlay shows.
enum Overlay: Equatable {
    case cloud(primary: OverlayLine, secondary: [OverlayLine])
    case maybe(primary: OverlayLine, secondary: [OverlayLine])
    case clearSky
    case pointAtSky
    case permissionNeeded
}

enum ResultPresenter {
    static func overlay(for result: RecognitionResult?, permission: CameraPermission) -> Overlay {
        if permission == .denied { return .permissionNeeded }
        guard let result else { return .pointAtSky }
        switch result.state {
        case .clearSky:
            return .clearSky
        case .notSky:
            return .pointAtSky
        case .cloud, .uncertain:
            guard let first = result.predictions.first else { return .pointAtSky }
            let primary = OverlayLine(first), secondary = result.predictions.dropFirst().map(OverlayLine.init)
            return result.state == .cloud ? .cloud(primary: primary, secondary: secondary)
                                          : .maybe(primary: primary, secondary: secondary)
        }
    }
}

enum OverlayText {
    /// "Cumulus · 87%": the percentage is the model's confidence, never labelled as accuracy.
    static func line(_ line: OverlayLine) -> String {
        "\(line.type.localizedName) · \(line.percent)%"
    }

    /// "Maybe Stratus · 28%": a sky the model isn't sure about.
    static func maybeLine(_ line: OverlayLine) -> String {
        String(localized: "Maybe \(line.type.localizedName) · \(line.percent)%", bundle: .module,
               comment: "Best guess when the model isn't sure; the number is its confidence")
    }

    static var pointAtSky: String {
        String(localized: "Point at the sky", bundle: .module,
               comment: "Shown when the camera isn't pointed at the sky or no answer is confident enough")
    }

    static var clearSky: String {
        String(localized: "Clear sky", bundle: .module, comment: "Shown when the sky has no clouds")
    }

    static var permissionNeeded: String {
        String(localized: "Camera access is needed to recognize clouds.", bundle: .module,
               comment: "Shown when camera permission was denied")
    }

    static var openSettings: String {
        String(localized: "Open Settings", bundle: .module,
               comment: "Button that opens the app's settings to allow camera access")
    }
}
