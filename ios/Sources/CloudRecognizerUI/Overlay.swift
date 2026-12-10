import CloudRecognizer
import Foundation

enum CameraPermission: Equatable {
    case notDetermined, authorized, denied
}

/// One line of the overlay: a cloud type and its confidence as a whole percentage.
public struct CloudCameraLine: Equatable, Sendable {
    public let type: CloudType
    /// The model's confidence, 0–100. Not accuracy: label it as confidence if you show it.
    public let percent: Int

    /// "Cumulus · 87%", localized.
    public var text: String { OverlayText.line(self) }

    public init(type: CloudType, percent: Int) {
        self.type = type
        self.percent = percent
    }

    init(_ prediction: CloudPrediction) {
        self.init(type: prediction.type, percent: Int((prediction.confidence * 100).rounded()))
    }
}

/// What the camera screen currently has to say, for the card at the bottom of `CloudCameraView`.
public enum CloudCameraOverlay: Equatable, Sendable {
    /// A confident answer, with up to two runner-ups.
    case cloud(primary: CloudCameraLine, secondary: [CloudCameraLine])
    /// Sky, but the model isn't sure: best guesses, shown as "Maybe …".
    case maybe(primary: CloudCameraLine, secondary: [CloudCameraLine])
    case clearSky
    /// Not sky, too dark, or no answer yet.
    case pointAtSky
    /// Camera access was denied. Offer a way to `UIApplication.openSettingsURLString`.
    case permissionNeeded

    /// The main line the default card shows, localized: "Cumulus · 87%", "Maybe Stratus · 28%",
    /// "Clear sky", "Point at the sky" or "Camera access is needed to recognize clouds."
    public var title: String {
        switch self {
        case let .cloud(primary, _): OverlayText.line(primary)
        case let .maybe(primary, _): OverlayText.maybeLine(primary)
        case .clearSky: OverlayText.clearSky
        case .pointAtSky: OverlayText.pointAtSky
        case .permissionNeeded: OverlayText.permissionNeeded
        }
    }

    /// The runner-ups under the main line; empty unless `.cloud` or `.maybe`.
    public var secondary: [CloudCameraLine] {
        switch self {
        case let .cloud(_, secondary), let .maybe(_, secondary): secondary
        case .clearSky, .pointAtSky, .permissionNeeded: []
        }
    }
}

enum ResultPresenter {
    static func overlay(for result: RecognitionResult?, permission: CameraPermission) -> CloudCameraOverlay {
        if permission == .denied { return .permissionNeeded }
        guard let result else { return .pointAtSky }
        switch result.state {
        case .clearSky:
            return .clearSky
        case .notSky:
            return .pointAtSky
        case .cloud, .uncertain:
            guard let first = result.predictions.first else { return .pointAtSky }
            let primary = CloudCameraLine(first), secondary = result.predictions.dropFirst().map(CloudCameraLine.init)
            return result.state == .cloud ? .cloud(primary: primary, secondary: secondary)
                                          : .maybe(primary: primary, secondary: secondary)
        }
    }
}

enum OverlayText {
    /// "Cumulus · 87%": the percentage is the model's confidence, never labelled as accuracy.
    static func line(_ line: CloudCameraLine) -> String {
        "\(line.type.localizedName) · \(line.percent)%"
    }

    /// "Maybe Stratus · 28%": a sky the model isn't sure about.
    static func maybeLine(_ line: CloudCameraLine) -> String {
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
