import Foundation

/// The cloud types the recognizer can name. Raw values are the model's label ids.
public enum CloudType: String, CaseIterable, Sendable {
    case altocumulus, altostratus, cirrocumulus, cirrostratus, cirrus, contrail,
         cumulonimbus, cumulus, nimbostratus, stratocumulus, stratus

    /// Display name: the Latin genus name by default, localizable through the `cloud.<id>` keys.
    public var localizedName: String {
        NSLocalizedString("cloud.\(rawValue)", bundle: .cloudRecognizer, comment: "Cloud type name")
    }
}
