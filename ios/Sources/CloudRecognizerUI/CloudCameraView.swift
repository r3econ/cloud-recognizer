import SwiftUI

/// Drop-in screen: point the phone at the sky and see the cloud type with the model's confidence.
/// The host app must declare `NSCameraUsageDescription` in its Info.plist.
public struct CloudCameraView: View {
    private let showsDebugInfo: Bool
    @StateObject private var model = CloudCameraModel()

    public init(showsDebugInfo: Bool = false) {
        self.showsDebugInfo = showsDebugInfo
    }

    public var body: some View {
        CameraPreview(session: model.camera.session)
            .ignoresSafeArea()
            .overlay(alignment: .bottom) {
                OverlayCard(overlay: model.overlay)
                    .padding()
            }
            .overlay(alignment: .top) {
                if showsDebugInfo, let info = model.debugInfo {
                    DebugCaption(text: info)
                }
            }
            .onAppear { model.setVisible(true) }
            .onDisappear { model.setVisible(false) }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didEnterBackgroundNotification)) { _ in
                model.setActive(false)
            }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.willEnterForegroundNotification)) { _ in
                model.setActive(true)
            }
    }
}

private struct OverlayCard: View {
    let overlay: Overlay
    @Environment(\.openURL) private var openURL

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            switch overlay {
            case let .cloud(primary, secondary):
                Text(OverlayText.line(primary))
                    .font(.title2.bold())
                ForEach(secondary, id: \.type) { line in
                    Text(OverlayText.line(line))
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
            case let .maybe(primary, secondary):
                Text(OverlayText.maybeLine(primary))
                    .font(.title2.bold())
                ForEach(secondary, id: \.type) { line in
                    Text(OverlayText.line(line))
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
            case .clearSky:
                Text(OverlayText.clearSky)
                    .font(.title2.bold())
            case .pointAtSky:
                Text(OverlayText.pointAtSky)
                    .font(.title2.bold())
            case .permissionNeeded:
                Text(OverlayText.permissionNeeded)
                    .font(.headline)
                Button(OverlayText.openSettings) {
                    if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}

private struct DebugCaption: View {
    let text: String

    var body: some View {
        Text(text)
            .font(.caption.monospacedDigit())
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(.ultraThinMaterial, in: Capsule())
            .padding(.top)
    }
}
