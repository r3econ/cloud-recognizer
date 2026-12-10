import SwiftUI

/// Drop-in screen: point the phone at the sky and see the cloud type with the model's confidence.
/// The host app must declare `NSCameraUsageDescription` in its Info.plist.
///
/// `CloudCameraView()` shows the built-in `CloudCameraCard`. To style it yourself, pass your own card:
///
/// ```swift
/// CloudCameraView { overlay in
///     Text(overlay.title).font(.custom("Avenir Next", size: 24))
/// }
/// ```
///
/// The card sits over the camera preview, aligned to the bottom, inside the safe area.
public struct CloudCameraView<Card: View>: View {
    private let showsDebugInfo: Bool
    private let card: (CloudCameraOverlay) -> Card
    @StateObject private var model = CloudCameraModel()

    /// - Parameters:
    ///   - showsDebugInfo: Shows the model version and per-frame inference time at the top.
    ///   - card: The view drawn over the camera for the current answer. On `.permissionNeeded`, offer a way
    ///     to open `UIApplication.openSettingsURLString`, or the user has no way to allow the camera.
    public init(showsDebugInfo: Bool = false, @ViewBuilder card: @escaping (CloudCameraOverlay) -> Card) {
        self.showsDebugInfo = showsDebugInfo
        self.card = card
    }

    public var body: some View {
        CameraPreview(session: model.camera.session)
            .ignoresSafeArea()
            .overlay(alignment: .bottom) {
                card(model.overlay)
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

extension CloudCameraView where Card == CloudCameraCard {
    /// The screen with the built-in card.
    public init(showsDebugInfo: Bool = false) {
        self.init(showsDebugInfo: showsDebugInfo) { CloudCameraCard($0) }
    }
}

/// The built-in card: the answer on a material background, with an Open Settings button when camera access
/// was denied. Use it inside your own card to keep its look and add to it.
public struct CloudCameraCard: View {
    private let overlay: CloudCameraOverlay
    @Environment(\.openURL) private var openURL

    public init(_ overlay: CloudCameraOverlay) {
        self.overlay = overlay
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if overlay == .permissionNeeded {
                Text(overlay.title)
                    .font(.headline)
                Button(OverlayText.openSettings) {
                    if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                }
                .buttonStyle(.borderedProminent)
            } else {
                Text(overlay.title)
                    .font(.title2.bold())
                ForEach(overlay.secondary, id: \.type) { line in
                    Text(line.text)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .padding()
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
