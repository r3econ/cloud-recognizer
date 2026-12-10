import CloudRecognizer
import CloudRecognizerUI // not @testable: these must compile with public API only
import SwiftUI
import Testing

@MainActor @Test func cameraViewTakesDefaultOrCustomCard() {
    let builtIn: CloudCameraView<CloudCameraCard> = CloudCameraView()
    let debug = CloudCameraView(showsDebugInfo: true)
    let custom = CloudCameraView { overlay in
        VStack {
            Text(overlay.title).font(.largeTitle)
            ForEach(overlay.secondary, id: \.type) { Text("\($0.type.localizedName) \($0.percent)") }
        }
    }
    let wrapped = CloudCameraView { overlay in CloudCameraCard(overlay).tint(.orange) }
    _ = (builtIn, debug, custom, wrapped)
    #expect(CloudCameraLine(type: .cumulus, percent: 87).text == "Cumulus · 87%")
}
