import CloudRecognizerUI
import SwiftUI

@main
struct CloudRecognizerDemoApp: App {
    var body: some Scene {
        WindowGroup {
            CloudCameraView(showsDebugInfo: true)
        }
    }
}
