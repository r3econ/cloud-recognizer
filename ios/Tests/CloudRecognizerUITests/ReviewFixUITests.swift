@testable import CloudRecognizerUI
import Testing
import UIKit

@Test func cameraRunsOnlyWhenVisibleAndActive() {
    var lifecycle = CameraLifecycle()
    #expect(!lifecycle.shouldRun)
    lifecycle.visible = true
    #expect(lifecycle.shouldRun)
    lifecycle.active = false  // app backgrounded
    #expect(!lifecycle.shouldRun)
    lifecycle.visible = false  // screen left while in background…
    lifecycle.active = true    // …then the app returns: the hidden screen must not restart the camera
    #expect(!lifecycle.shouldRun)
}

@Test func orientationFromGravityWorksUnderOrientationLock() {
    #expect(CameraRotation.orientation(gravityX: 0, gravityY: -1, previous: .unknown) == .portrait)
    #expect(CameraRotation.orientation(gravityX: -0.9, gravityY: -0.1, previous: .portrait) == .landscapeLeft)
    #expect(CameraRotation.orientation(gravityX: 0.9, gravityY: 0.1, previous: .portrait) == .landscapeRight)
    #expect(CameraRotation.orientation(gravityX: 0.1, gravityY: 0.95, previous: .portrait) == .portraitUpsideDown)
    // pointing at the sky: gravity mostly along z, so keep the last orientation
    #expect(CameraRotation.orientation(gravityX: 0.2, gravityY: -0.3, previous: .landscapeLeft) == .landscapeLeft)
}
