// swift-tools-version: 6.1
// The manifest lives at the repository root so the package can be added by URL; sources are under ios/.
import PackageDescription

let package = Package(
    name: "CloudRecognizer",
    defaultLocalization: "en",
    platforms: [
        .iOS(.v15),
    ],
    products: [
        .library(name: "CloudRecognizer", targets: ["CloudRecognizer"]),
        .library(name: "CloudRecognizerUI", targets: ["CloudRecognizerUI"]),
    ],
    targets: [
        // Google's TensorFlowLiteC 2.17.0 (the LiteRT C API) from its official iOS release; there is no
        // official SwiftPM package. Repackaged as a static-library xcframework (Google ships a static object in a
        // framework wrapper, which Xcode would try to embed); simulator slice arm64 only.
        .binaryTarget(
            name: "TensorFlowLiteC",
            path: "ios/Frameworks/TensorFlowLiteC.xcframework"
        ),
        .target(
            name: "CloudRecognizer",
            dependencies: ["TensorFlowLiteC"],
            path: "ios/Sources/CloudRecognizer",
            resources: [.copy("ModelFiles"), .process("Localization"), .process("PrivacyInfo.xcprivacy")],
            linkerSettings: [.linkedLibrary("c++")]
        ),
        .target(
            name: "CloudRecognizerUI",
            dependencies: ["CloudRecognizer"],
            path: "ios/Sources/CloudRecognizerUI",
            resources: [.process("Localization")]
        ),
        .testTarget(
            name: "CloudRecognizerTests",
            dependencies: ["CloudRecognizer"],
            path: "ios/Tests/CloudRecognizerTests",
            resources: [.copy("Fixtures")]
        ),
        .testTarget(
            name: "CloudRecognizerUITests",
            dependencies: ["CloudRecognizerUI"],
            path: "ios/Tests/CloudRecognizerUITests"
        ),
    ]
)
