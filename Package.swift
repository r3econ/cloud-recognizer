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
        .target(
            name: "CloudRecognizer",
            path: "ios/Sources/CloudRecognizer",
            resources: [.copy("ModelFiles"), .process("Localization")]
        ),
        .target(
            name: "CloudRecognizerUI",
            dependencies: ["CloudRecognizer"],
            path: "ios/Sources/CloudRecognizerUI"
        ),
        .testTarget(
            name: "CloudRecognizerTests",
            dependencies: ["CloudRecognizer"],
            path: "ios/Tests/CloudRecognizerTests",
            resources: [.copy("Fixtures")]
        ),
    ]
)
