@testable import CloudRecognizer
import CoreGraphics
import CoreVideo
import Foundation
import Testing

@Test func privacyManifestDeclaresSystemBootTime() throws {
    let url = try #require(Bundle.cloudRecognizer.url(forResource: "PrivacyInfo", withExtension: "xcprivacy"))
    let plist = try #require(try PropertyListSerialization.propertyList(from: Data(contentsOf: url), format: nil) as? [String: Any])
    let types = (plist["NSPrivacyAccessedAPITypes"] as? [[String: Any]] ?? []).compactMap { $0["NSPrivacyAccessedAPIType"] as? String }
    #expect(types.contains("NSPrivacyAccessedAPICategorySystemBootTime"))
    #expect(types.contains("NSPrivacyAccessedAPICategoryFileTimestamp"))
}

@Test func extendedRangeImagesClassify() throws {
    let space = try #require(CGColorSpace(name: CGColorSpace.extendedSRGB))
    let context = try #require(CGContext(data: nil, width: 64, height: 48, bitsPerComponent: 16, bytesPerRow: 64 * 8,
                                         space: space,
                                         bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                                             | CGBitmapInfo.floatComponents.rawValue
                                             | CGBitmapInfo.byteOrder16Little.rawValue))
    context.setFillColor(red: 0.4, green: 0.6, blue: 0.9, alpha: 1)
    context.fill(CGRect(x: 0, y: 0, width: 64, height: 48))
    let image = try #require(context.makeImage())
    let result = try CloudRecognizer().classify(image)
    #expect([.cloud, .uncertain, .clearSky, .notSky].contains(result.state))
}

@Test func cameraFramePreprocessingIsFastEvenInDebug() throws {
    var buffer: CVPixelBuffer?
    CVPixelBufferCreate(nil, 1280, 720, kCVPixelFormatType_32BGRA, nil, &buffer)
    let frame = try #require(buffer)
    var best = Double.infinity
    for _ in 0..<3 {
        let start = ProcessInfo.processInfo.systemUptime
        _ = try ImagePreprocessor.inputTensor(from: frame, rotationDegreesClockwise: 90, size: 224)
        best = min(best, (ProcessInfo.processInfo.systemUptime - start) * 1000)
    }
    #expect(best < 150, "best of 3: \(best) ms")
}
