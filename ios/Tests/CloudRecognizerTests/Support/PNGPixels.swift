import CoreGraphics
import Foundation
import ImageIO

enum PNGPixels {
    /// RGB values 0–255 in row-major HWC order, read without any color conversion or scaling.
    static func rgbFloats(_ url: URL) -> [Float] {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return [] }
        let width = image.width, height = image.height
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = image.colorSpace ?? CGColorSpaceCreateDeviceRGB()
        rgba.withUnsafeMutableBytes { buffer in
            let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                    bytesPerRow: width * 4, space: colorSpace,
                                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            context?.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        var rgb = [Float](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            rgb[i * 3] = Float(rgba[i * 4])
            rgb[i * 3 + 1] = Float(rgba[i * 4 + 1])
            rgb[i * 3 + 2] = Float(rgba[i * 4 + 2])
        }
        return rgb
    }
}
