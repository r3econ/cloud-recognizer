import CoreGraphics
import CoreVideo
import Foundation

/// The pinned resampler: a port of `resize_weights` in training/cloudrec/preprocess.py (PIL BILINEAR's
/// antialiased tent filter, kept in float). Platform scalers differ enough to change answers, so none is used.
struct Resampler {
    struct Tap {
        let first: Int
        let weights: [Float]
    }

    let taps: [Tap]

    init(inSize: Int, outSize: Int) {
        let scale = Double(inSize) / Double(outSize)
        let filterScale = max(scale, 1.0)
        let support = filterScale
        taps = (0..<outSize).map { i in
            let center = (Double(i) + 0.5) * scale
            let lo = max(Int(center - support + 0.5), 0)
            let hi = min(Int(center + support + 0.5), inSize)
            var weights = (lo..<hi).map { j in max(0, 1 - abs((Double(j) - center + 0.5) / filterScale)) }
            let total = weights.reduce(0, +)
            if total != 0 { weights = weights.map { $0 / total } }
            return Tap(first: lo, weights: weights.map(Float.init))
        }
    }
}

/// Center-crop square → pinned resize → rotate clockwise, producing the model's 224×224×3 float input (0–255).
enum ImagePreprocessor {
    static let validRotations = [0, 90, 180, 270]
    private static let stripRows = 256

    static func inputTensor(from image: CGImage, rotationDegreesClockwise: Int, size: Int) throws -> [Float] {
        guard validRotations.contains(rotationDegreesClockwise) else { throw CloudRecognizerError.preprocessingFailed }
        let s = min(image.width, image.height)
        let left = (image.width - s) / 2, top = (image.height - s) / 2
        let horizontal = Resampler(inSize: s, outSize: size)
        var rows = [Float](repeating: 0, count: s * size * 3)  // horizontally resized crop: s rows × size × 3
        let space = rgbColorSpace(of: image)
        var strip = [UInt8](repeating: 0, count: s * min(stripRows, s) * 4)
        // Decode the crop in strips so a 48 MP photo never needs a full-size RGBA copy.
        for y0 in stride(from: 0, to: s, by: stripRows) {
            let count = min(stripRows, s - y0)
            guard let part = image.cropping(to: CGRect(x: left, y: top + y0, width: s, height: count)) else {
                throw CloudRecognizerError.preprocessingFailed
            }
            try strip.withUnsafeMutableBytes { buffer in
                guard let context = CGContext(data: buffer.baseAddress, width: s, height: count, bitsPerComponent: 8,
                                              bytesPerRow: s * 4, space: space,
                                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
                    throw CloudRecognizerError.preprocessingFailed
                }
                context.draw(part, in: CGRect(x: 0, y: 0, width: s, height: count))
                let base = buffer.bindMemory(to: UInt8.self).baseAddress!
                for r in 0..<count {
                    resizeRow(base + r * s * 4, channels: (0, 1, 2), taps: horizontal, into: &rows, row: y0 + r, size: size)
                }
            }
        }
        return rotate(vertical(rows, inRows: s, size: size), size: size, clockwise: rotationDegreesClockwise)
    }

    /// Camera frames: 32BGRA pixel buffers, read in place.
    static func inputTensor(from pixelBuffer: CVPixelBuffer, rotationDegreesClockwise: Int, size: Int) throws -> [Float] {
        guard validRotations.contains(rotationDegreesClockwise),
              CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA else {
            throw CloudRecognizerError.preprocessingFailed
        }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer)?.assumingMemoryBound(to: UInt8.self) else {
            throw CloudRecognizerError.preprocessingFailed
        }
        let width = CVPixelBufferGetWidth(pixelBuffer), height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let s = min(width, height)
        let left = (width - s) / 2, top = (height - s) / 2
        let horizontal = Resampler(inSize: s, outSize: size)
        var rows = [Float](repeating: 0, count: s * size * 3)
        for r in 0..<s {
            resizeRow(base + (top + r) * bytesPerRow + left * 4, channels: (2, 1, 0), taps: horizontal,
                      into: &rows, row: r, size: size)
        }
        return rotate(vertical(rows, inRows: s, size: size), size: size, clockwise: rotationDegreesClockwise)
    }

    static func meanBrightness(_ tensor: [Float]) -> Float {
        guard !tensor.isEmpty else { return 0 }
        return Float(tensor.reduce(0.0) { $0 + Double($1) } / Double(tensor.count))
    }

    /// Horizontal pass for one 4-byte-per-pixel row of the crop.
    private static func resizeRow(_ src: UnsafePointer<UInt8>, channels: (r: Int, g: Int, b: Int), taps: Resampler,
                                  into rows: inout [Float], row: Int, size: Int) {
        let out = row * size * 3
        for (x, tap) in taps.taps.enumerated() {
            var r: Float = 0, g: Float = 0, b: Float = 0
            for (k, w) in tap.weights.enumerated() {
                let p = src + (tap.first + k) * 4
                r += w * Float(p[channels.r])
                g += w * Float(p[channels.g])
                b += w * Float(p[channels.b])
            }
            rows[out + x * 3] = r
            rows[out + x * 3 + 1] = g
            rows[out + x * 3 + 2] = b
        }
    }

    private static func vertical(_ rows: [Float], inRows: Int, size: Int) -> [Float] {
        let taps = Resampler(inSize: inRows, outSize: size)
        var out = [Float](repeating: 0, count: size * size * 3)
        for (y, tap) in taps.taps.enumerated() {
            for (k, w) in tap.weights.enumerated() {
                let src = (tap.first + k) * size * 3
                for i in 0..<(size * 3) { out[y * size * 3 + i] += w * rows[src + i] }
            }
        }
        return out
    }

    /// Rotates an HWC tensor clockwise by index remapping.
    private static func rotate(_ t: [Float], size n: Int, clockwise degrees: Int) -> [Float] {
        guard degrees != 0 else { return t }
        var out = [Float](repeating: 0, count: t.count)
        for i in 0..<n {
            for j in 0..<n {
                let (si, sj): (Int, Int)
                switch degrees {
                case 90: (si, sj) = (n - 1 - j, i)
                case 180: (si, sj) = (n - 1 - i, n - 1 - j)
                default: (si, sj) = (j, n - 1 - i)  // 270
                }
                for c in 0..<3 { out[(i * n + j) * 3 + c] = t[(si * n + sj) * 3 + c] }
            }
        }
        return out
    }

    private static func rgbColorSpace(of image: CGImage) -> CGColorSpace {
        if let space = image.colorSpace, space.model == .rgb { return space }
        return CGColorSpace(name: CGColorSpace.sRGB)!
    }
}
