import Accelerate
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

    let inSize: Int
    let outSize: Int
    let taps: [Tap]

    init(inSize: Int, outSize: Int) {
        self.inSize = inSize
        self.outSize = outSize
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

    /// Banded weight matrix, inSize × outSize, row-major: output i = Σ input j · m[j, i].
    var matrix: [Float] {
        var m = [Float](repeating: 0, count: inSize * outSize)
        for (i, tap) in taps.enumerated() {
            for (k, w) in tap.weights.enumerated() { m[(tap.first + k) * outSize + i] = w }
        }
        return m
    }

    /// The transpose: outSize × inSize, row-major.
    var transposedMatrix: [Float] {
        var m = [Float](repeating: 0, count: inSize * outSize)
        for (i, tap) in taps.enumerated() {
            for (k, w) in tap.weights.enumerated() { m[i * inSize + tap.first + k] = w }
        }
        return m
    }
}

/// Center-crop square → pinned resize → rotate clockwise, producing the model's 224×224×3 float input (0–255).
/// The resize runs as two banded matrix multiplies in Accelerate, so it is fast in Debug builds too.
enum ImagePreprocessor {
    static let validRotations = [0, 90, 180, 270]
    private static let stripRows = 256

    /// Fills `count` rows of the crop, starting at crop row `y0`, as three planar float channels (R, G, B),
    /// each `count × side`.
    private typealias StripReader = (_ y0: Int, _ count: Int, _ r: UnsafeMutablePointer<Float>,
                                     _ g: UnsafeMutablePointer<Float>, _ b: UnsafeMutablePointer<Float>) throws -> Void

    static func inputTensor(from image: CGImage, rotationDegreesClockwise: Int, size: Int) throws -> [Float] {
        guard validRotations.contains(rotationDegreesClockwise) else { throw CloudRecognizerError.preprocessingFailed }
        let s = min(image.width, image.height)
        let left = (image.width - s) / 2, top = (image.height - s) / 2
        var rgba = [UInt8](repeating: 0, count: s * min(stripRows, s) * 4)
        // Decode the crop in strips so a large photo never needs a full-size copy.
        return try resize(side: s, size: size, rotation: rotationDegreesClockwise) { y0, count, r, g, b in
            guard let part = image.cropping(to: CGRect(x: left, y: top + y0, width: s, height: count)) else {
                throw CloudRecognizerError.preprocessingFailed
            }
            try rgba.withUnsafeMutableBytes { buffer in
                buffer.initializeMemory(as: UInt8.self, repeating: 0)
                guard let context = makeRGBAContext(buffer.baseAddress, width: s, height: count, preferring: image.colorSpace) else {
                    throw CloudRecognizerError.preprocessingFailed
                }
                context.draw(part, in: CGRect(x: 0, y: 0, width: s, height: count))
                let base = buffer.bindMemory(to: UInt8.self).baseAddress!
                for row in 0..<count {
                    deinterleave(base + row * s * 4, offsets: (0, 1, 2), width: s,
                                 into: (r + row * s, g + row * s, b + row * s))
                }
            }
        }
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
        return try resize(side: s, size: size, rotation: rotationDegreesClockwise) { y0, count, r, g, b in
            for row in 0..<count {
                deinterleave(base + (top + y0 + row) * bytesPerRow + left * 4, offsets: (2, 1, 0), width: s,
                             into: (r + row * s, g + row * s, b + row * s))
            }
        }
    }

    static func meanBrightness(_ tensor: [Float]) -> Float {
        guard !tensor.isEmpty else { return 0 }
        var mean: Float = 0
        vDSP_meanv(tensor, 1, &mean, vDSP_Length(tensor.count))
        return mean
    }

    /// Horizontal pass strip by strip (H = rows × Wh), then the vertical pass (V = Wvᵀ × H), per channel.
    private static func resize(side s: Int, size: Int, rotation: Int, read: StripReader) throws -> [Float] {
        let resampler = Resampler(inSize: s, outSize: size)
        let wh = resampler.matrix, wvT = resampler.transposedMatrix
        let strip = min(stripRows, s)
        var red = [Float](repeating: 0, count: strip * s)
        var green = red, blue = red
        var horizontal = [[Float]](repeating: [Float](repeating: 0, count: s * size), count: 3)
        for y0 in stride(from: 0, to: s, by: strip) {
            let count = min(strip, s - y0)
            try red.withUnsafeMutableBufferPointer { r in
                try green.withUnsafeMutableBufferPointer { g in
                    try blue.withUnsafeMutableBufferPointer { b in
                        try read(y0, count, r.baseAddress!, g.baseAddress!, b.baseAddress!)
                    }
                }
            }
            for (c, plane) in [red, green, blue].enumerated() {
                horizontal[c].withUnsafeMutableBufferPointer { out in
                    vDSP_mmul(plane, 1, wh, 1, out.baseAddress! + y0 * size, 1,
                              vDSP_Length(count), vDSP_Length(size), vDSP_Length(s))
                }
            }
        }
        var channels = [[Float]](repeating: [Float](repeating: 0, count: size * size), count: 3)
        for c in 0..<3 {
            vDSP_mmul(wvT, 1, horizontal[c], 1, &channels[c], 1, vDSP_Length(size), vDSP_Length(size), vDSP_Length(s))
        }
        return interleave(channels, size: size, clockwise: rotation)
    }

    private static func deinterleave(_ src: UnsafePointer<UInt8>, offsets: (r: Int, g: Int, b: Int), width: Int,
                                     into planes: (UnsafeMutablePointer<Float>, UnsafeMutablePointer<Float>,
                                                   UnsafeMutablePointer<Float>)) {
        vDSP_vfltu8(src + offsets.r, 4, planes.0, 1, vDSP_Length(width))
        vDSP_vfltu8(src + offsets.g, 4, planes.1, 1, vDSP_Length(width))
        vDSP_vfltu8(src + offsets.b, 4, planes.2, 1, vDSP_Length(width))
    }

    /// Planar channels → HWC, rotated clockwise by index remapping.
    private static func interleave(_ channels: [[Float]], size n: Int, clockwise degrees: Int) -> [Float] {
        var out = [Float](repeating: 0, count: n * n * 3)
        out.withUnsafeMutableBufferPointer { dst in
            for c in 0..<3 {
                channels[c].withUnsafeBufferPointer { src in
                    for i in 0..<n {
                        for j in 0..<n {
                            let (si, sj): (Int, Int)
                            switch degrees {
                            case 90: (si, sj) = (n - 1 - j, i)
                            case 180: (si, sj) = (n - 1 - i, n - 1 - j)
                            case 270: (si, sj) = (j, n - 1 - i)
                            default: (si, sj) = (i, j)
                            }
                            dst[(i * n + j) * 3 + c] = src[si * n + sj]
                        }
                    }
                }
            }
        }
        return out
    }

    /// An 8-bit RGBA context, in the image's own RGB space when CoreGraphics allows it, else sRGB
    /// (extended-range and HDR spaces can't back an 8-bit context).
    private static func makeRGBAContext(_ data: UnsafeMutableRawPointer?, width: Int, height: Int,
                                        preferring space: CGColorSpace?) -> CGContext? {
        let info = CGImageAlphaInfo.noneSkipLast.rawValue
        if let space, space.model == .rgb, !CGColorSpaceUsesExtendedRange(space),
           let context = CGContext(data: data, width: width, height: height, bitsPerComponent: 8,
                                   bytesPerRow: width * 4, space: space, bitmapInfo: info) {
            return context
        }
        return CGContext(data: data, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                         space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: info)
    }
}
