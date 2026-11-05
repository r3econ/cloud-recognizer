import Foundation

/// Reads the synced contract fixtures (model/fixtures) bundled with the test target.
enum Fixtures {
    struct Missing: Error, CustomStringConvertible {
        let name: String
        var description: String { "fixture not found: \(name)" }
    }

    /// `name` may be a relative path such as `tensors/cumulus.png`.
    static func url(_ name: String) throws -> URL {
        let path = name as NSString
        let directory = path.deletingLastPathComponent
        let file = path.lastPathComponent as NSString
        let subdirectory = directory.isEmpty ? "Fixtures" : "Fixtures/\(directory)"
        guard let url = Bundle.module.url(forResource: file.deletingPathExtension,
                                          withExtension: file.pathExtension,
                                          subdirectory: subdirectory) else {
            throw Missing(name: name)
        }
        return url
    }

    static func json<T: Decodable>(_ name: String, as type: T.Type) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(contentsOf: url(name)))
    }
}
