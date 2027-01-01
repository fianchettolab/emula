import CoreML
import XCTest
@testable import Emula

/// `maia3Commit` against the export's manifest and the model's Core ML metadata, so the
/// code and the model it runs come from the same Maia-3.
final class UpstreamTests: XCTestCase {
    func testManifest() throws {
        let url = Repo.export.appendingPathComponent("manifest.json")
        let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        XCTAssertEqual(manifest?["maia3_commit"] as? String, maia3Commit)
    }

    /// The fixtures must come from the model in the manifest: run generate_fixtures.py after an export.
    func testFixturesComeFromTheManifestsModel() throws {
        struct Manifest: Decodable {
            struct Model: Decodable { let artifacts: [Artifact] }
            struct Artifact: Decodable {
                let file: String
                let content_sha256: String?
            }
            let models: [String: Model]
        }
        let url = Repo.export.appendingPathComponent("manifest.json")
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
        let meta = Fixture.shipped.meta
        let artifact = manifest.models["maia3-23m"]?.artifacts.first { $0.file == meta.model }
        XCTAssertEqual(try XCTUnwrap(artifact).content_sha256, meta.contentSHA256)
    }

    func testModel() async throws {
        let compiled = try await MLModel.compileModel(at: Repo.model())
        defer { try? FileManager.default.removeItem(at: compiled) }
        let metadata = try MLModel(contentsOf: compiled).modelDescription.metadata
        let defined = metadata[.creatorDefinedKey] as? [String: String]
        XCTAssertEqual(defined?["maia3_commit"], maia3Commit)
    }
}
