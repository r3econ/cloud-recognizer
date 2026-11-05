@testable import CloudRecognizer
import Foundation
import Testing

@Test func bundledLabelsAreKnown() throws {
    let ids = try ModelLabels.bundled().labels
    #expect(ids.contains("clear_sky") && ids.contains("not_sky"))
    for id in ids where id != "clear_sky" && id != "not_sky" {
        #expect(CloudType(rawValue: id) != nil, "\(id)")
    }
}

@Test func bundledConfigDecodes() throws {
    let config = try RecognizerConfig.bundled()
    #expect(config.inputSize == 224 && config.topK == 3 && config.smoothingWindowSeconds == 1.0)
}

@Test func cloudNamesAreLatin() {
    #expect(CloudType.allCases.count == 11)
    #expect(CloudType.cumulus.localizedName == "Cumulus")
    #expect(CloudType.cirrocumulus.localizedName == "Cirrocumulus")
    #expect(CloudType.contrail.localizedName == "Contrail")
}

@Test func modelCardAndNoticeAreBundled() throws {
    for name in ["MODEL_CARD", "NOTICE"] {
        let ext = name == "NOTICE" ? nil : "md"
        #expect(Bundle.cloudRecognizer.url(forResource: name, withExtension: ext, subdirectory: "ModelFiles") != nil, "\(name)")
    }
}
