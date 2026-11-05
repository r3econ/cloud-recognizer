# Cloud Recognizer

An on-device cloud-type recognizer for mobile apps. Point the phone at the sky
and get the cloud type (Cumulus, Stratus, Cirrus, …) with a confidence score.
It ships as a Swift package for iOS and a library for Android, both running the
same TensorFlow Lite (LiteRT) model with no network access.

See the [design](docs/superpowers/specs/2026-10-29-cloud-recognizer-design.md)
for intent, scope and decisions.

## iOS

Swift package, iOS 15+. Add the repository URL in Xcode (File › Add Package Dependencies…) and link one of:

- **`CloudRecognizerUI`**: the drop-in camera screen, which also brings in `CloudRecognizer`.
- **`CloudRecognizer`**: the recognition API only, for apps that build their own UI.

Your app must declare why it uses the camera, in Info.plist:

```xml
<key>NSCameraUsageDescription</key>
<string>Used to recognize the clouds you point the camera at.</string>
```

**SwiftUI**

```swift
import CloudRecognizerUI

CloudCameraView()
```

**UIKit**

```swift
import CloudRecognizerUI
import SwiftUI

let controller = UIHostingController(rootView: CloudCameraView())
```

**Recognition API**

```swift
import CloudRecognizer

let recognizer = try CloudRecognizer()          // load once, reuse; safe across threads
let result = try recognizer.classify(uiImage)   // or classify(cgImage, rotationDegreesClockwise:)
switch result.state {
case .cloud:     print(result.predictions)      // top 3, e.g. Cumulus 0.87 (confidence, not accuracy)
case .uncertain: print(result.predictions)      // sky, but unsure: best guesses ("Maybe Stratus · 28%")
case .clearSky:  print("Clear sky")
case .notSky:    print("Point at the sky")       // not sky, or too dark
}
```

For camera streams, `LiveRecognizer.camera(recognizer)` takes `CameraFrame`s (32BGRA pixel buffer plus
rotation). It skips frames while busy, caps at 5 frames per second, and smooths over about one second.

Everything runs on the device; the package makes no network requests. The bundled
`ModelFiles/NOTICE` and `ModelFiles/MODEL_CARD.md` carry the data attributions and model details.

**Runtime:** the package links Google's LiteRT (TensorFlow Lite) C library 2.17.0, which has no official
Swift package. It is vendored in [`ios/Frameworks/TensorFlowLiteC.xcframework`](ios/Frameworks/), repackaged
from Google's official CocoaPods release as a static-library xcframework. The simulator slice is arm64 only,
so Intel Macs can't run the simulator.

**Demo app:** [`ios/Demo/CloudRecognizerDemo.xcodeproj`](ios/Demo/CloudRecognizerDemo.xcodeproj) shows the
screen with a debug caption giving the model version and per-frame inference time.

**Tests:**

```bash
xcodebuild test -scheme CloudRecognizer-Package -destination "platform=iOS Simulator,name=iPhone 17"
```

## Training

The model, its label list, runtime settings and the cross-platform test fixtures
live in [`model/`](model/). They are produced by the Python package in
[`training/`](training/) (Python 3.12):

```bash
cd training
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
.venv/bin/python -m cloudrec download     # CCSN, IMGW sample, Open Images negatives (~2.3 GB)
.venv/bin/python -m cloudrec prepare      # normalize + duplicate-aware train/val/test split
.venv/bin/python -m cloudrec train        # fine-tune MobileNetV3Large (CPU: ~30 min)
.venv/bin/python -m cloudrec export       # → model/cloud_classifier.tflite + labels.json
.venv/bin/python -m cloudrec evaluate     # pick minConfidence on val, report on test → model/eval/
.venv/bin/python -m cloudrec globe-eval   # check on NASA GLOBE phone photos
.venv/bin/python -m cloudrec fixtures     # parity fixtures for iOS and Android
.venv/bin/python -m cloudrec card         # model/MODEL_CARD.md
cd .. && scripts/sync_model.sh            # copy model/ into the iOS and Android packages
```

`scripts/sync_model.sh --check` fails when the packages' copies are out of date.

**Adding data:** put labelled photos in `training/data/raw/extra/<label id>/`
(for example `extra/cumulus/`), record their license in [`NOTICE`](NOTICE), and
re-run from `prepare`. Label ids are listed in `model/labels.json`.

## Licenses

Training data and pretrained-weight attributions are in [`NOTICE`](NOTICE); the
[model card](model/MODEL_CARD.md) lists sources, counts, evaluation results and
known limits.
