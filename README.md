# Cloud Recognizer

On-device cloud-type recognition: point the phone at the sky, get the cloud type
(Cumulus, Stratus, Cirrus, …) with a confidence score. One TensorFlow Lite (LiteRT)
model, no network access.

| Folder | What |
| --- | --- |
| [`ios/`](ios/) | Swift package (iOS 15+): `CloudRecognizer` API and `CloudRecognizerUI` camera screen, plus a demo app |
| [`android/`](android/) | Kotlin library (Android 8+): `cloudrecognizer` API and `cloudrecognizer-ui` Compose camera screen, plus a demo app |
| [`training/`](training/) | Python 3.12 pipeline that builds the model |
| [`model/`](model/) | The model, labels, runtime config, model card and evaluation |
| [`docs/`](docs/) | [`how-it-works.html`](docs/how-it-works.html): how it all works, from training photos to the app, in simple German |

## iOS

Add the repository in Xcode (File › Add Package Dependencies…), link
`CloudRecognizerUI` (or `CloudRecognizer` alone for your own UI), and set
`NSCameraUsageDescription` in Info.plist.

```swift
import CloudRecognizerUI
CloudCameraView()                                // SwiftUI; wrap in UIHostingController for UIKit

CloudCameraView { overlay in                     // your own card: fonts, colours, layout
    Text(overlay.title).font(.custom("Avenir Next", size: 24))
}
```

`overlay` is a `CloudCameraOverlay` (`.cloud`, `.maybe`, `.clearSky`, `.pointAtSky`, `.permissionNeeded`),
with localized `title` and `secondary` lines. Handle `.permissionNeeded` with a link to Settings.
`CloudCameraCard(overlay)` is the built-in card, for reuse inside yours.

```swift
import CloudRecognizer
let recognizer = try CloudRecognizer()           // load once, thread-safe
let result = try recognizer.classify(uiImage)    // .cloud, .uncertain, .clearSky or .notSky + top 3
```

For camera streams use `LiveRecognizer.camera(recognizer)` (max 5 fps, smoothed over ~1 s).
LiteRT 2.17.0 is vendored in `ios/Frameworks/` (simulator slice arm64 only).

```bash
xcodebuild test -scheme CloudRecognizer-Package -destination "platform=iOS Simulator,name=iPhone 17"
```

## Android

Get it from [JitPack](https://jitpack.io): add `maven { url = uri("https://jitpack.io") }`, then depend on
`com.github.r3econ.cloud-recognizer:cloudrecognizer-ui:<commit>` (or `:cloudrecognizer:` alone for your own UI).
For a local build, run `./gradlew publishToMavenLocal` in `android/` (JDK 17+) and use `ch.srf:cloudrecognizer-ui:0.1.0`.
The library declares the camera permission, as optional hardware, so Google Play doesn't filter the app.

```kotlin
CloudCameraScreen()                              // Compose; host it in a ComposeView for View-based apps

CloudCameraScreen { overlay ->                   // your own card: fonts, colours, layout
    Text(overlay.title(LocalContext.current), fontFamily = myFont)
}
```

`overlay` is a `CloudCameraOverlay` (`Cloud`, `Maybe`, `ClearSky`, `PointAtSky`, `PermissionNeeded`),
with localized `title(context)` and `secondary` lines. Handle `PermissionNeeded` with `openAppSettings(context)`.
`CloudCameraCard(overlay)` is the built-in card. Translate the cloud names by overriding the
`cloudrecognizer_cloud_<id>` strings in your app.

```kotlin
val recognizer = CloudRecognizer.create(context) // off the main thread; thread-safe; close() when done
val result = recognizer.classify(bitmap)         // CLOUD, UNCERTAIN, CLEAR_SKY or NOT_SKY + top 3
```

For camera streams use `LiveRecognizer.camera(recognizer)` with RGBA_8888 `CameraFrame`s (max 5 fps, smoothed over ~1 s).
LiteRT 1.4.2 is bundled, so it works without Google Play services. Versions are kept at or below SRF Meteo's
(Kotlin 2.2, Compose BOM 2025.04), so adding the library upgrades nothing there.

```bash
cd android
./gradlew testDebugUnitTest                      # JVM: decisions, smoothing, preprocessing vs Python
./gradlew connectedDebugAndroidTest              # device or emulator: the model vs Python
```

## Training

```bash
cd training
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
for step in download prepare train export evaluate fixtures card; do .venv/bin/python -m cloudrec $step || break; done
cd .. && scripts/sync_model.sh                   # copy model/ into iOS and Android; --check to verify
```

Extra labelled photos go in `training/data/raw/extra/<label id>/` (license recorded in `NOTICE`), then re-run from `prepare`.

## Licenses

Code: [MIT](LICENSE). Data, weights and LiteRT (Apache 2.0): [`NOTICE`](NOTICE). Sources, evaluation and known limits: [model card](model/MODEL_CARD.md).
