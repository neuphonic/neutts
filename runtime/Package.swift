// swift-tools-version:5.9
// NeuTTS for iPhone and Mac apps: the C API (module NeuTTS) and the model download (module NeuTTSModels). Build the
// library first (scripts/build_apple.sh), then add this folder to Xcode as a local package. swift/README.md has the
// steps.
import PackageDescription

let package = Package(
    name: "NeuTTS",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "NeuTTS", targets: ["NeuTTSModels", "NeuTTS"])],
    targets: [
        .binaryTarget(name: "NeuTTS", path: "dist/apple/NeuTTS.xcframework"),
        .target(name: "NeuTTSModels", path: "swift/NeuTTSModels"),
    ]
)
