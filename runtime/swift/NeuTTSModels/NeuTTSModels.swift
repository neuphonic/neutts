import CryptoKit
import Foundation

/// NeuTTS Mini 1's model files on this device, downloaded once and checked.
///
///     let models = NeuTTSModels(source: URL(string: "https://example.com/neutts-mini-1/")!)
///     if !models.isReady { try await models.downloadModel() }
///     // open models.backbone and models.decoder with neutts_model_open, and speak
///     try await models.downloadNeuralEngine()   // used from the next neutts_model_open on
///
/// The source is a folder on a server, as scripts/get_models.sh fills it, with its SHA256SUMS. `NeuTTSModels.huggingFace()`
/// is the model's own repo, which needs a Hugging Face token. Take that token from the person using the app. Never build
/// your own into an app: anyone can read it there.
public struct NeuTTSModels: Sendable {
    public let source: URL
    public let folder: URL
    private let token: String?

    /// - Parameters:
    ///   - folder: where the files go; by default `NeuTTS-Mini-1` in Application Support, left out of backups.
    public init(source: URL, token: String? = nil, folder: URL? = nil) {
        self.source = source.absoluteString.hasSuffix("/") ? source : source.appendingPathComponent("", isDirectory: true)
        self.token = token
        self.folder = folder ?? URL.applicationSupportDirectory.appendingPathComponent("NeuTTS-Mini-1", isDirectory: true)
    }

    /// The commit of neuphonic/neutts-mini-1 that this release downloads; any other repo downloads its main branch.
    static let release = "0d00c58515ae2063ef41a9781a64005a0bab6ed0"

    /// - Parameters:
    ///   - revision: a branch, tag or commit of the repo, such as "main" for the newest files; by default this release's.
    public static func huggingFace(_ repo: String = "neuphonic/neutts-mini-1", revision: String? = nil) -> URL {
        let revision = revision ?? (repo == "neuphonic/neutts-mini-1" ? release : "main")
        return URL(string: "https://huggingface.co/\(repo)/resolve/\(revision)/")!
    }

    public var backbone: URL { folder.appendingPathComponent("neutts-backbone-q8_0.gguf") }
    public var decoder: URL { folder.appendingPathComponent("neutts-decoder-q8_0.gguf") }
    /// What neutts_voice_create needs to make a voice from a recording, once downloadVoiceEncoder() has it.
    public var voiceEncoder: URL { folder.appendingPathComponent("neutts-voice-encoder-q8_0.gguf") }

    /// Whether the two files that speak are here. Files only appear under their names once they are complete and checked.
    public var isReady: Bool { [backbone, decoder].allSatisfy { FileManager.default.fileExists(atPath: $0.path) } }

    /// The two files that speak, about 80 MB. Files already here are kept.
    public func downloadModel(progress: (@Sendable (Double) -> Void)? = nil) async throws {
        _ = try await model(needing: nil, progress: progress)
    }

    /// The release's list, with the two files that speak here, from that release.
    private func model(needing needed: String?, progress: (@Sendable (Double) -> Void)?) async throws -> [String: String] {
        let sums = try await release(needing: needed)
        if isReady { return sums }
        // Not needed to speak: Hugging Face counts downloads by it.
        let config = folder.appendingPathComponent("config.json")
        if let sum = sums["config.json"], !FileManager.default.fileExists(atPath: config.path) {
            try? await install("config.json", sum, at: config) { _ in }
        }
        let names = [backbone.lastPathComponent, decoder.lastPathComponent]
        for (i, name) in names.enumerated() {
            guard let sum = sums[name] else { throw NeuTTSModelsError.missing(name) }
            let target = folder.appendingPathComponent(name)
            if !FileManager.default.fileExists(atPath: target.path) {
                try await install(name, sum, at: target) { progress?((Double(i) + $0) / Double(names.count)) }
            }
            progress?(Double(i + 1) / Double(names.count))
        }
        return sums
    }

    /// The release's list of files (its SHA256SUMS), kept here: every file comes from the release it names. Fetched
    /// again when it is missing (an app closed during a download) or doesn't name `needed`; the files that speak, if
    /// here, are then checked against it and fetched again if they differ.
    private func release(needing needed: String?) async throws -> [String: String] {
        let names = [backbone.lastPathComponent, decoder.lastPathComponent]
        if let text = try? String(contentsOf: list(), encoding: .utf8), let sums = try? Self.parse(text),
           names.allSatisfy({ sums[$0] != nil }), needed.map({ sums[$0] != nil }) ?? true {
            return sums
        }
        try prepareFolder()
        let fresh = try await fetch("SHA256SUMS") { _ in }
        defer { try? FileManager.default.removeItem(at: fresh) }
        let sums = try Self.parse(String(contentsOf: fresh, encoding: .utf8))
        for name in names {
            let file = folder.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: file.path), try Self.sha256(file) != sums[name] {
                try FileManager.default.removeItem(at: file)
            }
        }
        try? FileManager.default.removeItem(at: list())
        try FileManager.default.moveItem(at: fresh, to: list())
        return sums
    }

    /// The Neural Engine's models, about 120 MB, on devices that use them; nothing to do on the others. The next
    /// neutts_model_open finds them beside the model.
    public func downloadNeuralEngine() async throws {
        guard isReady, Self.usesNeuralEngine else { return }
        let sums = try await release(needing: nil)
        guard isReady else { return }   // the files that speak were of another release: downloadModel() first
        var models: [String: [String]] = [:]   // each .mlmodelc folder's files
        for path in sums.keys {
            if let top = path.split(separator: "/").first, top.hasSuffix(".mlmodelc") { models[String(top), default: []].append(path) }
        }
        if #unavailable(iOS 18, macOS 15) { models = models.filter { !$0.key.contains(".prefill") } }
        // a folder moves to its place when it is complete: the engine never sees half a model
        let staging = folder.appendingPathComponent(".incomplete", isDirectory: true)
        for (model, files) in models.sorted(by: { $0.key < $1.key }) {
            let target = folder.appendingPathComponent(model, isDirectory: true)
            if FileManager.default.fileExists(atPath: target.path) { continue }
            for path in files.sorted() {
                let file = staging.appendingPathComponent(path)
                if FileManager.default.fileExists(atPath: file.path) { continue }
                try await install(path, sums[path]!, at: file) { _ in }
            }
            try FileManager.default.moveItem(at: staging.appendingPathComponent(model, isDirectory: true), to: target)
        }
        try? FileManager.default.removeItem(at: staging)
    }

    /// The voice encoder, about 50 MB: only for an app that makes new voices.
    public func downloadVoiceEncoder(progress: (@Sendable (Double) -> Void)? = nil) async throws {
        if FileManager.default.fileExists(atPath: voiceEncoder.path) { return }
        let name = voiceEncoder.lastPathComponent
        guard let sum = try await model(needing: name, progress: nil)[name] else { throw NeuTTSModelsError.missing(name) }
        try await install(name, sum, at: voiceEncoder) { progress?($0) }
    }

    /// The dictionary Japanese text needs, about 107 MB: only for an app that speaks Japanese. An open model finds it
    /// beside its files as soon as it is here.
    public func downloadJapanese(progress: (@Sendable (Double) -> Void)? = nil) async throws {
        let target = folder.appendingPathComponent("japanese", isDirectory: true)
        if FileManager.default.fileExists(atPath: target.path) { return }
        let sums = try await model(needing: "japanese/sys.dic", progress: nil).filter { $0.key.hasPrefix("japanese/") }
        guard sums.keys.contains("japanese/sys.dic") else { throw NeuTTSModelsError.missing("japanese/sys.dic") }
        let staging = folder.appendingPathComponent(".incomplete", isDirectory: true)
        for (path, sum) in sums.sorted(by: { $0.key < $1.key }) {
            let file = staging.appendingPathComponent(path)
            if FileManager.default.fileExists(atPath: file.path) { continue }
            let whole = path.hasSuffix("sys.dic")   // the others are small
            try await install(path, sum, at: file) { if whole { progress?($0) } }
        }
        try FileManager.default.moveItem(at: staging.appendingPathComponent("japanese", isDirectory: true), to: target)
    }

    /// Delete everything, for example before downloading a newer release.
    public func remove() throws {
        if FileManager.default.fileExists(atPath: folder.path) { try FileManager.default.removeItem(at: folder) }
    }

    /// Whether this device runs part of the model on the Neural Engine (neutts.h says which do).
    public static var usesNeuralEngine: Bool {
        #if targetEnvironment(simulator)
        return false
        #else
        guard #available(iOS 17, macOS 14, *) else { return false }
        var has: Int32 = 0
        var size = MemoryLayout<Int32>.size
        return sysctlbyname("hw.optional.arm.FEAT_I8MM", &has, &size, nil, 0) == 0 && has != 0
        #endif
    }

    private func list() -> URL { folder.appendingPathComponent("SHA256SUMS") }

    private func prepareFolder() throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var folder = folder, values = URLResourceValues()
        values.isExcludedFromBackup = true
        try folder.setResourceValues(values)
    }

    private func install(_ path: String, _ sum: String, at target: URL, progress: @escaping @Sendable (Double) -> Void) async throws {
        let file = try await fetch(path, progress: progress)
        defer { try? FileManager.default.removeItem(at: file) }
        guard try Self.sha256(file) == sum else { throw NeuTTSModelsError.damaged(path) }
        try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: file, to: target)
    }

    private func fetch(_ path: String, progress: @escaping @Sendable (Double) -> Void) async throws -> URL {
        var request = URLRequest(url: source.appendingPathComponent(path))
        if let token { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        let (file, response) = try await URLSession.shared.download(for: request, delegate: Transfer(progress))
        let status = (response as? HTTPURLResponse)?.statusCode ?? 200
        if status != 200 { try? FileManager.default.removeItem(at: file) }
        switch status {
        case 200: return file
        case 401: throw NeuTTSModelsError.tokenNeeded
        case 403: throw NeuTTSModelsError.termsNotAccepted
        case 404: throw NeuTTSModelsError.missing(path)
        default: throw NeuTTSModelsError.server(status)
        }
    }

    private static func parse(_ text: String) throws -> [String: String] {
        var sums: [String: String] = [:]
        for line in text.split(whereSeparator: \.isNewline) {
            let parts = line.split(separator: " ", maxSplits: 1)
            guard parts.count == 2, parts[0].count == 64 else { throw NeuTTSModelsError.missing("SHA256SUMS") }
            var path = parts[1].drop { $0 == " " || $0 == "*" }
            if path.hasPrefix("./") { path = path.dropFirst(2) }
            guard !path.hasPrefix("/"), !path.split(separator: "/").contains("..") else { throw NeuTTSModelsError.missing("SHA256SUMS") }
            sums[String(path)] = String(parts[0])
        }
        return sums
    }

    private static func sha256(_ file: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var hash = SHA256()
        while let data = try handle.read(upToCount: 1 << 20), !data.isEmpty { hash.update(data: data) }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

public enum NeuTTSModelsError: LocalizedError, Equatable {
    case tokenNeeded, termsNotAccepted, missing(String), damaged(String), server(Int)

    public var errorDescription: String? {
        switch self {
        case .tokenNeeded: return "The download needs a valid Hugging Face token."
        case .termsNotAccepted: return "Accept the model's terms on its Hugging Face page, with the same account as the token."
        case .missing(let path): return "The server has no usable \(path)."
        case .damaged(let path): return "\(path) was damaged on the way. Try again."
        case .server(let status): return "The server answered with HTTP \(status)."
        }
    }
}

/// One download: its progress, and a token that stays with the host it was meant for.
private final class Transfer: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let progress: @Sendable (Double) -> Void
    private var observation: NSKeyValueObservation?

    init(_ progress: @escaping @Sendable (Double) -> Void) { self.progress = progress }

    func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
        let progress = progress
        observation = task.progress.observe(\.fractionCompleted) { value, _ in progress(value.fractionCompleted) }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest) async -> URLRequest? {
        var request = request
        if request.url?.host != task.originalRequest?.url?.host || request.url?.scheme != task.originalRequest?.url?.scheme {
            request.setValue(nil, forHTTPHeaderField: "Authorization")
        }
        return request
    }
}
