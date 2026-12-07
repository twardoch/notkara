// Apple Foundation Models bridge for Notkara (crate notkara-llm).
//
// Compiled by build.rs into a static library with a low deployment target; everything that
// touches FoundationModels is behind `#available`, and the framework is weak-linked, so the app
// still launches on macOS versions without it. The C entry points below are declared in
// src/apple.rs. Strings returned to Rust are malloc'd (strdup) and must be freed with
// `nk_fm_free`.

import Foundation

#if canImport(FoundationModels)
@_weakLinked import FoundationModels
#endif

/// Model availability: 0 available, 1 device not eligible, 2 Apple Intelligence not enabled,
/// 3 model not ready (still downloading), 4 unavailable for another reason, 5 OS too old or SDK
/// without FoundationModels.
@_cdecl("nk_fm_availability")
public func nk_fm_availability() -> Int32 {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        switch SystemLanguageModel.default.availability {
        case .available:
            return 0
        case .unavailable(let reason):
            switch reason {
            case .deviceNotEligible: return 1
            case .appleIntelligenceNotEnabled: return 2
            case .modelNotReady: return 3
            @unknown default: return 4
            }
        }
    }
    #endif
    return 5
}

/// The model's context window in tokens (4096 on systems that do not report it, -1 if unavailable).
@_cdecl("nk_fm_context_size")
public func nk_fm_context_size() -> Int64 {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        return Int64(SystemLanguageModel.default.contextSize)
    }
    #endif
    return -1
}

/// 1 if the model supports the language with this BCP-47 / ISO 639-1 code, 0 if not, -1 unknown.
@_cdecl("nk_fm_supports_language")
public func nk_fm_supports_language(_ code: UnsafePointer<CChar>) -> Int32 {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        let wanted = String(cString: code).lowercased()
        let langs = SystemLanguageModel.default.supportedLanguages
        for lang in langs {
            if let id = lang.languageCode?.identifier.lowercased(), id == wanted {
                return 1
            }
        }
        return 0
    }
    #endif
    return -1
}

/// Result slot shared between the waiting thread and the task (guarded by the semaphore).
private final class ResultBox<T>: @unchecked Sendable {
    var result: Result<T, Error>?
}

/// Runs an async closure to completion from a plain (non-Swift-concurrency) thread, polling the
/// optional cancel flag (a Rust `AtomicBool`) and cancelling the task when it is raised.
private func blockingRun<T: Sendable>(
    cancel: UnsafePointer<UInt8>?,
    _ body: @escaping @Sendable () async throws -> T
) -> Result<T, Error> {
    let box = ResultBox<T>()
    let done = DispatchSemaphore(value: 0)
    let task = Task.detached {
        do { box.result = .success(try await body()) } catch { box.result = .failure(error) }
        done.signal()
    }
    while done.wait(timeout: .now() + .milliseconds(100)) == .timedOut {
        if let cancel, cancel.pointee != 0 { task.cancel() }
    }
    return box.result ?? .failure(CancellationError())
}

/// Token count of `text` as the model sees it, or -1 when the OS cannot count tokens (< 26.4).
@_cdecl("nk_fm_token_count")
public func nk_fm_token_count(_ text: UnsafePointer<CChar>) -> Int64 {
    #if canImport(FoundationModels)
    if #available(macOS 26.4, *) {
        let s = String(cString: text)
        let r = blockingRun(cancel: nil) { try await SystemLanguageModel.default.tokenCount(for: s) }
        if case .success(let n) = r { return Int64(n) }
    }
    #endif
    return -1
}

/// Generates a response (`temperature < 0`: greedy decoding). Returns a malloc'd UTF-8 string:
/// the response when `*status == 0`,
/// otherwise an error message (`*status`: 1 error, 2 cancelled, 3 context window exceeded,
/// 4 unsupported language, 5 guardrail, 6 unavailable).
@_cdecl("nk_fm_generate")
public func nk_fm_generate(
    _ instructions: UnsafePointer<CChar>,
    _ prompt: UnsafePointer<CChar>,
    _ temperature: Double,
    _ maxTokens: Int64,
    _ cancel: UnsafePointer<UInt8>?,
    _ status: UnsafeMutablePointer<Int32>
) -> UnsafeMutablePointer<CChar>? {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        let instr = String(cString: instructions)
        let text = String(cString: prompt)
        let r = blockingRun(cancel: cancel) { () async throws -> String in
            // Transcripts can contain anything people say; the permissive guardrails are meant
            // for transforming user-provided content like this.
            let model = SystemLanguageModel(useCase: .general, guardrails: .permissiveContentTransformations)
            let session = LanguageModelSession(model: model, instructions: instr)
            // A negative temperature asks for greedy (deterministic) decoding.
            var options = temperature < 0 ? GenerationOptions() : GenerationOptions(temperature: temperature)
            if temperature < 0 { options.sampling = .greedy }
            if maxTokens > 0 { options.maximumResponseTokens = Int(maxTokens) }
            let response = try await session.respond(to: text, options: options)
            return response.content
        }
        switch r {
        case .success(let s):
            status.pointee = 0
            return strdup(s)
        case .failure(let error):
            status.pointee = classify(error)
            return strdup(String(describing: error))
        }
    }
    #endif
    status.pointee = 6
    return strdup("Apple Foundation Models are not available on this system")
}

#if canImport(FoundationModels)
@available(macOS 26.0, *)
private func classify(_ error: Error) -> Int32 {
    if error is CancellationError { return 2 }
    if let e = error as? LanguageModelSession.GenerationError {
        switch e {
        case .exceededContextWindowSize: return 3
        case .unsupportedLanguageOrLocale: return 4
        case .guardrailViolation, .refusal: return 5
        case .assetsUnavailable: return 6
        default: return 1
        }
    }
    let text = String(describing: error)
    if text.contains("contextSize") || text.contains("ContextWindow") { return 3 }
    if text.contains("unsupportedLanguage") { return 4 }
    return 1
}
#else
private func classify(_ error: Error) -> Int32 { error is CancellationError ? 2 : 1 }
#endif

/// Frees a string returned by this bridge.
@_cdecl("nk_fm_free")
public func nk_fm_free(_ ptr: UnsafeMutablePointer<CChar>?) {
    free(ptr)
}
