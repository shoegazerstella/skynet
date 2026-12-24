// On-device speech to text with Apple's built-in models. Nothing is saved or sent anywhere.
//   listen --file audio.aiff [locale]    transcribe a file
//   listen --stream [locale]             listen until stdin closes; print "PART ..." while you speak and
//                                        "TEXT ..." for each phrase, after a short pause. The lines MUTE and
//                                        LISTEN on stdin stop and restart it, while Skynet itself is talking
//   listen --stream-file audio [locale]  the same, from a file (for tests)
import AVFoundation
import Speech

struct Failure: Error, CustomStringConvertible { let description: String }

func convert(_ buffer: AVAudioPCMBuffer, _ converter: AVAudioConverter) throws -> AVAudioPCMBuffer {
    let ratio = converter.outputFormat.sampleRate / converter.inputFormat.sampleRate
    let size = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 1024
    guard let out = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: size) else {
        throw Failure(description: "Could not create an audio buffer.")
    }
    var used = false
    var error: NSError?
    converter.convert(to: out, error: &error) { _, status in
        status.pointee = used ? .noDataNow : .haveData
        defer { used = true }
        return used ? nil : buffer
    }
    if let error { throw error }
    return out
}

/// Final pieces plus the latest draft: the dictation model may end without marking its text as final.
struct Transcript {
    private var done = "", draft = ""
    var text: String { done + draft }
    mutating func add(_ piece: String, final: Bool) {
        if final { done += piece; draft = "" } else { draft = piece }
    }
}

/// The newer transcriber when its language is installed, otherwise the dictation one. Never downloads.
func makeModule(_ id: String, live: (@Sendable (String) -> Void)? = nil) async throws
    -> (any SpeechModule, () async throws -> String) {
    func has(_ list: [Locale]) -> Locale? { list.first { $0.identifier(.bcp47) == id } }
    if let locale = has(await SpeechTranscriber.installedLocales) {
        let t = SpeechTranscriber(locale: locale, preset: live == nil ? .transcription : .progressiveTranscription)
        return (t, {
            var all = Transcript()
            for try await r in t.results {
                all.add(String(r.text.characters), final: r.isFinal)
                live?(all.text.split(whereSeparator: \.isWhitespace).joined(separator: " "))
            }
            return all.text
        })
    }
    if let locale = has(await DictationTranscriber.installedLocales) {
        let t = DictationTranscriber(locale: locale, preset: live == nil ? .shortDictation : .progressiveShortDictation)
        return (t, {
            var all = Transcript()
            for try await r in t.results {
                all.add(String(r.text.characters), final: r.isFinal)
                live?(all.text.split(whereSeparator: \.isWhitespace).joined(separator: " "))
            }
            return all.text
        })
    }
    throw Failure(description: "\(id) is not installed. Add it in System Settings > Keyboard > Dictation.")
}

@main struct Listen {
    static func main() async {
        do { try await run() } catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8))
            exit(1)
        }
    }

    static func run() async throws {
        var args = Array(CommandLine.arguments.dropFirst())
        let mode = args.isEmpty ? "" : args.removeFirst()
        guard mode == "--stream" || (["--file", "--stream-file"].contains(mode) && !args.isEmpty) else {
            throw Failure(description: "Usage: listen --stream [locale] | --file audio [locale] | --stream-file audio [locale]")
        }
        let file = mode == "--stream" ? nil : try AVAudioFile(forReading: URL(fileURLWithPath: args.removeFirst()))
        let locale = args.first ?? "en-US"
        if let file {
            let phrases = Phrases(locale: locale, format: file.processingFormat, whole: mode == "--file")
            while file.framePosition < file.length {
                let b = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 1024)!
                try file.read(into: b)
                phrases.add(b)
            }
            try await phrases.finish()
            return
        }
        guard await AVCaptureDevice.requestAccess(for: .audio) else {
            throw Failure(description: "Microphone not allowed. Turn it on in System Settings > Privacy & Security > "
                          + "Microphone for the app you run this from.")
        }
        _ = try await makeModule(locale)              // fail now, not at the first phrase
        let engine = AVAudioEngine()
        let source = engine.inputNode.outputFormat(forBus: 0)
        guard source.sampleRate > 0 else { throw Failure(description: "No microphone found.") }
        let phrases = Phrases(locale: locale, format: source, whole: false)
        engine.inputNode.installTap(onBus: 0, bufferSize: 1024, format: source) { b, _ in phrases.add(b) }
        try engine.start()
        say("READY")
        await Task.detached {
            while let line = readLine() {
                if line == "MUTE" { phrases.mute(true) } else if line == "LISTEN" { phrases.mute(false) }
            }
        }.value
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        exit(0)                                       // an unfinished phrase is dropped
    }
}

func say(_ line: String) {
    print(line)
    fflush(stdout)
}

/// One phrase. A dropped one prints nothing more.
final class Phrase: @unchecked Sendable {
    private let lock = NSLock()
    private var dropped = false
    func drop() { lock.withLock { dropped = true } }
    func write(_ line: String) { if !lock.withLock({ dropped }) { say(line) } }
}

/// Cuts the sound into phrases at each pause, and prints "TEXT ..." for every phrase, in order.
final class Phrases: @unchecked Sendable {
    private let locale: String, format: AVAudioFormat, whole: Bool
    private let queue = DispatchQueue(label: "phrases")
    private var floor: Float = -50                    // background level in dB, follows the room
    private var before: [AVAudioPCMBuffer] = []       // the last moments before the voice starts
    private var feed: AsyncStream<AVAudioPCMBuffer>.Continuation?
    private var phrase: Phrase?
    private var muted = false, wait = 0.0             // seconds still to skip: the echo of the last word
    private var voiced = 0.0, silent = 0.0, length = 0.0
    private var last: Task<Void, any Error>?

    init(locale: String, format: AVAudioFormat, whole: Bool) {
        (self.locale, self.format, self.whole) = (locale, format, whole)
    }

    func add(_ buffer: AVAudioPCMBuffer) {
        guard let copy = buffer.copy() as? AVAudioPCMBuffer else { return }
        nonisolated(unsafe) let b = copy
        queue.async { self.step(b) }
    }

    func mute(_ on: Bool) {
        queue.async {
            if on { if self.feed != nil { self.phrase?.drop(); self.end() }; self.before = [] } else { self.wait = 0.3 }
            self.muted = on
        }
    }

    func finish() async throws {
        let task = queue.sync { () -> Task<Void, any Error>? in end(); return last }
        try await task?.value
    }

    private func level(_ b: AVAudioPCMBuffer) -> Float {
        guard let data = b.floatChannelData?[0], b.frameLength > 0 else { return -100 }
        var sum: Float = 0
        for i in 0..<Int(b.frameLength) { sum += data[i * b.stride] * data[i * b.stride] }
        return 10 * log10(sum / Float(b.frameLength) + 1e-10)
    }

    private func step(_ b: AVAudioPCMBuffer) {
        if whole { if feed == nil { begin() }; feed?.yield(b); return }
        let seconds = Double(b.frameLength) / format.sampleRate, db = level(b)
        if muted { return }
        if wait > 0 { wait -= seconds; return }
        let loud = db > max(floor + 12, -50)
        floor = db < floor ? max(db, -75) : min(floor + Float(seconds) * (loud ? 1 : 6), -20)
        if feed == nil {
            before.append(b)
            voiced = loud ? voiced + seconds : 0
            if voiced > 0.08 { begin(); before.forEach { feed?.yield($0) }; before = [] }
            else if Double(before.count) * seconds > 0.4 { before.removeFirst() }
            return
        }
        feed?.yield(b)
        length += seconds
        silent = loud ? 0 : silent + seconds
        if silent > 0.7 || length > 12 { end() }
    }

    private func begin() {
        let (stream, feed) = AsyncStream<AVAudioPCMBuffer>.makeStream()
        self.feed = feed
        (silent, length) = (0, 0)
        let phrase = Phrase()
        self.phrase = phrase
        let previous = last, locale = self.locale, format = self.format, whole = self.whole
        last = Task {
            let live: (@Sendable (String) -> Void)? = whole ? nil : { @Sendable text in phrase.write("PART " + text) }
            let text = try await transcribe(stream, format, locale, live: live)
            _ = try? await previous?.value            // keep the order
            if whole { say(text) } else if !text.isEmpty { phrase.write("TEXT " + text) }
        }
    }

    private func end() {
        feed?.finish()
        (feed, voiced) = (nil, 0)
    }
}

func transcribe(_ sound: AsyncStream<AVAudioPCMBuffer>, _ source: AVAudioFormat, _ locale: String,
                live: (@Sendable (String) -> Void)? = nil) async throws -> String {
    let (module, text) = try await makeModule(locale, live: live)
    guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [module]),
          let converter = AVAudioConverter(from: source, to: format) else {
        throw Failure(description: "The speech model is not ready.")
    }
    let analyzer = SpeechAnalyzer(modules: [module])
    let (input, feed) = AsyncStream<AnalyzerInput>.makeStream()
    let result = Task { try await text() }
    try await analyzer.start(inputSequence: input)
    for await b in sound { feed.yield(AnalyzerInput(buffer: try convert(b, converter))) }
    feed.finish()
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    return try await result.value.split(whereSeparator: \.isWhitespace).joined(separator: " ")
}
