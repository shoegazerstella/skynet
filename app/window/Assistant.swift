import AppKit
import ApplicationServices
import Observation

struct Message: Identifiable {
    enum Kind { case you, reply, choice, done, problem, note }
    let id = UUID()
    let kind: Kind
    let text: String
    var detail = ""
    var confidence: Int?
}

/// Turns the text of assist.py into what the window shows. It adds no rule of its own: when to ask and when to act
/// is decided by assist.py and hands_free.py, and an answer is always sent to them as if typed.
@Observable
final class Assistant {
    enum Phase: Equatable {
        case off, loading, downloading(Int), ready, working, handsFree
        case confirm(question: String, risky: Bool)      // a risky action needs the whole word "yes"
    }

    var phase = Phase.off
    var messages: [Message] = []
    var testMode = true
    var voice = true
    var talks = true
    var canControl = false
    var canRecord = false
    private var session: Session?
    private var partial = ""
    private var forgotten: Set<String> = []

    var running: Bool { phase != .off }
    var allowed: Bool { canControl && canRecord }

    // MARK: permissions
    func checkPermissions() {
        canControl = AXIsProcessTrusted()
        canRecord = CGPreflightScreenCaptureAccess()
    }

    func askControl() {
        forgetOldBuild("Accessibility")
        let option = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        _ = AXIsProcessTrustedWithOptions([option: true] as CFDictionary)
        open("Privacy_Accessibility")
    }

    func askRecord() {
        forgetOldBuild("ScreenCapture")
        CGRequestScreenCaptureAccess()
        open("Privacy_ScreenCapture")
    }

    /// macOS ties a permission to one exact build. After an update the switch in System Settings still looks on, but
    /// it belongs to the old build: this removes that entry, only for Skynet, so that macOS can ask again.
    /// Once per start: screen recording is seen only after reopening, so a second press would remove a new permission.
    private func forgetOldBuild(_ service: String) {
        guard let id = Bundle.main.bundleIdentifier, forgotten.insert(service).inserted else { return }
        let reset = Process()
        reset.executableURL = URL(fileURLWithPath: "/usr/bin/tccutil")
        reset.arguments = ["reset", service, id]
        reset.standardOutput = FileHandle.nullDevice
        reset.standardError = FileHandle.nullDevice
        do { try reset.run() } catch { return }
        reset.waitUntilExit()
    }

    func showInFinder() { NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL]) }

    /// Some permissions are seen only by a newly started app.
    func reopen() {
        let options = NSWorkspace.OpenConfiguration()
        options.createsNewApplicationInstance = true
        NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: options) { app, _ in
            guard app != nil else { return }
            DispatchQueue.main.async { NSApp.terminate(nil) }
        }
    }

    private func open(_ pane: String) {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)")!)
    }

    // MARK: actions
    func start() {
        guard session == nil else { return }
        var arguments: [String] = []
        if testMode { arguments.append("--dry-run") }
        if voice { arguments.append("--voice") }
        if voice && !talks { arguments.append("--quiet") }
        partial = ""
        guard let new = Session(runtime: .current, arguments: arguments) else { return add(.problem, "Could not start.") }
        do {
            try new.start(output: { [weak self] in self?.receive($0) }, ended: { [weak self] _ in self?.ended() })
            session = new
            phase = .loading
        } catch {
            add(.problem, "Could not start: \(error.localizedDescription)")
        }
    }

    func stop() { session?.stop() }
    func kill() { session?.kill() }

    func send(_ text: String) {
        let task = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !task.isEmpty, phase == .ready || phase == .handsFree else { return }
        add(.you, task)
        if phase == .ready { phase = .working }
        session?.send(task)
    }

    func answer(_ text: String) {
        guard case .confirm = phase else { return }
        phase = .working
        session?.send(text)
    }

    private func ended() {
        if !partial.isEmpty { line(partial) }
        partial = ""
        session = nil
        phase = .off
    }

    // MARK: reading the output
    func receive(_ text: String) {
        partial += text
        while let end = partial.firstIndex(of: "\n") {
            let one = String(partial[..<end])
            partial = String(partial[partial.index(after: end)...])
            line(one)
        }
        // A question has no newline at its end. Anything unknown stays in `partial` until its line is complete.
        let question = partial.trimmingCharacters(in: .whitespaces)
        if question.hasSuffix("(Enter to quit)") {
            phase = .ready
        } else if question.hasSuffix("[y/N]") {
            phase = .confirm(question: question.replacingOccurrences(of: " [y/N]", with: ""), risky: false)
        } else if question.hasSuffix("Type \"yes\" to click:") {
            phase = .confirm(question: "This may send, delete, buy or change something.", risky: true)
        } else {
            return
        }
        partial = ""
    }

    private func line(_ raw: String) {
        let text = raw.trimmingCharacters(in: .whitespaces)
        if text.isEmpty { return }
        if let m = text.wholeMatch(of: #/Download: (\d+)%/#) {
            let percent = Int(m.1) ?? 0
            phase = percent < 100 ? .downloading(percent) : .loading
        } else if let m = text.wholeMatch(of: #/Choice: "(.*)" \((.*)\), confidence (\d+)%.*/#) {
            add(.choice, String(m.1), detail: String(m.2), confidence: Int(m.3))
        } else if text.hasPrefix("Hands-free.") {
            phase = .handsFree
            add(.note, text)
        } else if let m = text.wholeMatch(of: #/Heard: "(.*)"(.*)/#) {
            add(m.2.isEmpty ? .you : .note, m.2.isEmpty ? String(m.1) : text)
        } else if text.hasPrefix("Done: ") {
            add(.done, String(text.dropFirst(6)))
        } else if text.hasPrefix("Skynet: ") {
            add(.reply, String(text.dropFirst(8)))
        } else if text.hasPrefix("ERROR: ") {
            add(.problem, String(text.dropFirst(7)))
        } else if text.hasPrefix("Stopped: ") {
            add(.problem, String(text.dropFirst(9)))
        } else {
            add(.note, text)
        }
    }

    func add(_ kind: Message.Kind, _ text: String, detail: String = "", confidence: Int? = nil) {
        messages.append(Message(kind: kind, text: text, detail: detail, confidence: confidence))
        if messages.count > 300 { messages.removeFirst(messages.count - 300) }
    }
}
