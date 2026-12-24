import Foundation

/// Where the assistant's Python code is: inside the app, or in the project folder for a `--dev` build.
struct Runtime {
    let python: URL
    let code: URL

    static let current: Runtime = {
        if let project = Bundle.main.object(forInfoDictionaryKey: "ProjectFolder") as? String {
            let folder = URL(fileURLWithPath: project)
            return Runtime(python: folder.appending(path: ".venv/bin/python"), code: folder.appending(path: "assistant"))
        }
        let inside = Bundle.main.resourceURL ?? Bundle.main.bundleURL
        return Runtime(python: inside.appending(path: "python/bin/python3"), code: inside.appending(path: "assistant"))
    }()
}

/// Runs assist.py in a pseudo-terminal, so it asks its questions exactly as it does in Terminal.
final class Session {
    private let process = Process()
    private let master: FileHandle
    private let slave: FileHandle

    init?(runtime: Runtime, arguments: [String]) {
        var m: Int32 = 0, s: Int32 = 0
        guard openpty(&m, &s, nil, nil, nil) == 0 else { return nil }
        _ = fcntl(m, F_SETFD, FD_CLOEXEC)            // the child must not keep our end open
        var mode = termios()
        if tcgetattr(s, &mode) == 0 {                // the window already shows what was typed
            mode.c_lflag &= ~tcflag_t(ECHO)
            tcsetattr(s, TCSANOW, &mode)
        }
        master = FileHandle(fileDescriptor: m, closeOnDealloc: true)
        slave = FileHandle(fileDescriptor: s, closeOnDealloc: true)
        process.executableURL = runtime.python
        process.arguments = ["-u", runtime.code.appending(path: "assist.py").path] + arguments
        process.currentDirectoryURL = runtime.code
        var env = ProcessInfo.processInfo.environment
        for name in env.keys where name.hasPrefix("PYTHON") || name.hasPrefix("DYLD_") { env[name] = nil }
        env["TERM"] = "dumb"
        env["PYTHONDONTWRITEBYTECODE"] = "1"         // a changed file inside the app would break its signature
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONWARNINGS"] = "ignore"
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        process.environment = env
        process.standardInput = slave
        process.standardOutput = slave
        process.standardError = slave
    }

    /// Both callbacks arrive on the main queue. `ended` comes after the last output.
    func start(output: @escaping (String) -> Void, ended: @escaping (Int32) -> Void) throws {
        try process.run()
        try? slave.close()
        let master = self.master, process = self.process
        Thread.detachNewThread {
            var pending = Data()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while true {
                // Not FileHandle.read(upToCount:), which waits until the whole buffer is full.
                let n = read(master.fileDescriptor, &buffer, buffer.count)
                if n < 0 && errno == EINTR { continue }
                if n <= 0 { break }
                pending.append(contentsOf: buffer[0..<n])
                // Wait for the rest when a character is cut in half.
                guard let text = String(data: pending, encoding: .utf8) ?? (pending.count > 8192
                    ? String(decoding: pending, as: UTF8.self) : nil) else { continue }
                pending.removeAll()
                DispatchQueue.main.async { output(text.replacingOccurrences(of: "\r", with: "")) }
            }
            process.waitUntilExit()
            DispatchQueue.main.async { ended(process.terminationStatus) }
        }
    }

    func send(_ line: String) {
        let clean = line.components(separatedBy: .controlCharacters).joined(separator: " ")
        try? master.write(contentsOf: Data((clean + "\n").utf8))
    }

    /// Like Ctrl-C, then harder if needed. Nothing is clicked after this.
    func stop() {
        guard process.isRunning else { return }
        process.interrupt()
        DispatchQueue.global().asyncAfter(deadline: .now() + 2) { [process] in
            if process.isRunning { process.terminate() }
        }
    }

    func kill() { if process.isRunning { process.terminate() } }
}
