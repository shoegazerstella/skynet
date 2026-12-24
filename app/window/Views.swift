import Combine
import SwiftUI

struct MainView: View {
    @Bindable var assistant: Assistant
    @State private var draft = ""
    @FocusState private var typing: Bool
    private let clock = Timer.publish(every: 1.5, on: .main, in: .common).autoconnect()

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            if !assistant.allowed { PermissionCard(assistant: assistant).padding([.horizontal, .top], 16) }
            if assistant.messages.isEmpty { Welcome(assistant: assistant) } else { transcript }
            footer
        }
        .frame(minWidth: 380, idealWidth: 420, minHeight: 440, idealHeight: 580)
        .onReceive(clock) { _ in if !assistant.allowed { assistant.checkPermissions() } }
        .onChange(of: assistant.phase) { typing = true; draft = "" }
    }

    // MARK: header
    private var header: some View {
        HStack(spacing: 10) {
            StatusDot(phase: assistant.phase)
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.headline)
                Text(subtitle).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer()
            if assistant.running {
                Button("Stop", systemImage: "stop.fill") { assistant.stop() }
                    .keyboardShortcut(".", modifiers: .command)
                    .help("Stop at once (⌘.)")
            } else {
                Button("Start", systemImage: "play.fill") { assistant.start() }
                    .buttonStyle(.borderedProminent)
                    .disabled(!assistant.allowed)
            }
        }
        .controlSize(.large)
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    private var title: String {
        switch assistant.phase {
        case .off: "Skynet is off"
        case .loading: "Loading the model…"
        case .downloading(let percent): "Downloading the model, \(percent)%"
        case .ready: "Ready"
        case .working: "Looking at the window…"
        case .confirm: "Waiting for you"
        case .handsFree: "Hands-free"
        }
    }

    private var subtitle: String {
        switch assistant.phase {
        case .off: "Everything runs on this Mac"
        case .loading: "A few seconds"
        case .downloading: "Only the first time"
        default: assistant.testMode ? "Test mode: it never clicks" : "Real clicks are on"
        }
    }

    // MARK: messages
    private var transcript: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 10) {
                    ForEach(assistant.messages) { MessageRow(message: $0).id($0.id) }
                }
                .padding(16)
            }
            .onChange(of: assistant.messages.last?.id) { _, last in
                withAnimation(.easeOut(duration: 0.2)) { proxy.scrollTo(last, anchor: .bottom) }
            }
        }
    }

    // MARK: footer
    @ViewBuilder private var footer: some View {
        VStack(spacing: 12) {
            switch assistant.phase {
            case .off: options
            case .downloading(let percent): ProgressView(value: Double(percent), total: 100)
            case .loading: ProgressView().progressViewStyle(.linear)
            case .confirm(let question, let risky): ConfirmCard(question: question, risky: risky, answer: assistant.answer)
            case .ready, .working, .handsFree: taskField
            }
        }
        .padding(16)
    }

    private var options: some View {
        VStack(alignment: .leading, spacing: 12) {
            Picker("Give tasks by", selection: $assistant.voice) {
                Label("Typing", systemImage: "keyboard").tag(false)
                Label("Voice", systemImage: "mic").tag(true)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            Text(assistant.voice ? "Keeps listening, in English, and acts without asking unless it is unsure or it looks risky. Move the mouse to take over."
                                 : "Asks you before every action.")
                .font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if assistant.voice {
                Toggle(isOn: $assistant.talks) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Spoken questions")
                        Text("Asks aloud when it does not understand").font(.caption).foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .toggleStyle(.switch)
            }
            Toggle(isOn: $assistant.testMode) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Test mode")
                    Text("Shows its choice, never clicks").font(.caption).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .toggleStyle(.switch)
        }
    }

    private var taskField: some View {
        HStack(spacing: 8) {
            TextField("What should I click?", text: $draft)
                .textFieldStyle(.plain)
                .focused($typing)
                .onSubmit(send)
                .disabled(assistant.phase == .working)
            Button("Send", systemImage: "arrow.up.circle.fill", action: send)
                .labelStyle(.iconOnly)
                .buttonStyle(.plain)
                .font(.title2)
                .foregroundStyle(draft.isEmpty ? AnyShapeStyle(.tertiary) : AnyShapeStyle(.tint))
                .disabled(draft.isEmpty || assistant.phase == .working)
        }
        .padding(.leading, 14).padding([.trailing, .vertical], 8)
        .background(.quaternary.opacity(0.6), in: .capsule)
    }

    private func send() {
        assistant.send(draft)
        draft = ""
    }
}

struct StatusDot: View {
    let phase: Assistant.Phase

    var body: some View {
        Circle().fill(color).frame(width: 10, height: 10)
            .shadow(color: color.opacity(phase == .off ? 0 : 0.6), radius: 4)
            .accessibilityHidden(true)
    }

    private var color: Color {
        switch phase {
        case .off: .secondary
        case .loading, .downloading, .working: .blue
        case .ready, .handsFree: .green
        case .confirm: .orange
        }
    }
}

struct Welcome: View {
    let assistant: Assistant
    private let examples = ["open Safari", "open the search field", "new tab"]

    var body: some View {
        VStack(spacing: 14) {
            Spacer(minLength: 0)
            Image(nsImage: NSApp.applicationIconImage).resizable()
                .frame(width: assistant.allowed ? 84 : 64, height: assistant.allowed ? 84 : 64).accessibilityHidden(true)
            Text("Say what to click").font(.title2.weight(.semibold))
            Text("Skynet works on the window right behind this one.")
                .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
            if assistant.allowed {                    // the permission card needs this space
                HStack(spacing: 6) {
                    ForEach(examples, id: \.self) { example in
                        Button(example) { assistant.send(example) }
                            .buttonStyle(.bordered).buttonBorderShape(.capsule).controlSize(.small)
                            .disabled(assistant.phase != .ready)
                    }
                }
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

struct PermissionCard: View {
    let assistant: Assistant

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Two permissions are needed").font(.headline)
            row("Control the Mac", "To read the buttons and press them", assistant.canControl, assistant.askControl)
            row("Record the screen", "To see the window. Images stay on this Mac", assistant.canRecord, assistant.askRecord)
            Text("Press Allow, then turn Skynet on in System Settings. If it is not in the list, drag it there from the Finder. Then reopen Skynet.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Button("Show in Finder", action: assistant.showInFinder)
                Button("Reopen Skynet", action: assistant.reopen)
            }
            .controlSize(.small)
        }
        .padding(14)
        .background(.orange.opacity(0.12), in: .rect(cornerRadius: 14))
    }

    private func row(_ name: String, _ why: String, _ given: Bool, _ ask: @escaping () -> Void) -> some View {
        HStack {
            Image(systemName: given ? "checkmark.circle.fill" : "circle.dashed").foregroundStyle(given ? .green : .orange)
            VStack(alignment: .leading, spacing: 1) {
                Text(name)
                Text(why).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if !given { Button("Allow…", action: ask).accessibilityLabel("Allow: \(name)") }
        }
    }
}

struct ConfirmCard: View {
    let question: String
    let risky: Bool
    let answer: (String) -> Void
    @State private var word = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(question, systemImage: risky ? "exclamationmark.triangle.fill" : "cursorarrow.click.2")
                .font(.headline)
                .foregroundStyle(risky ? .orange : .primary)
            HStack {
                if risky {
                    TextField("Type yes to go on", text: $word).textFieldStyle(.roundedBorder).onSubmit(accept)
                } else {
                    Spacer()
                }
                Button("Cancel", role: .cancel) { answer("n") }.keyboardShortcut(.cancelAction)
                if risky {
                    Button("Do it", action: accept).disabled(!typed)
                } else {
                    Button("Yes") { answer("y") }.buttonStyle(.borderedProminent)
                }
            }
        }
        .padding(14)
        .background(.quaternary.opacity(0.6), in: .rect(cornerRadius: 14))
    }

    private var typed: Bool { word.trimmingCharacters(in: .whitespaces).lowercased() == "yes" }
    private func accept() { if typed { answer("yes") } }
}

struct MessageRow: View {
    let message: Message

    var body: some View {
        switch message.kind {
        case .you:
            Text(message.text)
                .padding(.horizontal, 12).padding(.vertical, 7)
                .background(.tint, in: .rect(cornerRadius: 14)).foregroundStyle(.white)
                .frame(maxWidth: .infinity, alignment: .trailing)
                .padding(.leading, 60)
        case .reply:
            Text(message.text).textSelection(.enabled)
                .padding(.horizontal, 12).padding(.vertical, 7)
                .background(.quaternary.opacity(0.6), in: .rect(cornerRadius: 14))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.trailing, 40)
        case .choice: choice
        case .done: Label(message.text, systemImage: "checkmark.circle.fill").foregroundStyle(.green)
        case .problem: Label(message.text, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange)
        case .note: Text(message.text).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
        }
    }

    private var choice: some View {
        let sure = message.confidence ?? 0
        return HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(message.text).fontWeight(.medium)
                Text(message.detail).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 2) {
                Text("\(sure)%").font(.title3.weight(.semibold)).monospacedDigit()
                Text(sure < 50 ? "probably a guess" : sure < 70 ? "not sure" : "confidence").font(.caption)
            }
            .foregroundStyle(sure < 70 ? .orange : .secondary)
        }
        .padding(12)
        .background(.quaternary.opacity(0.6), in: .rect(cornerRadius: 14))
    }
}
