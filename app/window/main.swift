// A small window around assist.py, so that only this app needs the permission to control the Mac.
import AppKit
import SwiftUI

final class App: NSObject, NSApplicationDelegate {
    let assistant = Assistant()
    var window: NSWindow!

    func applicationDidFinishLaunching(_ note: Notification) {
        buildMenu()
        assistant.checkPermissions()
        window = NSWindow(contentRect: .zero, styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "Skynet"
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: MainView(assistant: assistant))
        window.setContentSize(NSSize(width: 420, height: 580))
        if let area = NSScreen.main?.visibleFrame {   // bottom right, to leave the other window visible
            window.setFrameOrigin(NSPoint(x: area.maxX - window.frame.width - 16, y: area.minY + 16))
        }
        window.setFrameAutosaveName("main")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func buildMenu() {                                // needed for Cmd-Q, copy and paste
        let bar = NSMenu(), app = NSMenuItem(), edit = NSMenuItem()
        app.submenu = NSMenu()
        app.submenu?.addItem(withTitle: "About Skynet", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        app.submenu?.addItem(.separator())
        app.submenu?.addItem(withTitle: "Quit Skynet", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        edit.submenu = NSMenu(title: "Edit")
        edit.submenu?.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.submenu?.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.submenu?.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.submenu?.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        bar.addItem(app); bar.addItem(edit)
        NSApp.mainMenu = bar
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ note: Notification) { assistant.kill() }
}

let app = NSApplication.shared
let delegate = App()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
