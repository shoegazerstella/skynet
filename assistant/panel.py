"""The panel above the Dock in hands-free mode. Run by hands_free.py as a separate process.

Small while it listens or is paused, larger while it hears or does something. Drag it anywhere. Reads
"state<TAB>text" lines from stdin ("quote" sets the heard text) and prints STOP, GO or QUIT when a button is
pressed. It ends at once when its parent does.
"""
import os
import sys
import threading

import Quartz  # noqa: F401  (lets AppKit pass colors to layers without warnings)
from AppKit import (NSAnimationContext, NSApplication, NSBackingStoreBuffered, NSBezierPath, NSColor, NSFont,
                    NSImage, NSImageSymbolConfiguration, NSImageView, NSMakeRect, NSPanel, NSPointInRect, NSProgressIndicator, NSScreen,
                    NSStatusWindowLevel, NSTextField, NSView, NSVisualEffectView)
from PyObjCTools import AppHelper

GREEN, BLUE, RED, ORANGE = (NSColor.systemGreenColor(), NSColor.systemBlueColor(), NSColor.systemRedColor(),
                            NSColor.systemOrangeColor())
SMALL, LARGE, TALL = (330, 48), (500, 76), (540, 120)
# state: (size, symbol or None for the spinner, color, main button: (word, text, color) or None)
STATES = {"listening": (SMALL, "mic.fill", GREEN, ("STOP", "Pause", None)),
          "hearing": (LARGE, "waveform", GREEN, ("STOP", "Pause", None)),
          "working": (LARGE, None, BLUE, ("STOP", "Stop", RED)),
          "acting": (LARGE, "cursorarrow.click.2", BLUE, ("STOP", "Stop", RED)),
          "confirm": (LARGE, "exclamationmark.triangle.fill", ORANGE, ("GO", "Confirm", ORANGE)),
          "done": (LARGE, "checkmark.circle.fill", GREEN, ("STOP", "Pause", None)),
          "question": (TALL, "questionmark.bubble.fill", BLUE, ("STOP", "Pause", None)),
          "paused": (SMALL, "mic.slash.fill", ORANGE, ("GO", "Resume", GREEN))}


class Button(NSView):
    word = pressed = ""

    def acceptsFirstMouse_(self, event):
        return True

    def mouseDownCanMoveWindow(self):
        return False

    def hitTest_(self, point):
        return self if NSView.hitTest_(self, point) else None

    def mouseDown_(self, event):
        self.setAlphaValue_(0.6)
        self.pressed = self.word

    def mouseUp_(self, event):
        self.setAlphaValue_(1)
        inside = NSPointInRect(self.convertPoint_fromView_(event.locationInWindow(), None), self.bounds())
        if inside and self.pressed == self.word:    # the button may have changed during the click
            print(self.word, flush=True)


def label(parent, size, weight, color):
    t = NSTextField.labelWithString_("")
    t.setFont_(NSFont.systemFontOfSize_weight_(size, weight))
    t.setTextColor_(color)
    parent.addSubview_(t)
    return t


def symbol(name, size, color):
    image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, None)
    style = NSImageSymbolConfiguration.configurationWithPointSize_weight_(size, 0.3)
    return image.imageWithSymbolConfiguration_(style.configurationByApplyingConfiguration_(
        NSImageSymbolConfiguration.configurationWithHierarchicalColor_(color)))


class View:
    def __init__(self):
        area = NSScreen.screens()[0].visibleFrame()
        w, h = SMALL
        self.panel = p = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(area.origin.x + (area.size.width - w) / 2, area.origin.y + 12, w, h),
            1 << 7, NSBackingStoreBuffered, False)  # does not take the focus
        p.setLevel_(NSStatusWindowLevel)
        p.setOpaque_(False)
        p.setBackgroundColor_(NSColor.clearColor())
        p.setHidesOnDeactivate_(False)
        p.setMovableByWindowBackground_(True)
        p.setCollectionBehavior_(1 | 1 << 8)        # on every desktop, also over full screen apps
        self.back = v = NSVisualEffectView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
        v.setMaterial_(12)                          # the glass of system menus and panels, light or dark
        v.setBlendingMode_(0)
        v.setState_(1)
        def draw(rect):
            NSColor.blackColor().setFill()
            NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(rect, 24, 24).fill()
            return True
        mask = NSImage.imageWithSize_flipped_drawingHandler_((49, 49), False, draw)
        mask.setCapInsets_((24, 24, 24, 24))
        mask.setResizingMode_(1)                    # stretch the middle, keep the round corners
        v.setMaskImage_(mask)
        p.setContentView_(v)
        self.icon = NSImageView.alloc().init()
        self.spinner = NSProgressIndicator.alloc().init()
        self.spinner.setStyle_(1)
        self.spinner.setControlSize_(1)
        self.spinner.setDisplayedWhenStopped_(False)
        for x in (self.icon, self.spinner):
            v.addSubview_(x)
        self.title = label(v, 15, 0.3, NSColor.labelColor())
        self.title.cell().setLineBreakMode_(3)      # long text: keep the end, which is being said now
        self.detail = label(v, 12, 0, NSColor.secondaryLabelColor())
        self.detail.cell().setLineBreakMode_(4)
        self.main = self.button(13)
        self.close = self.button(12)
        self.close.word = "QUIT"
        self.close.text.setStringValue_("✕")
        self.close.setToolTip_("Turn off")
        self.quote = ""
        self.state = None

    def button(self, size):
        b = Button.alloc().init()
        b.setWantsLayer_(True)
        b.text = label(b, size, 0.3, NSColor.labelColor())
        b.text.setAlignment_(1)
        self.back.addSubview_(b)
        return b

    def show(self, state, message):
        if state == "quote":
            self.quote = message
            if self.state and STATES[self.state][0] != SMALL:
                self.title.setStringValue_(f"“{message}”")
            return
        self.state = state = state if state in STATES else "working"
        size, name, color, (word, text, fill) = STATES[state]
        large, tall, (w, h) = size != SMALL, size == TALL, size
        old = self.panel.frame()                    # keep the place where it was dragged
        frame = NSMakeRect(old.origin.x + (old.size.width - w) / 2, old.origin.y, w, h)
        NSAnimationContext.currentContext().setDuration_(0.15)
        self.panel.setFrame_display_animate_(frame, True, False)

        middle = h / 2
        self.icon.setFrame_(NSMakeRect(16, middle - 14, 28, 28))
        self.spinner.setFrame_(NSMakeRect(22, middle - 8, 16, 16))
        self.icon.setHidden_(name is None)
        if name:
            self.icon.setImage_(symbol(name, 17, color))
            self.spinner.stopAnimation_(None)
        else:
            self.spinner.startAnimation_(None)
        room = w - 54 - 134
        two = large and bool(self.quote)
        self.title.setStringValue_(f"“{self.quote}”" if two else message)
        self.title.setFrame_(NSMakeRect(54, h - 34 if tall else middle + 1 if two else middle - 10, room, 20))
        self.detail.setMaximumNumberOfLines_(4 if tall else 1)
        self.detail.cell().setLineBreakMode_(0 if tall else 4)      # a question is never cut in the middle
        self.detail.setStringValue_(message if two else "")
        self.detail.setFrame_(NSMakeRect(54, 14, room, 66) if tall else NSMakeRect(54, middle - 19, room, 16))

        for b, x, width in ((self.main, w - 128, 78), (self.close, w - 42, 28)):
            b.setFrame_(NSMakeRect(x, middle - 14, width, 28))
            b.layer().setCornerRadius_(14)
            b.text.setFrame_(NSMakeRect(0, 5, width, 17))
        self.main.word = word
        self.main.text.setStringValue_(text)
        self.main.text.setTextColor_(NSColor.whiteColor() if fill else NSColor.labelColor())
        quiet = NSColor.colorWithWhite_alpha_(0.5, 0.25)
        self.main.layer().setBackgroundColor_((fill or quiet).CGColor())
        self.close.layer().setBackgroundColor_(quiet.CGColor())
        self.panel.orderFrontRegardless()
        self.panel.invalidateShadow()


def main():
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(1)                     # no Dock icon
    view = View()

    def read():
        for line in sys.stdin:
            state, _, message = line.rstrip("\n").partition("\t")
            AppHelper.callAfter(view.show, state, message)
        os._exit(0)                                 # the parent ended: never stay on screen without it
    threading.Thread(target=read, daemon=True).start()
    app.run()


if __name__ == "__main__":
    main()
