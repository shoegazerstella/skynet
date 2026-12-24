# App

| Path | Purpose |
|---|---|
| `window/` | The window, in SwiftUI. It runs `assistant/assist.py` and shows its questions |
| `icon/` | The icon, a fox that is also a pointer. `make_icon.sh` turns `icon.svg` into `AppIcon.icns` |
| `entitlements.plist` | What the signed app may use: the microphone |
| `build.sh` | Builds the app: self-contained in `dist/`, or with `--dev` one that uses this project's files |
