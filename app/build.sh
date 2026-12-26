#!/bin/bash
# Builds Skynet.app, a small window around assistant/assist.py.
#
#   app/build.sh          dist/Skynet.app and dist/Skynet.zip: self-contained, for any Apple Silicon Mac
#   app/build.sh --dev    dist/Skynet.app only: uses the Python files and .venv of this folder
#
# The app has only a local signature. macOS ties the permissions to the exact build: after building again, press
# Allow in the app again.
set -euo pipefail
project="$(cd "$(dirname "$0")/.." && pwd)"
version="1.2.0"
python_version="3.12"
dev=false
[ "${1:-}" = "--dev" ] && dev=true
out="$project/dist"
# Both builds go to the same place. Two copies of Skynet would share one entry in the permissions, and "Quit & Reopen"
# in System Settings could open the wrong one.
app="$out/Skynet.app"
tmp="$project/.build/app.tmp"
inside="$tmp/Contents/Resources"
rm -rf "${tmp:?}"
mkdir -p "$tmp/Contents/MacOS" "$inside" "$out"
cp "$project/app/icon/AppIcon.icns" "$inside/"
cat > "$tmp/Contents/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Skynet</string>
<key>CFBundleExecutable</key><string>Skynet</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundleIdentifier</key><string>local.skyfall.skynet</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$version</string>
<key>CFBundleVersion</key><string>3</string>
<key>LSMinimumSystemVersion</key><string>26.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSMicrophoneUsageDescription</key><string>To hear the task you say. The audio stays on this Mac.</string>
<key>NSSpeechRecognitionUsageDescription</key><string>To turn the task you say into text, on this Mac.</string>
</dict></plist>
P
target="arm64-apple-macos26.0"
swiftc -O -swift-version 5 -target "$target" "$project"/app/window/*.swift -o "$tmp/Contents/MacOS/Skynet" &
window_job=$!

if $dev; then
    plutil -insert ProjectFolder -string "$project" "$tmp/Contents/Info.plist"
    plutil -insert NSDesktopFolderUsageDescription -string "The code and the model are in this project folder." "$tmp/Contents/Info.plist"
else
    # The assistant, with the speech helper already built: other Macs have no compiler.
    mkdir "$inside/assistant"
    cp "$project"/assistant/*.py "$inside/assistant/"
    swiftc -O -parse-as-library -target "$target" "$project/assistant/listen.swift" -o "$inside/assistant/listen" &
    listen_job=$!
    cp "$project/LICENSE" "$inside/"

    # A Python that can be moved, unlike Homebrew's.
    uv python install --no-bin --install-dir "$project/.build/python" "$python_version"
    source_python="$(echo "$project"/.build/python/cpython-"$python_version".*-macos-aarch64-none)"
    cp -R "$source_python" "$inside/python"
    rm -f "$inside"/python/lib/python*/EXTERNALLY-MANAGED
    uv pip install --python "$inside/python/bin/python3" --link-mode copy -r "$project/requirements-app.txt"
    site="$(echo "$inside"/python/lib/python*/site-packages)"
    # Not needed to run the model; the import check below makes sure that the app still works without them.
    rm -rf "${inside:?}"/python/{include,share} "${inside:?}"/python/lib/{tcl,tk,itcl,libtcl,libtk}* \
           "${inside:?}"/python/lib/python*/{test,idlelib,tkinter,ensurepip,turtledemo} \
           "${site:?}"/{pyarrow,pandas,datasets,scipy,mlx/include}
    find "${inside:?}/python" -name __pycache__ -prune -exec rm -rf {} +
    # uv writes the full path of this folder, with your user name, in these files. The app does not need it.
    find "${inside:?}/python/bin" -mindepth 1 ! -name python ! -name python3 ! -name "python$python_version" -delete
    sed -i '' "s#$source_python#/install#g" "$inside"/python/lib/python*/_sysconfigdata_*.py
    library="$inside/python/lib/libpython$python_version.dylib"
    install_name_tool -id "@rpath/libpython$python_version.dylib" "$library"
    codesign --force --sign - "$library"
    "$inside/python/bin/python3" -m compileall -q -j 0 --invalidation-mode unchecked-hash \
        -s "$inside" "$inside/python/lib" "$inside/assistant" || true
    wait "$listen_job"
    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "$inside/python/bin/python3" -c "
import sys; sys.path.insert(0, '$inside/assistant')
import assist, dialog, hands_free, mac_ui, menus, mlx_model, model_files, open_app, visible_text, voice, web_search
import mlx_vlm, mlx_vlm.models.qwen3_5, Quartz, AppKit, huggingface_hub
assert voice.BINARY.exists()
print('The bundled Python works')"
fi
wait "$window_job"
# Hardened runtime: other programs cannot load code into the window, which holds the permissions.
codesign --force --sign - --options runtime --entitlements "$project/app/entitlements.plist" "$tmp"
codesign --verify --strict "$tmp"
if ! $dev && grep -rlaF "$HOME" "$tmp"; then
    echo "ERROR: the files above contain the path of your home folder" >&2
    exit 1
fi
rm -rf "${app:?}"
mv "$tmp" "$app"
echo "Built $app ($(du -sh "$app" | cut -f1))"
if ! $dev; then
    rm -f "$out/Skynet.zip"
    ditto -c -k --keepParent "$app" "$out/Skynet.zip"
    (cd "$out" && shasum -a 256 Skynet.zip | tee Skynet.zip.sha256)
    du -h "$out/Skynet.zip"
fi
