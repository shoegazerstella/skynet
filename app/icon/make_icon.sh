#!/bin/bash
# Turns icon.svg into AppIcon.icns. Run it after changing the drawing, then build the app again.
set -euo pipefail
cd "$(dirname "$0")"
work="$(mktemp -d)"
trap 'rm -rf "${work:?}"' EXIT
mkdir "$work/icon.iconset"
sips -s format png icon.svg --out "$work/full.png" > /dev/null
for n in 16 32 128 256 512; do
    sips -z "$n" "$n" "$work/full.png" --out "$work/icon.iconset/icon_${n}x${n}.png" > /dev/null
    sips -z "$((2 * n))" "$((2 * n))" "$work/full.png" --out "$work/icon.iconset/icon_${n}x${n}@2x.png" > /dev/null
done
iconutil -c icns "$work/icon.iconset" -o AppIcon.icns
echo "Wrote app/icon/AppIcon.icns"
