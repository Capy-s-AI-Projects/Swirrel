#!/bin/bash
# Builds dist/Swirrel.app and a zip of it from an existing release build. Run on a Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
app=dist/Swirrel.app
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp target/release/swirrel "$app/Contents/MacOS/swirrel"
sed "s/VERSION/$version/" packaging/Info.plist > "$app/Contents/Info.plist"
if [ -f packaging/icon.png ]; then
  set=$(mktemp -d)/Swirrel.iconset
  mkdir -p "$set"
  for n in 16 32 128 256 512; do
    sips -z $n $n packaging/icon.png --out "$set/icon_${n}x${n}.png" > /dev/null
    sips -z $((n * 2)) $((n * 2)) packaging/icon.png --out "$set/icon_${n}x${n}@2x.png" > /dev/null
  done
  iconutil -c icns "$set" -o "$app/Contents/Resources/Swirrel.icns"
fi
# Ad-hoc signature: Apple Silicon refuses to run unsigned code.
codesign --force --sign - "$app"
codesign --verify --strict "$app"
ditto -c -k --keepParent "$app" "dist/Swirrel-$version-mac-arm64.zip"
echo "dist/Swirrel-$version-mac-arm64.zip"
