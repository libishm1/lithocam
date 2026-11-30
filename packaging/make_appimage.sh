#!/usr/bin/env bash
# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Wrap the PyInstaller one-folder build (Linux) into an AppDir and, when appimagetool is given, into an AppImage.
#
#   packaging/make_appimage.sh DIST_FOLDER OUTDIR [VERSION]
#     DIST_FOLDER   the folder build_app.py made: .../dist/lithocam-studio (holds lithocam-studio and _internal/)
#     OUTDIR        receives AppDir/ and, with APPIMAGETOOL set, lithocam-studio-VERSION-x86_64.AppImage
#     APPIMAGETOOL  path of an appimagetool binary (not downloaded by this script)
# Build on the oldest Ubuntu you support (22.04): the AppImage needs that glibc or newer.
set -euo pipefail
src="$(cd "$1" && pwd)"
out="$(mkdir -p "$2" && cd "$2" && pwd)"
ver="${3:-0.0.0}"
app="$out/AppDir"
rm -rf "$app"
mkdir -p "$app/usr/bin" "$app/usr/share/applications"
cp -a "$src/." "$app/usr/bin/"
cat > "$app/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/lithocam-studio" "$@"
EOF
chmod +x "$app/AppRun"
cat > "$app/lithocam-studio.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=lithocam studio
Comment=Stone CAM simulation and planning
Exec=lithocam-studio
Icon=lithocam-studio
Categories=Engineering;Science;
Terminal=false
EOF
cp "$app/lithocam-studio.desktop" "$app/usr/share/applications/"
# a plain 256x256 icon written with the standard library (no image tools needed)
python3 - "$app/lithocam-studio.png" <<'EOF'
import struct, sys, zlib
n = 256
rows = []
for y in range(n):
    r = bytearray([0])
    for x in range(n):
        inside = (x - 128) ** 2 + (y - 128) ** 2 < 112 ** 2
        r += bytes((58, 90, 120)) if inside else bytes((0, 0, 0))
        r += bytes((255,)) if inside else bytes((0,))
    rows.append(bytes(r))
raw = b"".join(rows)
def chunk(t, d):
    c = struct.pack(">I", len(d)) + t + d
    return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 6, 0, 0, 0)) + \
      chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
open(sys.argv[1], "wb").write(png)
EOF
cp "$app/lithocam-studio.png" "$app/.DirIcon"
echo "AppDir: $app"
if [ -n "${APPIMAGETOOL:-}" ]; then
  ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run "$app" "$out/lithocam-studio-$ver-x86_64.AppImage" 2>/dev/null \
    || ARCH=x86_64 "$APPIMAGETOOL" "$app" "$out/lithocam-studio-$ver-x86_64.AppImage"
  chmod +x "$out/lithocam-studio-$ver-x86_64.AppImage"
  ls -l "$out/lithocam-studio-$ver-x86_64.AppImage"
else
  echo "APPIMAGETOOL not set: AppDir only (no AppImage)"
fi
