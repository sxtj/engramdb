#!/usr/bin/env bash
# Download the prebuilt Pdfium native library into ./lib so the `pdf` feature's
# pdfium backend can bind to it at runtime. Without it, engram falls back to the
# pure-Rust pdf-extract backend (less robust, no OCR rendering).
#
# Override the target dir with ENGRAM_PDFIUM_PATH (the binary lands in $DIR/lib).
# Binaries: https://github.com/bblanchon/pdfium-binaries
set -euo pipefail

dir="${1:-./lib}"
mkdir -p "$dir"

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)  asset="pdfium-mac-arm64.tgz" ;;
  Darwin-x86_64) asset="pdfium-mac-x64.tgz" ;;
  Linux-x86_64)  asset="pdfium-linux-x64.tgz" ;;
  Linux-aarch64) asset="pdfium-linux-arm64.tgz" ;;
  *) echo "unsupported platform: $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac

url="https://github.com/bblanchon/pdfium-binaries/releases/latest/download/$asset"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "downloading $asset …"
curl -sL "$url" -o "$tmp/pdfium.tgz"
tar -xzf "$tmp/pdfium.tgz" -C "$tmp"

# The archive ships the library under lib/. Copy whatever shared lib it contains.
cp "$tmp"/lib/libpdfium.* "$dir"/ 2>/dev/null || cp "$tmp"/lib/* "$dir"/
echo "installed pdfium into $dir/"
ls -1 "$dir"
