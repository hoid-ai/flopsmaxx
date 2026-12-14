#!/usr/bin/env bash
# Build one self-contained flopsmaxx bundle: a standalone CPython, the hash-pinned
# packages from uv.lock, and flopsmaxx itself. Used by Hoid's release job only;
# users never need uv, pip or a system Python.
#
#   scripts/build_bundle.sh <platform> [out_dir]
#   platforms: linux-x64 linux-arm64 linux-x64-musl darwin-arm64 darwin-x64
#
# Every bundle is assembled on one Linux machine: packages are chosen for the
# target platform with ready-made wheels only (--only-binary), so no compiler runs.
set -euo pipefail

PBS_RELEASE=20261124
PY_VERSION=3.12.16
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_RELEASE}"

platform="${1:?usage: scripts/build_bundle.sh <platform> [out_dir]}"
out_dir="${2:-dist/bundles}"
repo="$(cd "$(dirname "$0")/.." && pwd -P)"

case "$platform" in
  linux-x64)
    triple=x86_64-unknown-linux-gnu; target=x86_64-manylinux_2_28
    sha=7e1adaea26c959d13aa1120be1ae62a1ea1bb52adcb382679fffe9217e22adff ;;
  linux-arm64)
    triple=aarch64-unknown-linux-gnu; target=aarch64-manylinux_2_28
    sha=518e24b37e356775d82d5609cd9d48e27e211381a39ae416381ba696bf76c25c ;;
  linux-x64-musl)
    triple=x86_64-unknown-linux-musl; target=x86_64-unknown-linux-musl
    sha=da7afb8381ddd5c4356c9c09cd54fe2f79f868c181f04df94264e7965f472db7 ;;
  darwin-arm64)
    triple=aarch64-apple-darwin; target=aarch64-apple-darwin
    sha=9d6d9d0d85feda3f9cb4eb3e048f0fed21ed280feda087927eaa4fbc7124826f ;;
  darwin-x64)
    triple=x86_64-apple-darwin; target=x86_64-apple-darwin
    sha=6d7ef4efa1adf65f312e6e865040ce03ef8a4bd7e1b45415193295c9ffc0dbdd ;;
  *) echo "error: unknown platform $platform" >&2; exit 2 ;;
esac

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

version="$(cd "$repo" && uv version --short)"
name="flopsmaxx-${version}-${platform}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
root="$work/$name"
mkdir -p "$root" "$out_dir"

# 1. Standalone CPython, checked against the hash pinned above.
python_tgz="$work/python.tar.gz"
curl -fsSL -o "$python_tgz" "${PBS_URL}/cpython-${PY_VERSION}%2B${PBS_RELEASE}-${triple}-install_only_stripped.tar.gz"
if [ "$(sha256 "$python_tgz")" != "$sha" ]; then
  echo "error: checksum mismatch for the $triple Python download" >&2
  exit 1
fi
tar -xzf "$python_tgz" -C "$root"   # -> $root/python

# 2. The pinned packages from uv.lock, with their hashes, for the target platform.
(cd "$repo" && uv export --frozen --no-dev --no-emit-project --format requirements-txt -o "$work/requirements.txt" >/dev/null)
uv pip install --quiet --target "$root/lib" --python-platform "$target" --python-version 3.12 \
  --only-binary :all: --require-hashes --no-deps -r "$work/requirements.txt"

# 3. flopsmaxx itself.
(cd "$repo" && uv build --quiet --wheel --out-dir "$work/wheel")
uv pip install --quiet --target "$root/lib" --python-platform "$target" --python-version 3.12 \
  --no-deps "$work"/wheel/flopsmaxx-*.whl

rm -rf "$root/lib/bin"   # console scripts of the packages; only bin/flopsmaxx is used

# 4. Launcher and the installer (flopsmaxx update runs it).
mkdir -p "$root/bin" "$root/share"
cp "$repo/install.sh" "$root/share/install.sh"
cat > "$root/bin/flopsmaxx" <<'LAUNCHER'
#!/bin/sh
# flopsmaxx launcher: the bundled Python with the bundled packages, nothing else.
self="$0"
while [ -L "$self" ]; do
  link="$(readlink "$self")"
  case "$link" in /*) self="$link" ;; *) self="$(dirname "$self")/$link" ;; esac
done
root="$(cd "$(dirname "$self")/.." && pwd -P)"
FLOPSMAXX_BUNDLE="$root"
export FLOPSMAXX_BUNDLE
unset PYTHONHOME
exec "$root/python/bin/python3" -I -c 'import sys; sys.path.insert(0, sys.argv.pop(1)); from flopsmaxx.cli import main; main()' "$root/lib" "$@"
LAUNCHER
chmod 755 "$root/bin/flopsmaxx"

# 5. Bytecode ahead of time, so the first start is as fast as later ones.
uv run --quiet --no-project --python 3.12 -- python -m compileall -q -j 0 --invalidation-mode unchecked-hash "$root/lib" >/dev/null

# 6. One archive.
tar -C "$work" --sort=name --owner=0 --group=0 --numeric-owner -czf "$out_dir/$name.tar.gz" "$name"
size=$(du -m "$out_dir/$name.tar.gz" | cut -f1)
echo "$out_dir/$name.tar.gz  ${size} MB  sha256 $(sha256 "$out_dir/$name.tar.gz")"
