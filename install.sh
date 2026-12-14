#!/usr/bin/env bash
# flopsmaxx installer.
#
#   curl -fsSL https://runhoid.com/flopsmaxx/install.sh | bash          newest version
#   curl -fsSL https://runhoid.com/flopsmaxx/install.sh | bash -s 0.3.0 that version
#
# While the repository is private, testers run:
#   gh api repos/hoid-ai/flopsmaxx/contents/install.sh -H "Accept: application/vnd.github.raw" | bash
#
# Downloads one bundle (its own Python, the pinned Modal client and flopsmaxx), checks
# its SHA-256, unpacks it to ~/.flopsmaxx/versions/<version> and links
# ~/.local/bin/flopsmaxx to it. No sudo, no PyPI, no uv, no compiler, no shell-file edits.
#
# `flopsmaxx update` runs this script with FLOPSMAXX_UPDATE_FROM set.
set -euo pipefail

REPO="hoid-ai/flopsmaxx"

say() { printf '%s\n' "$@"; }
die() { printf 'error: %s\n' "$1" >&2; shift; [ $# -eq 0 ] || printf '%s\n' "$@" >&2; exit 1; }
# shellcheck disable=SC2088 # a literal ~ is meant: it is what the user sees
show() { case "$1" in "$HOME"/*) printf '~/%s' "${1#"$HOME"/}" ;; *) printf '%s' "$1" ;; esac; }

uv_hint() {
  local version="$1"
  if [ -z "$version" ]; then
    version="X.Y.Z"
    say "Replace vX.Y.Z with a published tag from https://github.com/${REPO}/releases."
  fi
  say "Install it with uv (https://docs.astral.sh/uv/):" \
      "  uv tool install git+https://github.com/${REPO}@v$version"
}

show_current_release() {
  if [ "$1" = "$2" ]; then
    say "flopsmaxx $1 is the newest version."
  else
    say "flopsmaxx $1 is newer than the latest published release ($2)."
  fi
}

detect_platform() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "$os-$arch" in
    Linux-x86_64 | Linux-amd64)
      if ldd --version 2>&1 | grep -qi musl || [ -e /lib/ld-musl-x86_64.so.1 ]; then
        echo linux-x64-musl
      else
        glibc_ok && echo linux-x64
      fi ;;
    Linux-aarch64 | Linux-arm64)
      if ldd --version 2>&1 | grep -qi musl; then return 1; fi
      glibc_ok && echo linux-arm64 ;;
    Darwin-arm64) echo darwin-arm64 ;;
    Darwin-x86_64)
      # A Terminal under Rosetta reports x86_64 on an Apple Silicon Mac.
      if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || true)" = 1 ]; then
        echo darwin-arm64
      else
        echo darwin-x64
      fi ;;
    *) return 1 ;;
  esac
}

glibc_ok() {
  # The Linux bundles need glibc 2.28 or newer (Ubuntu 20.04+, Debian 10+).
  local v major minor
  v="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
  [ -n "$v" ] || return 1
  major="${v%%.*}"
  minor="${v#*.}"
  minor="${minor%%.*}"
  [ "$major" -gt 2 ] || { [ "$major" -eq 2 ] && [ "$minor" -ge 28 ]; }
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

have_gh() { command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; }

private_hint() {
  die "could not download flopsmaxx from GitHub" \
    "While the flopsmaxx repository is private you need read access to it and the GitHub CLI:" \
    "  1. install gh (https://cli.github.com) and run: gh auth login" \
    "  2. gh api repos/${REPO}/contents/install.sh -H \"Accept: application/vnd.github.raw\" | bash"
}

# fetch <release file> <destination> <version or "latest">
fetch() {
  local file="$1" dest="$2" ver="$3" url
  if [ "$ver" = latest ]; then
    url="https://github.com/${REPO}/releases/latest/download/${file}"
  else
    url="https://github.com/${REPO}/releases/download/v${ver}/${file}"
  fi
  if curl -fsSL --retry 2 -o "$dest" "$url" 2>/dev/null; then return; fi
  if have_gh; then
    local tag=()
    [ "$ver" = latest ] || tag=("v$ver")
    gh release download ${tag[@]+"${tag[@]}"} -R "$REPO" -p "$file" -O "$dest" --clobber >/dev/null 2>&1 \
      || die "could not download $file (version $ver) with gh" \
             "Check that the version exists: gh release list -R $REPO"
    return
  fi
  private_hint
}

publish_bundle() {
  local python="$1"
  shift
  "$python" -I - "$@" <<'PYTHON'
import fcntl
import os
import re
import sys
from pathlib import Path

staged, version, updating = sys.argv[1:4]
versions, link = map(Path, sys.argv[4:])
lock = os.open(link.parent, os.O_RDONLY)
try:
    fcntl.flock(lock, fcntl.LOCK_EX)
    previous = None
    if updating and link.is_symlink():
        active = link.resolve()
        if active.name == "flopsmaxx" and active.parent.name == "bin" and active.parent.parent.parent == versions.resolve():
            match = re.fullmatch(r"([0-9]+\.[0-9]+\.[0-9]+)(?:\.[a-zA-Z0-9]+)?", active.parents[1].name)
            if match and active.is_file():
                previous = match[1]
                if tuple(map(int, previous.split("."))) >= tuple(map(int, version.split("."))):
                    print(previous)
                    sys.exit(0)
    if updating and previous is None:
        sys.exit("error: the flopsmaxx bundle is no longer installed")
    if not staged:
        sys.exit(0)
    staging = Path(staged)
    if staging.is_symlink() or not (staging / "bin" / "flopsmaxx").is_file():
        sys.exit("error: the staged bundle was removed before installation")
    if link.is_dir() and not link.is_symlink():
        sys.exit(f"error: cannot replace directory {link}")
    target = versions / version
    if target.exists() or target.is_symlink():
        target = versions / staging.name.lstrip(".")
    staging.rename(target)
    replacement = link.parent / staging.name
    replacement.symlink_to(target / "bin" / "flopsmaxx")
    try:
        os.replace(replacement, link)
    except OSError:
        replacement.unlink(missing_ok=True)
        raise
    print(f"{previous} -> {version} ... done (checksum ok)" if updating else target)
finally:
    os.close(lock)
PYTHON
}

main() {
  local version="${1:-}" from="${FLOPSMAXX_UPDATE_FROM:-}"
  local home_dir="$HOME/.flopsmaxx"
  local bin_dir="$HOME/.local/bin"
  version="${version#v}"

  if [ -n "${SUDO_USER:-}" ]; then
    die "do not run the flopsmaxx installer with sudo" \
      "It installs into your own home folder and needs no extra rights. Run it again without sudo."
  fi

  local platform
  if ! platform="$(detect_platform)"; then
    printf 'error: flopsmaxx has no ready-made build for this machine (%s %s)\n' \
      "$(uname -s)" "$(uname -m)" >&2
    [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || version=""
    uv_hint "$version" >&2
    exit 1
  fi
  if [ -n "$version" ]; then
    [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "not a flopsmaxx version: $version"
  fi

  local tmp
  tmp="$(mktemp -d)"
  # shellcheck disable=SC2064 # expand now: $tmp is local to main
  trap "rm -rf '$tmp'" EXIT

  if [ -z "$version" ]; then
    fetch VERSION "$tmp/VERSION" latest
    version="$(tr -d ' \r\n' < "$tmp/VERSION")"
    version="${version#v}"
    [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "not a flopsmaxx version: $version"
  fi

  local versions="$home_dir/versions" target staging
  if [ -n "$from" ]; then
    local active active_python
    active="$(readlink "$bin_dir/flopsmaxx" || true)"
    case "$active" in
      "$versions"/*/bin/flopsmaxx)
        active_python="${active%/bin/flopsmaxx}/python/bin/python3"
        if [ -x "$active_python" ] &&
           target="$(publish_bundle "$active_python" "" "$version" "$from" "$versions" "$bin_dir/flopsmaxx" 2>/dev/null)" &&
           [ -n "$target" ]; then
          show_current_release "$target" "$version"
          return 0
        fi ;;
    esac
  fi

  local file="flopsmaxx-${version}-${platform}.tar.gz"
  [ -n "$from" ] || say "flopsmaxx installer" "  platform   $platform" "  version    $version"
  [ -n "$from" ] || printf '  download   '
  fetch "$file" "$tmp/$file" "$version"
  fetch SHA256SUMS "$tmp/SHA256SUMS" "$version"
  local size
  size="$(( ($(wc -c < "$tmp/$file") + 524288) / 1048576 ))"
  [ -n "$from" ] || say "$size MB ... done"

  local expected actual
  expected="$(awk -v f="$file" '$2 == f || $2 == "*" f {print $1}' "$tmp/SHA256SUMS")"
  actual="$(sha256_of "$tmp/$file")"
  if [ -z "$expected" ] || [ "$expected" != "$actual" ]; then
    die "checksum mismatch for $file" "Nothing was installed. Try again; if it repeats, tell Hoid."
  fi
  [ -n "$from" ] || say "  checksum   ok"

  if [ -z "$from" ]; then
    mkdir -p "$versions" "$bin_dir"
    chmod 700 "$home_dir" 2>/dev/null || true
  elif [ ! -d "$versions" ]; then
    die "the flopsmaxx bundle is no longer installed"
  fi
  staging="$(mktemp -d "$versions/.$version.XXXXXXXX")"
  # shellcheck disable=SC2064 # Capture both local paths for cleanup from the EXIT trap.
  trap "$(printf 'rm -rf -- %q %q' "$tmp" "$staging")" EXIT
  tar -xzf "$tmp/$file" -C "$staging" --strip-components 1
  if ! HOME="$tmp/check-home" "$staging/bin/flopsmaxx" --help >/dev/null 2>&1; then
    printf 'error: the downloaded flopsmaxx %s does not run on this machine\n' "$version" >&2
    uv_hint "$version" >&2
    exit 1
  fi

  target="$(publish_bundle "$staging/python/bin/python3" "$staging" "$version" "$from" "$versions" "$bin_dir/flopsmaxx")"
  [ -n "$from" ] || say "  unpacked   $(show "$target")"

  if [ -n "$from" ]; then
    if [[ "$target" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
      show_current_release "$target" "$version"
    else
      say "flopsmaxx $target"
    fi
    return 0
  fi

  say "Installed: $(show "$bin_dir/flopsmaxx")" "" \
    "Prompts and images go only between your machine and your own Modal workspace." \
    "Large payloads may pass through Modal-managed transfer storage." \
    "No Hoid server handles prompts or images." ""
  case ":$PATH:" in
    *":$bin_dir:"*)
      say "Next:" \
        "  flopsmaxx login   one time: Modal, Hugging Face" \
        "  flopsmaxx         start the server" ;;
    *)
      say "$(show "$bin_dir") is not on your PATH. Use the full path, or add it with:" \
        "  echo 'export PATH=\"$bin_dir:\$PATH\"' >> ~/.zshrc   (bash: ~/.bashrc)" "" \
        "Next:" \
        "  $bin_dir/flopsmaxx login   one time: Modal, Hugging Face" \
        "  $bin_dir/flopsmaxx         start the server" ;;
  esac
}

main "$@"
