#!/bin/sh
# Install (or remove) Rustrum and its desktop integration on Linux.
#
#   ./install.sh                     build and install under ~/.local
#   sudo ./install.sh                build and install under /usr/local
#   ./install.sh --prefix /opt/foo   install somewhere else
#   ./install.sh --uninstall         remove what a matching run installed
#
# Packagers: --destdir stages the install under a directory and skips the
# desktop/MIME/icon cache refresh, which belongs in the package's own hooks.

set -eu

self_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

prefix=""
destdir=""
do_build=1
uninstall=0

die() {
    printf '%s\n' "install.sh: $*" >&2
    exit 1
}

say() {
    printf '%s\n' "$*"
}

usage() {
    cat <<'USAGE'
Usage: install.sh [options]

  --prefix DIR   install under DIR (default: /usr/local as root, else ~/.local)
  --destdir DIR  stage the install under DIR, leaving system databases alone
  --no-build     install the release binary that is already in target/release
  --uninstall    remove the files this script installs
  -h, --help     show this message
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)   [ $# -ge 2 ] || die "--prefix needs a directory"; prefix=$2; shift 2 ;;
        --prefix=*) prefix=${1#--prefix=}; shift ;;
        --destdir)  [ $# -ge 2 ] || die "--destdir needs a directory"; destdir=$2; shift 2 ;;
        --destdir=*) destdir=${1#--destdir=}; shift ;;
        --no-build) do_build=0; shift ;;
        --uninstall) uninstall=1; shift ;;
        -h|--help)  usage; exit 0 ;;
        *)          usage >&2; die "unknown option: $1" ;;
    esac
done

if [ -z "$prefix" ]; then
    if [ "$(id -u)" = "0" ]; then
        prefix=/usr/local
    else
        prefix=$HOME/.local
    fi
fi

case "$prefix" in
    /*) ;;
    *)  prefix=$(CDPATH= cd -- "$(dirname -- "$prefix")" 2>/dev/null && pwd)/$(basename -- "$prefix") \
            || die "no such directory for --prefix: $prefix" ;;
esac

bin_dir=$prefix/bin
app_dir=$prefix/share/applications
icon_dir=$prefix/share/icons/hicolor/scalable/apps
mime_dir=$prefix/share/mime/packages

bin_path=$bin_dir/rustrum
desktop_path=$app_dir/rustrum.desktop
icon_path=$icon_dir/rustrum.svg
mime_path=$mime_dir/rustrum.xml

staged() {
    printf '%s%s' "$destdir" "$1"
}

# Refresh the caches that make the entry, its icon and the file types visible.
# Each tool is optional: a desktop that lacks one simply does not need it.
refresh_databases() {
    [ -z "$destdir" ] || return 0
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$app_dir" >/dev/null 2>&1 || true
    fi
    if command -v update-mime-database >/dev/null 2>&1; then
        update-mime-database "$prefix/share/mime" >/dev/null 2>&1 || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q -t -f "$prefix/share/icons/hicolor" >/dev/null 2>&1 || true
    fi
}

if [ "$uninstall" = "1" ]; then
    removed=0
    for f in "$bin_path" "$desktop_path" "$icon_path" "$mime_path"; do
        target=$(staged "$f")
        if [ -e "$target" ]; then
            rm -f -- "$target"
            say "removed $target"
            removed=1
        fi
    done
    if [ "$removed" = "0" ]; then
        say "nothing of Rustrum found under ${destdir}${prefix}"
    else
        refresh_databases
    fi
    exit 0
fi

if [ "$do_build" = "1" ]; then
    command -v cargo >/dev/null 2>&1 || die "cargo not found; install Rust or pass --no-build"
    say "building the release binary..."
    ( cd "$self_dir" && cargo build --release )
fi

built_binary=$self_dir/target/release/rustrum
[ -f "$built_binary" ] || die "no binary at $built_binary; run without --no-build"

install -d -- "$(staged "$bin_dir")" "$(staged "$app_dir")" \
              "$(staged "$icon_dir")" "$(staged "$mime_dir")"

install -m 0755 -- "$built_binary" "$(staged "$bin_path")"
say "installed $(staged "$bin_path")"

# The entry points at the real install path, so the launcher works whether or
# not $prefix/bin is on PATH.
sed "s|@BIN@|$bin_path|g" "$self_dir/packaging/rustrum.desktop.in" \
    > "$(staged "$desktop_path")"
chmod 0644 -- "$(staged "$desktop_path")"
say "installed $(staged "$desktop_path")"

install -m 0644 -- "$self_dir/packaging/rustrum.svg" "$(staged "$icon_path")"
say "installed $(staged "$icon_path")"

install -m 0644 -- "$self_dir/packaging/rustrum-mime.xml" "$(staged "$mime_path")"
say "installed $(staged "$mime_path")"

if command -v desktop-file-validate >/dev/null 2>&1; then
    desktop-file-validate "$(staged "$desktop_path")" \
        || say "warning: desktop-file-validate complained about the entry above"
fi

refresh_databases

if [ -n "$destdir" ]; then
    say ""
    say "Staged under $destdir. Nothing on this system was changed."
    exit 0
fi

case ":${PATH}:" in
    *":$bin_dir:"*) ;;
    *) say ""
       say "note: $bin_dir is not on your PATH, so \`rustrum\` will not run from a"
       say "      shell until you add it. The application launcher works regardless." ;;
esac

say ""
say "Rustrum is installed. Launch it from your applications menu, or run:"
say "  $bin_path /path/to/capture.sc16"
