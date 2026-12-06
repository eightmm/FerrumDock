#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage
  install.sh [--bin-dir DIR] --sha256 HEX --archive PATH
  install.sh [--bin-dir DIR] --sha256 HEX --url HTTPS_URL
  install.sh [--bin-dir DIR] --uninstall

Default bin directory is ~/.local/bin. Use a trusted SHA-256 value.
USAGE
}

fail() {
    printf 'ferrumdock install: %s\n' "$*" >&2
    exit 1
}

archive=
url=
checksum=
bin_dir=
uninstall=false
while (( $# )); do
    case "$1" in
        --archive|--url|--sha256|--bin-dir)
            (( $# >= 2 )) && [[ -n $2 ]] || fail "$1 requires a value"
            case "$1" in
                --archive) [[ -z $archive ]] || fail "duplicate $1"; archive=$2 ;;
                --url) [[ -z $url ]] || fail "duplicate $1"; url=$2 ;;
                --sha256) [[ -z $checksum ]] || fail "duplicate $1"; checksum=$2 ;;
                --bin-dir) [[ -z $bin_dir ]] || fail "duplicate $1"; bin_dir=$2 ;;
            esac
            shift 2
            ;;
        --uninstall) uninstall=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) fail "unknown argument: $1" ;;
    esac
done

bin_dir=${bin_dir:-${HOME:?HOME is required for the default bin directory}/.local/bin}
[[ $bin_dir == /* ]] || fail "--bin-dir must be an absolute path"
destination=$bin_dir/ferrumdock
managed_name=.ferrumdock-bin
managed=$bin_dir/$managed_name
candidate_dir=
stage_dir=

cleanup() {
    if [[ -n $stage_dir ]]; then
        if ! managed_link && [[ ! -L $managed && $managed -ef $stage_dir/ferrumdock ]]; then
            rm -f -- "$managed"
        fi
        rm -rf -- "$stage_dir"
    fi
    if [[ -n $candidate_dir ]]; then
        rm -rf -- "$candidate_dir"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

managed_link() {
    [[ -L $destination && $(readlink -- "$destination") == "$managed_name" ]]
}

discard_interrupted_install() (
    local stage staged
    local -a entries
    [[ -f $managed && ! -L $managed ]] || return 1
    shopt -s nullglob dotglob
    # An interrupted first publication leaves the staged inode linked twice.
    for stage in "$bin_dir"/.ferrumdock-stage.*; do
        [[ ${stage##*/} =~ ^\.ferrumdock-stage\.[A-Za-z0-9]{8}$ ]] || continue
        [[ -d $stage && ! -L $stage && -O $stage && $(stat -c %a -- "$stage") == 700 ]] || continue
        staged=$stage/ferrumdock
        entries=("$stage"/*)
        [[ ${#entries[@]} == 1 && ${entries[0]} == "$staged" ]] || continue
        [[ -f $staged && ! -L $staged && -x $staged && $staged -ef $managed ]] || continue
        rm -- "$managed" "$staged" || return 1
        rmdir -- "$stage" || return 1
        return 0
    done
    return 1
)

lock_bin_dir() {
    exec 9<"$bin_dir"
    flock -x 9
}

if "$uninstall"; then
    [[ -z $archive && -z $url && -z $checksum ]] || fail "--uninstall takes only --bin-dir"
    [[ -d $bin_dir ]] || exit 0
    lock_bin_dir
    if [[ -e $destination || -L $destination ]]; then
        managed_link || fail "refusing to remove unmanaged $destination"
    fi
    if [[ -e $managed || -L $managed ]]; then
        if managed_link && [[ -f $managed && ! -L $managed ]]; then
            rm -- "$managed"
        else
            discard_interrupted_install || fail "unexpected file at $managed"
        fi
    fi
    if managed_link; then
        rm -- "$destination"
    fi
    printf 'FerrumDock installation removed from %s\n' "$bin_dir"
    exit 0
fi

export LC_ALL=C
unset TAR_OPTIONS
[[ $checksum =~ ^[0-9a-fA-F]{64}$ ]] || fail "--sha256 requires 64 hexadecimal digits"
if [[ -n $archive && -z $url ]]; then
    [[ -f $archive ]] || fail "expected a regular local archive"
elif [[ -z $archive && $url == https://* ]]; then
    command -v curl >/dev/null || fail "curl is required for --url"
else
    fail "provide either --archive or an HTTPS --url"
fi

candidate_dir=$(mktemp -d)
if [[ -n $archive ]]; then
    cp -- "$archive" "$candidate_dir/archive.tar.gz"
else
    curl -q --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --connect-timeout 15 --max-time 600 --output "$candidate_dir/archive.tar.gz" -- "$url"
fi
actual=$(sha256sum < "$candidate_dir/archive.tar.gz")
[[ ${actual%% *} == "${checksum,,}" ]] || fail "archive SHA-256 mismatch"

# Inspect one exact member and stream its bytes to a private file. Archive
# paths, links, ownership and permissions are never applied to the filesystem.
member=
listing=$(tar --list --verbose --gzip --numeric-owner --quoting-style=escape \
    --file "$candidate_dir/archive.tar.gz" -- ferrumdock) || fail "archive has no ferrumdock member"
if [[ $listing == *$'\n'* ]]; then
    fail "archive contains more than one ferrumdock member"
fi
read -r mode _ _ _ _ member <<< "$listing"
[[ $mode == -* && $member == ferrumdock ]] || fail "expected one regular ferrumdock member"
candidate=$candidate_dir/ferrumdock
tar --extract --to-stdout --gzip --file "$candidate_dir/archive.tar.gz" -- ferrumdock > "$candidate"
mkdir -p -- "$bin_dir"
lock_bin_dir
if [[ -e $destination || -L $destination ]]; then
    managed_link || fail "refusing to replace unmanaged $destination"
fi
if [[ -e $managed || -L $managed ]]; then
    if managed_link; then
        [[ -f $managed && ! -L $managed ]] || fail "unexpected file at $managed"
    else
        discard_interrupted_install || fail "unexpected file at $managed"
    fi
fi

stage_dir=$(mktemp -d -- "$bin_dir/.ferrumdock-stage.XXXXXXXX")
staged=$stage_dir/ferrumdock
install -m 0755 -- "$candidate" "$staged"
"$staged" status || fail "the packaged executable failed its status check"

if managed_link && cmp -s -- "$staged" "$managed"; then
    printf 'FerrumDock already installed at %s\n' "$destination"
    exit 0
fi

if managed_link; then
    mv -fT -- "$staged" "$managed"
else
    ln -T -- "$staged" "$managed"
    ln -sT -- "$managed_name" "$destination"
fi
printf 'FerrumDock installed at %s\n' "$destination"
