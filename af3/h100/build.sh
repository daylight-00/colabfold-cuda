#!/usr/bin/env bash
# Build each H100 server from its own source and cpp gitlink, or stage the measured pair.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${1:-"$repo/work/h100"}
if (( $# > 1 && $# != 4 )) || [[ -e "$out" || -L "$out" ]]; then
  echo "Usage: bash af3/h100/build.sh [new-directory [measured-af3 measured-rf3 featuriser]]" >&2
  exit 2
fi
mkdir -p "$(dirname "$out")"
tmp=$(mktemp -d "$out.tmp.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/dist"
cp "$here"/{cf-h100.json,serve.py} "$tmp/dist/"

if (( $# == 4 )); then
  install -m 755 "$2" "$tmp/dist/cf-h100-af3"
  install -m 755 "$3" "$tmp/dist/cf-h100-rf3"
  install -m 755 "$4" "$tmp/dist/af3-featurise"
  (cd "$tmp/dist" && sha256sum -c - <<'SUMS'
e15b2c1fb683384521296134126169e7d4702ee349d1c36b857b3f4319795b7a  cf-h100-af3
fb71a8f198bd695be644e1f230fda7b701e67f93208128fc7469b2673d9a31de  cf-h100-rf3
SUMS
  )
else
  [[ -e "$repo/cpp/.git" ]] || { echo "Initialize the cpp submodule first" >&2; exit 1; }
  for family in af3 rosettafold3; do
    read -r rev name < <(python3 -c 'import json,sys
m=json.load(open(sys.argv[1]))[sys.argv[2]]; print(m["commit"],m["binary"])' "$here/cf-h100.json" "$family")
    cpp=$(git -C "$repo" rev-parse "$rev:cpp")
    src="$tmp/$name"
    mkdir -p "$src/cpp"
    git -C "$repo" archive "$rev" | tar -xf - -C "$src"
    git -C "$repo/cpp" archive "$cpp" | tar -xf - -C "$src/cpp"
    echo "Building $name from $rev (cpp $cpp)"
    (cd "$src" && bash build.sh af3 --archs=90a)
    cp "$src/cf-af3" "$tmp/dist/$name"
    if [[ "$family" == rosettafold3 ]]; then
      cp -L "$src/cpp/featurise/af3-featurise" "$tmp/dist/af3-featurise"
    fi
  done
fi
(cd "$tmp/dist" && sha256sum cf-h100-af3 cf-h100-rf3 af3-featurise cf-h100.json > SHA256SUMS)
mv -T "$tmp/dist" "$out"
