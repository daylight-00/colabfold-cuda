#!/usr/bin/env bash
# Offline pure-CPU test for build.sh argument handling, CPU-only featurise mode, and rfd4p probe failure handling.
# Runs in an isolated temp directory with stubbed g++/nvcc (no GPU or CUDA toolkit required).
set -euo pipefail

BUILD_SH="${1:-$(cd "$(dirname "$0")/.." && pwd)/build.sh}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
tr -d '\r' < "$BUILD_SH" > "$TMP/clean_build.sh"
bash -n "$TMP/clean_build.sh"

make_sandbox() {
  local root="$1"
  mkdir -p "$root/cpp/featurise" "$root/cpp/rfd4p/featurise" "$root/cpp/rfd4p/src" "$root/bin"
  # Keep every sandbox offline.
  printf '%s\n' '#!/bin/sh' 'exit 1' > "$root/bin/nvidia-smi"
  chmod +x "$root/bin/nvidia-smi"
  touch "$root/cpp/featurise/featurise.cpp" "$root/cpp/featurise/standalone.cpp" \
        "$root/cpp/featurise/a.h" "$root/cpp/featurise/a.inc" \
        "$root/cpp/rfd4p/featurise/featurise.cpp" "$root/cpp/rfd4p/featurise/a.h" \
        "$root/cpp/rfd4p/featurise/a.inc" "$root/cpp/rfd4p/featurise/assign-probe.cpp" \
        "$root/cpp/rfd4p/featurise/superpose-probe.cpp" \
        "$root/cpp/rfd4p/src/assign.h" "$root/cpp/rfd4p/src/superpose.h" \
        "$root/cpp/rfd4p/src/schedule.h" "$root/cpp/rfd4p/src/metrics_tags.h"
  # Redirect the old marker to the temp sandbox so we never touch /tmp/localfold-cuda-build.
  sed "s|/tmp/localfold-cuda-build|$root/build-marker|g" "$TMP/clean_build.sh" > "$root/build.sh"
  chmod +x "$root/build.sh"
}

# 1. CPU-only `build.sh featurise` with no nvcc on PATH must succeed with zero nvcc errors on stderr.
SB1="$TMP/sb1"
make_sandbox "$SB1"
cat > "$SB1/bin/g++" <<'EOF'
#!/usr/bin/env bash
bindir="$(dirname "$0")"
for arg in "$@"; do
  case "$arg" in
    */standalone.o.standalone_part2.o) echo "linked a stale part" >&2; exit 1 ;;
    */standalone_tools.cpp)
      echo compile >> "$bindir/host.calls"
      [ ! -f "$bindir/host.fail" ] || exit 1 ;;
    */standalone_part1.cpp)
      [[ " $* " == *" -c "* && " $* " != *" -DLF_FEAT_PART"* ]] || exit 1
      [ ! -f "$bindir/part.fail" ] || exit 1
      echo part >> "$bindir/host.calls" ;;
    */tool_main.cpp)
      dir="$(dirname "$arg")"
      [ -f "$dir/standalone.o" ] && [ -s "$dir/standalone.o.stamp" ] || exit 1
      [[ " $* " == *" $dir/standalone.o "* ]] || exit 1
      echo link >> "$bindir/host.calls" ;;
  esac
done
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB1/bin/g++"
# Neither header is in the featuriser glob. The compiler skips the UTF-8 BOM.
printf '\357\273\277#include "../first.h"\r\n#include "../tail.h"' > "$SB1/cpp/featurise/featurise.cpp"
touch "$SB1/cpp/first.h" "$SB1/cpp/tail.h"
err1="$SB1/stderr.txt"
PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise 2>"$err1"
if grep -q "nvcc" "$err1"; then
  echo "FAIL: CPU-only build.sh featurise emitted nvcc error: $(cat "$err1")" >&2
  exit 1
fi

stamp="$SB1/cpp/featurise/featurise.stamp"
before="$(cat "$stamp")"
echo '// edited' > "$SB1/cpp/tail.h"
PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise
[ "$(cat "$stamp")" != "$before" ] || { echo "FAIL: missed final include without a newline" >&2; exit 1; }

before="$(cat "$stamp")"
echo '// edited' > "$SB1/cpp/first.h"
PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise
[ "$(cat "$stamp")" != "$before" ] || { echo "FAIL: missed first include after a UTF-8 BOM" >&2; exit 1; }

# A valid featuriser stamp can outlive either probe.
for probe in assign-probe superpose-probe; do
  exe="$SB1/cpp/rfd4p/featurise/$probe"
  rm "$exe"
  PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise
  [ -x "$exe" ] || { echo "FAIL: did not restore $probe" >&2; exit 1; }
done

# When cpp supplies the shared implementation, build it once and link the small tool entry against it.
host="$SB1/cpp/featurise"
echo '// the shared implementation' > "$host/standalone_tools.cpp"   # (not empty: the stamp is of the contents)
echo '// the tools' > "$host/tool_main.cpp"
host_build() { PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise; }
trace="$SB1/bin/host.calls"
host_build
[ "$(cat "$trace")" = $'compile\nlink' ] || { echo "FAIL: shared object and tool build order" >&2; exit 1; }
: > "$trace"
host_build
[ ! -s "$trace" ] || { echo "FAIL: cold work on an unchanged shared build" >&2; exit 1; }
rm "$host/featurise"
host_build
[ "$(cat "$trace")" = link ] || { echo "FAIL: unnecessarily rebuilt the tool's object" >&2; exit 1; }
: > "$trace"
echo '// edited' >> "$host/standalone_tools.cpp"
touch "$SB1/bin/host.fail"
if host_build; then echo "FAIL: ignored a failed shared object" >&2; exit 1; fi
[ "$(cat "$trace")" = compile ] || { echo "FAIL: linked a stale object" >&2; exit 1; }
rm "$SB1/bin/host.fail"
: > "$trace"
host_build
[ "$(cat "$trace")" = $'compile\nlink' ] || { echo "FAIL: failed shared build did not recover" >&2; exit 1; }
# With further parts (cpp/featurise/feat_parts.h) every one is compiled, then all are joined; a failed one fails the build.
: > "$trace"
echo '// one part' > "$host/standalone_part1.cpp"
touch "$SB1/bin/part.fail"
if host_build; then echo "FAIL: ignored a failed part" >&2; exit 1; fi
rm "$SB1/bin/part.fail"
# A previous build can leave an object for a part that no longer exists.
stale="$host/standalone.o.standalone_part2.o"
echo old > "$stale"
: > "$trace"
host_build
[ "$(sort "$trace")" = $'compile\nlink\npart' ] || { echo "FAIL: parts of the shared object" >&2; exit 1; }
[ "$(cat "$stale")" = old ] || { echo "FAIL: removed an unrelated object" >&2; exit 1; }
rm "$stale"
if compgen -G "$host/standalone.o.*.o" > /dev/null; then echo "FAIL: left the parts' objects" >&2; exit 1; fi

# 2. Failure compiling assign-probe.cpp must fail `build.sh featurise` rather than being swallowed.
SB2="$TMP/sb2"
make_sandbox "$SB2"
cat > "$SB2/bin/g++" <<'EOF'
#!/usr/bin/env bash
out=""
for arg in "$@"; do
  case "$arg" in *assign-probe.cpp) echo "simulated probe error" >&2; exit 1 ;; esac
done
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB2/bin/g++"
if PATH="$SB2/bin:/usr/bin:/bin" bash "$SB2/build.sh" featurise >/dev/null 2>&1; then
  echo "FAIL: assign-probe compile failure was silently swallowed" >&2
  exit 1
fi

# 3. `--archs="75 80 "` (trailing space) and `--archs="75 90a"` must emit valid portable PTX targets.
SB3="$TMP/sb3"
make_sandbox "$SB3"
mkdir -p "$SB3/af3/src" "$SB3/ef2/src" "$SB3/cpp/af3/src" "$SB3/cpp/bioemu2/src" "$SB3/plm"
touch "$SB3/af3/src/af3.cu" "$SB3/af3/src/a.cuh" "$SB3/af3/src/a.h" \
      "$SB3/ef2/src"/trioutin16{.h,_tu.cu} \
      "$SB3/ef2/src/a.inc" "$SB3/ef2/src/triin90.cuh" "$SB3/ef2/src/pair90.cuh" "$SB3/ef2/src/atomffn90.cuh" \
      "$SB3/cpp/a.h" "$SB3/cpp/af3/src/a.cuh" "$SB3/cpp/bioemu2/src/a.h" "$SB3/plm/a.cuh"
cp "$SB1/bin/g++" "$SB3/bin/g++"
cat > "$SB3/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = "--version" ]; then
  echo "Cuda compilation tools, release 12.8, V12.8.0"
  exit 0
fi
echo "NVCC_ARGS: $*" >> "$(dirname "$0")/nvcc.log"
[ ! -e "$(dirname "$0")/slow" ] || sleep 1
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB3/bin/nvcc"

# All ports and the host compiler share a single budget. Trace the actual overlap at the compiler boundary.
SB5="$TMP/sb5"
cp -R "$SB3" "$SB5"; make_sandbox "$SB5"
touch "$SB5"/{af3,ef2}/src/{kshard1_tu,kshard2_tu,flash90_4x4_8_tu,light}.cu \
      "$SB5"/ef2/src/ef2.cu "$SB5"/af3/src/glu256_80_tu.cu
mkdir -p "$SB5/proc/self" "$SB5/mem/team/job"
sed -i "s|build_memory_mib /proc|build_memory_mib \"$SB5/proc\"|" "$SB5/build.sh"
echo 'MemAvailable: 67108864 kB' > "$SB5/proc/meminfo"
echo '0::/team/job' > "$SB5/proc/self/cgroup"
echo "1 1 0:1 / $SB5/mem rw - cgroup2 cgroup rw" > "$SB5/proc/self/mountinfo"
echo max > "$SB5/mem/team/job/memory.max"
echo 0 > "$SB5/mem/team/job/memory.current"
echo 8589934592 > "$SB5/mem/team/memory.max"
echo 2147483648 > "$SB5/mem/team/memory.current"
printf '#!/bin/sh\necho 8\n' > "$SB5/bin/nproc"
cat > "$SB5/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = --version ]; then echo 'release 12.8, V12.8.0'; exit 0; fi
d="$(dirname "$0")"
src=link; out=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift ;;
    *.cu|*.cpp) src="${1##*/}" ;;
  esac
  shift
done
[ -n "$out" ] || exit 1
case "$src" in
  ef2.cu) mib=10240 ;;
  af3.cu|kshard*.cu|standalone.cpp|featurise.cpp) mib=4608 ;;
  flash90_4x4*) mib=2048 ;;
  *) mib=1024 ;;
esac
# Keep each trace event a single append, including g++ and the final links.
echo "+ $mib $src" >> "$d/events"
sleep 0.12
echo "- $mib $src" >> "$d/events"
if [ -f "$d/fail" ] && [ "$src" = kshard1_tu.cu ]; then exit 1; fi
: > "$out"; chmod +x "$out"
EOF
cp "$SB5/bin/nvcc" "$SB5/bin/g++"
chmod +x "$SB5"/bin/{g++,nvcc,nproc}
budget_build() {
  rm -f "$SB5"/cf-* "$SB5"/cpp/featurise/{featurise,standalone.o}
  : > "$SB5/bin/events"
  PATH="$SB5/bin:/usr/bin:/bin" timeout 30 bash "$SB5/build.sh" --archs=89 af3 ef2 "$@" > "$SB5/out" 2>&1
}
check_budget() {
  awk -v cap="$1" -v mem="$2" -v least="$3" '
    { delta=($1=="+" ? 1 : -1); running+=delta; used+=delta*$2; seen[$3]=1
      if (running>peak) peak=running
      if (running>cap || (running>1 && used>mem) || running<0 || used<0) bad=1 }
    END { if (bad || running || used || peak<least || !seen["af3.cu"] || !seen["ef2.cu"] || !seen["standalone.cpp"]) exit 1 }
  ' "$SB5/bin/events" || { echo "FAIL: global build budget ($*)" >&2; cat "$SB5/bin/events" >&2; exit 1; }
  if compgen -G "$SB5/.jobs.*" >/dev/null; then echo "FAIL: leaked job pool" >&2; exit 1; fi
}
budget_build; check_budget 8 6144 1
budget_build --jobs=2; check_budget 2 99999 2
# A v1 controller mounted below its hierarchy root. No headroom still permits one job.
echo '2:memory:/tenant/team/job' > "$SB5/proc/self/cgroup"
echo "1 1 0:1 /tenant $SB5/mem rw - cgroup cgroup rw,memory" > "$SB5/proc/self/mountinfo"
echo 1073741824 > "$SB5/mem/team/job/memory.limit_in_bytes"
echo 1073741824 > "$SB5/mem/team/job/memory.usage_in_bytes"
budget_build; check_budget 1 0 1
touch "$SB5/bin/fail"
rc=0; budget_build --jobs=1 || rc=$?
[ "$rc" = 1 ] || { echo "FAIL: compiler failure returned $rc or blocked the queue" >&2; exit 1; }
check_budget 1 0 1
rm "$SB5/bin/fail"
for bad in 0 -1 '' 1.5 3x; do
  if budget_build "--jobs=$bad" || [ -s "$SB5/bin/events" ]; then echo "FAIL: accepted --jobs=$bad" >&2; exit 1; fi
done

PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 80 " af3 >/dev/null 2>&1
if grep -q "compute_," "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_80,code=compute_80" "$SB3/bin/nvcc.log"; then
  echo "FAIL: trailing space in --archs broke gencode: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi

# A searchable directory can pass -x with a matching stamp. Neither mv nor ln
# should install anything inside a directory occupying an output name.
for dest in "$SB3"/{cf-af3,cpp/featurise/{featurise,fetch-weights,standalone.o},cpp/rfd4p/featurise/assign-probe}; do
  mv "$dest" "$dest.saved"
  mkdir "$dest"
  echo keep > "$dest/featurise"
  if PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 80 " af3 >/dev/null 2>&1; then
    echo "FAIL: accepted a directory at $dest" >&2; exit 1
  fi
  grep -qx keep "$dest/featurise"
  rm "$dest/featurise"
  rmdir "$dest"
  mv "$dest.saved" "$dest"
done

: > "$SB3/bin/nvcc.log"
rm -f "$SB3/cf-af3" "$SB3/cf-af3.arch"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 90a" af3 >/dev/null 2>&1
if grep -q "code=compute_90a" "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_90,code=compute_90" "$SB3/bin/nvcc.log"; then
  echo "FAIL: --archs=75 90a emitted non-portable PTX: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi

# A newline separates targets just like a space. Later lines must also be validated.
: > "$SB3/bin/nvcc.log"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs=$'75\n80' af3 >/dev/null 2>&1
if ! grep -q 'code=sm_75' "$SB3/bin/nvcc.log" || ! grep -q 'code=sm_80' "$SB3/bin/nvcc.log" ||
   ! grep -q 'code=compute_80' "$SB3/bin/nvcc.log"; then
  echo "FAIL: multiline --archs dropped a target" >&2
  exit 1
fi
if PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs=$'75\nbad' af3 >/dev/null 2>&1; then
  echo "FAIL: accepted an invalid target on the second line" >&2
  exit 1
fi

# 4. A card's own build and `--archs=90a` share the name sm_90a but not the flags: asking for the second after the first
# must compile again, and asking twice must not.
cat > "$SB3/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
echo 9.0
EOF
chmod +x "$SB3/bin/nvidia-smi"
build3() { : > "$SB3/bin/nvcc.log"; PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" "$@" af3 >/dev/null 2>&1; }
# CUDA 13 passes nvcc's --split-compile 1 on to ptxas after -Xptxas, making the assembler serial.
# Test both compilation commands and the link, with and without assembler support.
touch "$SB3/af3/src/side.cu"
build3
if grep -q -- 'split-compile' "$SB3/bin/nvcc.log"; then echo "FAIL: split option without ptxas support" >&2; exit 1; fi
printf '%s\n' '#!/usr/bin/env bash' 'echo "--split-compile"' > "$SB3/bin/ptxas"
chmod +x "$SB3/bin/ptxas"
build3
awk '
  / -c / {
    n++
    if (!sub(/ -Xptxas --split-compile=0 /, " ")) bad=1
  }
  /split-compile/ { bad=1 }
  END { exit (n != 2 || bad) }
' "$SB3/bin/nvcc.log" || { echo "FAIL: expected only the ptxas split option on both compiles" >&2; exit 1; }
rm -f "$SB3/bin/ptxas" "$SB3/af3/src/side.cu"
build3
build3 --archs=90a
grep -q "code=compute_90" "$SB3/bin/nvcc.log" || { echo "FAIL: --archs=90a after a native sm_90a build kept the native binary" >&2; exit 1; }
build3 --archs=90a
if grep -q "NVCC_ARGS" "$SB3/bin/nvcc.log"; then echo "FAIL: the same build twice compiled twice" >&2; exit 1; fi

# A toolkit upgrade in place can leave every path and ptxas option unchanged.
sed -i 's/V12.8.0/V12.8.1/' "$SB3/bin/nvcc"
build3 --archs=90a
grep -q -- '-c src/af3.cu' "$SB3/bin/nvcc.log" || { echo "FAIL: old executable after nvcc upgrade" >&2; exit 1; }
build3 --archs=90a
[ ! -s "$SB3/bin/nvcc.log" ] || { echo "FAIL: rebuilt again with the same nvcc" >&2; exit 1; }

# Hide even a system nvcc. A stamped binary still works, but adding a fresh port must
# report the missing compiler before g++ rebuilds the missing standalone object.
(
  mkdir "$SB3/no-cuda"
  for tool in bash dirname head tr readlink sed sort cat sha256sum cut ln rm mv chmod uname mktemp flock sleep; do
    ln -s "$(command -v "$tool")" "$SB3/no-cuda/$tool"
  done
  ln -s "$SB3/bin/g++" "$SB3/no-cuda/g++"
  export PATH="$SB3/no-cuda"
  bash "$SB3/build.sh" --archs=90a af3 >/dev/null
  rm "$SB3/cpp/featurise/standalone.o"
  if bash "$SB3/build.sh" --archs=90a af3 plm 2>"$SB3/err"; then
    echo "FAIL: a fresh port built without nvcc" >&2; exit 1
  fi
  if [[ $(cat "$SB3/err") != *"nvcc not found"* || -e "$SB3/cpp/featurise/standalone.o" ]]; then
    echo "FAIL: expected missing nvcc before host compilation" >&2; exit 1
  fi
)

# Without nvcc we cannot probe ptxas. Reuse its split build, but still check the source hash.
printf '%s\n' '#!/bin/sh' 'echo "--split-compile"' > "$SB3/bin/ptxas"
chmod +x "$SB3/bin/ptxas"
build3 --archs=90a
rm "$SB3/bin/ptxas"
PATH="$SB3/no-cuda" bash "$SB3/build.sh" --archs=90a af3 >/dev/null ||
  { echo "FAIL: lost a stamped ptxas split build without nvcc" >&2; exit 1; }
echo '// edit' >> "$SB3/af3/src/af3.cu"
if PATH="$SB3/no-cuda" bash "$SB3/build.sh" --archs=90a af3 >/dev/null 2>&1; then
  echo "FAIL: reused a stale split build without nvcc" >&2; exit 1
fi

# On a mixed host CUDA device zero can be the second card. Stub the host
# compiler's probe output here so no real driver is consulted.
mv "$SB3/bin/g++" "$SB3/bin/g++-stub"
mv "$SB3/bin/nvidia-smi" "$SB3/bin/nvidia-smi-stub"
cat > "$SB3/bin/g++" <<'EOF'
#!/usr/bin/env bash
case " $* " in
  *"/dev/cuda_device0.cpp "*)
    if [ -n "${WANT_INCLUDE:-}" ]; then
      [[ " $* " == *" -I$WANT_INCLUDE "* ]] || exit 1
    fi
    printf '%s\n' '#!/bin/sh' '[ "$CUDA_VISIBLE_DEVICES" = 1 ] || exit 1' 'echo 89' > "${!#}"
    chmod +x "${!#}" ;;
  *) exec "$(dirname "$0")/g++-stub" "$@" ;;
esac
EOF
printf '%s\n' '#!/bin/sh' 'echo 9.0' 'echo 8.9' > "$SB3/bin/nvidia-smi"
chmod +x "$SB3/bin/g++" "$SB3/bin/nvidia-smi"
CUDA_VISIBLE_DEVICES=1 build3
grep -q -- '-arch=sm_89' "$SB3/bin/nvcc.log" || { echo "FAIL: native build chose the wrong GPU" >&2; exit 1; }
if CUDA_VISIBLE_DEVICES=-1 build3; then echo "FAIL: guessed after a failed probe" >&2; exit 1; fi
CUDA_VISIBLE_DEVICES=-1 build3 --archs=90a
# A toolkit may only install headers under targets. Prefer the explicit toolkit.
inc="$SB3/CUDA Toolkit/targets/$(uname -m)-linux/include"
mkdir -p "$inc" "$SB3/include"
touch "$inc/cuda.h" "$SB3/include/cuda.h"
CUDA_VISIBLE_DEVICES=1 WANT_INCLUDE="$inc" build3 "--cuda-home=$SB3/CUDA Toolkit" ||
  { echo "FAIL: mixed GPU probe missed target cuda.h" >&2; exit 1; }
mv "$SB3/bin/g++-stub" "$SB3/bin/g++"
mv "$SB3/bin/nvidia-smi-stub" "$SB3/bin/nvidia-smi"

# 5. A stamp that cannot be written must not leave the old stamp beside the new binary (native, then 90a without its
# stamp, then native again: the last must compile).
build3
cat > "$SB3/bin/mv" <<'EOF'
#!/usr/bin/env bash
/usr/bin/mv "$@" || exit 1
case "$*" in *cf-af3.building*) exit 1 ;; esac     # (stopped between the rename and the stamp)
EOF
chmod +x "$SB3/bin/mv"
build3 --archs=90a && { echo "FAIL: an interrupted build reported success" >&2; exit 1; }
rm -f "$SB3/bin/mv"
build3
grep -q "NVCC_ARGS" "$SB3/bin/nvcc.log" || { echo "FAIL: an old stamp survived beside a newer binary" >&2; exit 1; }

# 6. A header the featuriser reaches outside its own folder rebuilds the object the ports link; nothing changed rebuilds nothing.
echo '#include "../structure.h"' > "$SB3/cpp/featurise/reach.h"
echo '#include "reach.h"' > "$SB3/cpp/featurise/standalone.cpp"; echo "// one" > "$SB3/cpp/structure.h"
build3; before="$(cat "$SB3/cpp/featurise/standalone.o.stamp")"
build3; [ "$(cat "$SB3/cpp/featurise/standalone.o.stamp")" = "$before" ] || { echo "FAIL: an unchanged featuriser was rebuilt" >&2; exit 1; }
echo "// two" > "$SB3/cpp/structure.h"
build3; [ "$(cat "$SB3/cpp/featurise/standalone.o.stamp")" != "$before" ] || { echo "FAIL: editing cpp/structure.h left the featuriser's object stale" >&2; exit 1; }

# Standalone tests are not linked into either featuriser or the CUDA ports.
mkdir -p "$SB3/rfd4p/src"
touch "$SB3/rfd4p/src/rfd4p.cu"
build3 rfd4p
rf="$SB3/cpp/rfd4p/featurise"
stamps=("$SB3/cpp/featurise/standalone.o.stamp" "$rf/rfd4p-featurise.stamp")
before="$(cat "${stamps[@]}")"
echo '// test only' > "$SB3/cpp/featurise/input_test.cpp"
echo '// test only' > "$rf/assign_test.cpp"
build3 rfd4p
[ ! -s "$SB3/bin/nvcc.log" ] && [ "$(cat "${stamps[@]}")" = "$before" ] ||
  { echo "FAIL: unrelated tests invalidated a build" >&2; exit 1; }
before="$(cat "$rf/rfd4p-featurise.stamp")"
echo '// changed' >> "$rf/superpose-probe.cpp"
build3 rfd4p
[ "$(cat "$rf/rfd4p-featurise.stamp")" != "$before" ] || { echo "FAIL: missed probe edit" >&2; exit 1; }

# 7. A port named twice is built once (the compiler held for a second, so a second build would start before the first is done).
touch "$SB3/bin/slow"
echo "// changed" > "$SB3/af3/src/af3.cu"
build3 --archs=80 af3
[ "$(grep -c -- "-c src/af3.cu" "$SB3/bin/nvcc.log")" = 1 ] || { echo "FAIL: a port named twice was not built once" >&2; exit 1; }

# 8. Lose both the standalone stamp and its failure marker after the object
# rename. The port must report failure without linking or waiting indefinitely.
rm -f "$SB3/bin/slow" "$SB3/cpp/featurise/standalone.o.stamp"
cat > "$SB3/bin/mv" <<'EOF'
#!/usr/bin/env bash
/usr/bin/mv "$@" || exit 1
case "$2" in */standalone.o) mkdir "$2.stamp" ;; esac
EOF
chmod +x "$SB3/bin/mv"
: > "$SB3/bin/nvcc.log"
rc=0
PATH="$SB3/bin:/usr/bin:/bin" timeout 10 bash "$SB3/build.sh" --archs=90a af3 >/dev/null 2>&1 || rc=$?
if [ "$rc" != 1 ] || ! grep -q 'FAILED af3: no featuriser object' "$SB3/build.log" ||
   grep -q 'cf-af3.building' "$SB3/bin/nvcc.log"; then
  echo "FAIL: expected a prompt link failure on a missing host stamp (exit $rc)" >&2
  exit 1
fi

# 9. Make publication race the first link check. Hold the rename until the
# reader sees no stamp, then return that miss only once the producer has exited.
host="$SB3/cpp/featurise/standalone.o"
rmdir "$host.stamp"
rm -f "$host"
cat > "$SB3/bin/mv" <<'EOF'
#!/usr/bin/env bash
if [[ $2 == */standalone.o ]]; then
  echo "$PPID" > "$2.stamp.pid"
  until [ -f "$2.stamp.read" ]; do sleep 0.01; done
fi
exec /usr/bin/mv "$@"
EOF
cat > "$SB3/bin/cat" <<'EOF'
#!/usr/bin/env bash
if [[ $1 == */standalone.o.stamp && ! -e $1 ]]; then
  touch "$1.read"
  until [ -s "$1.pid" ]; do sleep 0.01; done
  read -r writer < "$1.pid"
  while kill -0 "$writer" 2>/dev/null; do sleep 0.01; done
  exit 1
fi
exec /usr/bin/cat "$@"
EOF
chmod +x "$SB3/bin/cat"
: > "$SB3/bin/nvcc.log"
if ! PATH="$SB3/bin:/usr/bin:/bin" timeout 10 bash "$SB3/build.sh" --archs=90a af3 >/dev/null 2>&1 ||
   [ ! -f "$host.stamp.read" ] || ! grep -q 'cf-af3.building' "$SB3/bin/nvcc.log"; then
  echo "FAIL: missed the stamp published during the first link check" >&2
  exit 1
fi

# 10. --incremental: per-object stamps must rebuild exactly the units an edit reaches, and nothing else.
#    The stub nvcc honours -MD, so the dependency list under test is the compiler's own, not a guess.
SB4="$TMP/sb4"
unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
make_sandbox "$SB4"
mkdir -p "$SB4/af3/src" "$SB4/ef2/src" "$SB4/cpp/af3/src" "$SB4/cpp/bioemu2/src" "$SB4/plm"
printf '// shared\n'                                 > "$SB4/af3/src/shared.cuh"
printf '// only one\n'                               > "$SB4/af3/src/only_one.cuh"
printf '#include "shared.cuh"\n'                     > "$SB4/af3/src/af3.cu"
printf '#include "shared.cuh"\n#include "only_one.cuh"\n' > "$SB4/af3/src/tu_one.cu"
printf '#include "shared.cuh"\n'                     > "$SB4/af3/src/tu_two.cu"
touch "$SB4/af3/src/a.h" \
      "$SB4/ef2/src"/trioutin16{.h,_tu.cu} \
      "$SB4/ef2/src/a.inc" "$SB4/ef2/src/triin90.cuh" "$SB4/ef2/src/pair90.cuh" "$SB4/ef2/src/atomffn90.cuh" \
      "$SB4/cpp/a.h" "$SB4/cpp/af3/src/a.cuh" "$SB4/cpp/bioemu2/src/a.h" "$SB4/plm/a.cuh"
cp "$SB1/bin/g++" "$SB4/bin/g++"
cat > "$SB4/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
set -eu
if [ "${1:-}" = "--version" ]; then echo "Cuda compilation tools, release 12.8, V12.8.0"; exit 0; fi
echo "NVCC_ARGS: $*" >> "$(dirname "$0")/nvcc.log"
out="" src="" mf="" mt="" dep="" link="" hdr="" inc="" has_b=""
if [ "${NVCC_PREPEND_FLAGS-}" = -DB=2 ] || [ "${NVCC_APPEND_FLAGS-}" = -DB=2 ]; then has_b=1; fi
while [ $# -gt 0 ]; do
  case "$1" in
    -DB=2) has_b=1 ;;
    -I*) inc="${1#-I}" ;;
    -o) out="$2"; shift ;;
    -c) src="$2"; shift ;;
    -M) dep=1; src="$2"; shift ;;
    -MF) mf="$2"; shift ;;
    -MT) mt="$2"; shift ;;
    *cf-af3.tu_one.o) link="$1" ;;
  esac
  shift
done
if [ -z "$dep" ] && [ "${src##*/}" = tu_one.cu ] && [ -n "${STUB_EDIT_OPTIONS:-}" ]; then
  echo -DB=2 > options
fi
if [ -n "$link" ]; then cat "$link" > "$out"; chmod +x "$out"; exit 0; fi
if [ -z "$dep" ] && [ "${src##*/}" = "${NVCC_STUB_FAIL:-none}" ]; then
  printf 'partial\n' > "$out"; exit 1
fi
if grep -q '^#include <overlay.cuh>' "$src"; then
  hdr="${CPATH%%:*}/overlay.cuh"
  if [ "${src##*/}" = af3.cu ]; then hdr="${CPATH%%:*}/./overlay.cuh"; fi
  if [ "${STUB_SAVE:-}" = between ] && [ "${src##*/}" = tu_one.cu ] && [ -n "$dep" ]; then echo after_ > "$hdr"; fi
  [ -f "$hdr" ] || hdr="${CPATH#*:}/overlay.cuh"
  if [ -n "$inc" ] && [ -f "$inc/overlay.cuh" ]; then hdr="$inc/overlay.cuh"; fi
fi
if [ -n "$dep" ] && [ "${src##*/}" = "${STUB_PROBE_FAIL:-none}" ]; then exit 1; fi
if [ -n "$mf" ] && { [ -n "$dep" ] || [ "${src##*/}" != "${STUB_NO_MD:-none}" ]; }; then
  { printf '%s : %s' "${mt:-$out}" "$src"
    d="$(dirname "$src")"
    sed -n 's/^#include "\([^"]*\)".*/\1/p' "$src" | while IFS= read -r h; do
      [ -f "$d/$h" ] && printf ' \\\n  %s' "$d/$h"
    done
    if [ -n "$hdr" ]; then printf ' \\\n  %s' "$hdr"; fi
    printf '\n'
  } > "$mf"
fi
if [ -z "$dep" ]; then
  if [ -n "$has_b" ]; then echo has-b > "$out"
  elif [ -n "$hdr" ]; then cat "$hdr" > "$out"; else printf 'obj %s\n' "$src" > "$out"; fi
  if [ "${STUB_SAVE:-}" = during ] && [ "${src##*/}" = af3.cu ]; then echo after_ > "$hdr"; fi
fi
EOF
chmod +x "$SB4/bin/nvcc"

run4() { : > "$SB4/bin/nvcc.log"; PATH="$SB4/bin:/usr/bin:/bin" bash "$SB4/build.sh" --archs=80 "$@" af3 >/dev/null 2>&1; }
ncomp() { grep -oE -- "-c [^ ]*$1 " "$SB4/bin/nvcc.log" | wc -l | tr -d ' '; }
want4() { # want4 <label> <af3.cu> <tu_one.cu> <tu_two.cu>
  local got="$(ncomp af3.cu)/$(ncomp tu_one.cu)/$(ncomp tu_two.cu)"
  [ "$got" = "$2/$3/$4" ] || { echo "FAIL: $1: compiled af3/tu_one/tu_two = $got, wanted $2/$3/$4" >&2; exit 1; }
}

run4 --incremental                      || { echo "FAIL: --incremental clean build failed" >&2; exit 1; }
want4 "clean --incremental build" 1 1 1
[ -f "$SB4/cf-af3.o" ] || { echo "FAIL: --incremental deleted the objects it must reuse" >&2; exit 1; }
# every object must carry a stamp, or nothing can ever be reused and the whole feature is inert.
# (this is what a depfile-target bug looks like from the outside: objects and depfiles, no stamps)
for o in "$SB4"/cf-af3*.o; do
  [ -f "$o.stamp" ] || { echo "FAIL: --incremental built $o with no $o.stamp, so nothing can be reused" >&2; exit 1; }
done

# A packaging change must invalidate both the driver and all the other CUDA objects.
check_packing() {
  awk -v want="$1" -v skip="$2" '
    / -c / {
      found = 0
      for (i = 1; i <= NF; i++) {
        if ($i == want) found++
        if ($i == skip) bad = 1
      }
      if (found != 1) bad = 1
      count++
    }
    END { exit (bad || !count) }
  ' "$SB4/bin/nvcc.log" || { echo "FAIL: expected only $1 on every compile" >&2; exit 1; }
}
check_packing -Xfatbin=-compress-all --compress-mode=none
run4 --incremental --uncompressed || { echo "FAIL: uncompressed build failed" >&2; exit 1; }
want4 "disable compression" 1 1 1
check_packing --compress-mode=none -Xfatbin=-compress-all
run4 --incremental --uncompressed || { echo "FAIL: uncompressed reuse failed" >&2; exit 1; }
want4 "repeat uncompressed" 0 0 0
run4 --incremental || { echo "FAIL: compressed rebuild failed" >&2; exit 1; }
want4 "restore compression" 1 1 1
check_packing -Xfatbin=-compress-all --compress-mode=none

# Absolute and relative invocations of the same script must share object stamps.
for script in ./build.sh build.sh "$SB4/build.sh"; do
  : > "$SB4/bin/nvcc.log"
  ( cd "$SB4" && PATH="$SB4/bin:/usr/bin:/bin" bash "$script" --archs=80 --incremental af3 >/dev/null )
  want4 "same script invoked as $script" 0 0 0
  [ "$(grep -c ' -M ' "$SB4/bin/nvcc.log")" = 3 ] || { echo "FAIL: skipped dependency checks" >&2; exit 1; }
done
printf '\n# edited\n' >> "$SB4/build.sh"
run4 --incremental
want4 "edited build script" 1 1 1

printf '// only one, edited\n' > "$SB4/af3/src/only_one.cuh"
run4 --incremental                      || { echo "FAIL: incremental rebuild failed" >&2; exit 1; }
want4 "edit to a header only tu_one includes" 0 1 0

printf '// shared, edited\n' > "$SB4/af3/src/shared.cuh"
run4 --incremental                      || { echo "FAIL: incremental rebuild failed" >&2; exit 1; }
want4 "edit to a header every unit includes" 1 1 1

run4 --incremental --define=LF_X=1      || { echo "FAIL: incremental build with a define failed" >&2; exit 1; }
want4 "a --define the sources did not change" 1 1 1

# An unrelated file is absent from the compiler's dependency list.
printf '// new neighbour\n' > "$SB4/af3/src/zz_new.cuh"
run4 --incremental --define=LF_X=1
want4 "an unused header added beside the sources" 0 0 0

# an interrupted or failed compile must leave no stamp that would validate its half-written object
printf '// shared, edited twice\n' > "$SB4/af3/src/shared.cuh"
: > "$SB4/bin/nvcc.log"
if NVCC_STUB_FAIL=tu_two.cu PATH="$SB4/bin:/usr/bin:/bin" bash "$SB4/build.sh" --archs=80 --incremental af3 >/dev/null 2>&1; then
  echo "FAIL: a failed compile did not fail the build" >&2; exit 1
fi
[ -f "$SB4/cf-af3.tu_two.o.stamp" ] && { echo "FAIL: a failed compile left a stamp behind" >&2; exit 1; }
[ -f "$SB4/cf-af3.tu_two.o.building" ] && { echo "FAIL: a failed compile left a partial object in place" >&2; exit 1; }
run4 --incremental                      || { echo "FAIL: rebuild after a failed compile failed" >&2; exit 1; }
want4 "retry after one unit failed" 0 0 1

# and the default is unchanged: clean object builds, objects removed once they are linked
STUB_PROBE_FAIL=tu_two.cu run4 --incremental
want4 "failed dependency probe" 0 0 1
STUB_PROBE_FAIL=tu_two.cu STUB_NO_MD=tu_two.cu run4 --incremental
want4 "compiler omitted its dependency file" 0 0 1
[ ! -e "$SB4/cf-af3.tu_two.o.stamp" ] || { echo "FAIL: stamp without dependencies" >&2; exit 1; }
run4 --incremental
want4 "retry after missing dependency file" 0 0 1

# Switch modes with a ready executable and all stamps still present.
run4                                    || { echo "FAIL: default build failed" >&2; exit 1; }
want4 "default build" 1 1 1
for f in "$SB4"/cf-af3*.o.stamp; do
  [ ! -e "$f" ] || { echo "FAIL: default build left $f" >&2; exit 1; }
done
[ -f "$SB4/cf-af3.o" ] && { echo "FAIL: the default build kept its objects" >&2; exit 1; }
printf '// shared, edited three times\n' > "$SB4/af3/src/shared.cuh"
run4                                    || { echo "FAIL: default rebuild failed" >&2; exit 1; }
want4 "default rebuild after an edit" 1 1 1

if grep -Eq ' -M(D)? ' "$SB4/bin/nvcc.log"; then echo "FAIL: default dependency pass" >&2; exit 1; fi
run4
[ ! -s "$SB4/bin/nvcc.log" ] || { echo "FAIL: unchanged default build ran nvcc" >&2; exit 1; }

# 11. A new header earlier on CPATH changes just one object even with a ready binary.
(
  mkdir "$TMP/first" "$TMP/second"
  cp "$SB4/af3/src/tu_one.cu" "$TMP/unshadowed.cu"
  export CPATH="$TMP/first:$TMP/second"
  printf '#include <overlay.cuh>\n' >> "$SB4/af3/src/tu_one.cu"
  printf 'second\n' > "$TMP/second/overlay.cuh"
  run4 --incremental
  want4 "external include" 1 1 1
  [ -x "$SB4/cf-af3" ] && [ -s "$SB4/cf-af3.arch" ] && grep -qx second "$SB4/cf-af3" ||
    { echo "FAIL: expected a stamped executable using second" >&2; exit 1; }
  # Keep the executable, its .arch, the source, CPATH and every prior dependency intact.
  printf 'first\n' > "$TMP/first/overlay.cuh"
  run4 --incremental
  want4 "earlier CPATH header appeared" 0 1 0
  grep -qx first "$SB4/cf-af3" || { echo "FAIL: stale executable after CPATH shadow" >&2; exit 1; }
  run4 --incremental
  want4 "unchanged CPATH overlay" 0 0 0
  printf 'other\n' > "$TMP/first/overlay.cuh"
  run4 --incremental
  want4 "same-size external header edit" 0 1 0
  grep -qx other "$SB4/cf-af3" || { echo "FAIL: stale external literal" >&2; exit 1; }
  rm "$TMP/first/overlay.cuh"
  if NVCC_STUB_FAIL=tu_one.cu run4 --incremental; then
    echo "FAIL: shadow removal hid a failed recompilation" >&2; exit 1
  fi
  grep -qx other "$SB4/cf-af3" || { echo "FAIL: replaced executable on failed build" >&2; exit 1; }
  run4 --incremental
  want4 "retry after shadow removal" 0 1 0
  grep -qx second "$SB4/cf-af3" || { echo "FAIL: stale executable after retry" >&2; exit 1; }
  # The same -I can start shadowing CPATH without a change to any old dependency.
  kit="$TMP/kit"
  mkdir -p "$kit/extras/CUPTI/include"
  touch "$kit/extras/CUPTI/include/cupti.h"
  run4 --incremental --cuda-home="$kit"
  want4 "added toolkit include path" 1 1 1
  printf 'toolkit\n' > "$kit/extras/CUPTI/include/overlay.cuh"
  run4 --incremental --cuda-home="$kit"
  want4 "earlier -I header appeared" 0 1 0
  grep -qx toolkit "$SB4/cf-af3" || { echo "FAIL: stale executable after -I shadow" >&2; exit 1; }
  mv "$TMP/unshadowed.cu" "$SB4/af3/src/tu_one.cu"
)

# 12. Joined command strings collide across different --define boundaries.
for mode in --incremental ""; do
  run4 ${mode:+"$mode"} '--define=A=1 -DB=2'
  want4 "one definition" 1 1 1
  if grep -qx has-b "$SB4/cf-af3"; then echo "FAIL: B present after one definition" >&2; exit 1; fi
  run4 ${mode:+"$mode"} --define=A=1 --define=B=2
  want4 "two definitions" 1 1 1
  grep -qx has-b "$SB4/cf-af3" || { echo "FAIL: stale output after changing arguments" >&2; exit 1; }
done

# 13. The same arguments and dependency list can hide a changed implicit define.
for flags in NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS; do
  export "$flags=-DB=1"
  run4 --incremental
  want4 "set $flags" 1 1 1
  export "$flags=-DB=2"
  run4 --incremental
  want4 "changed $flags" 1 1 1
  grep -qx has-b "$SB4/cf-af3" || { echo "FAIL: stale output after changing $flags" >&2; exit 1; }
  run4 --incremental
  want4 "unchanged $flags" 0 0 0
  unset "$flags"
  run4 --incremental
  want4 "removed $flags" 1 1 1
  if grep -qx has-b "$SB4/cf-af3"; then echo "FAIL: stale output after removing $flags" >&2; exit 1; fi
done
# Editing an options file need not change the command line or the header list.
echo -DA=1 > "$SB4/af3/first"
for mode in "" --incremental; do
  for flags in NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS; do
    if [ "$flags" = NVCC_PREPEND_FLAGS ]; then export "$flags=-optf options"
    else export "$flags=--options-file=$SB4/af3/first,$SB4/af3/options"; fi
    echo -DB=1 > "$SB4/af3/options"
    run4 ${mode:+"$mode"}
    want4 "initial options file in $flags $mode" 1 1 1
    run4 ${mode:+"$mode"}
    want4 "unchanged options file in $flags $mode" 0 0 0
    echo -DB=2 > "$SB4/af3/options"
    run4 ${mode:+"$mode"}
    want4 "changed options file in $flags $mode" 1 1 1
    unset "$flags"
  done
done
# Saving options during a compile must not poison the cache after a revert.
export NVCC_PREPEND_FLAGS="-optf options"
for mode in "" --incremental; do
  echo -DB=1 > "$SB4/af3/options"
  rm -f "$SB4"/cf-af3*
  if STUB_EDIT_OPTIONS=1 run4 ${mode:+"$mode"}; then
    echo "FAIL: published despite an options edit $mode" >&2; exit 1
  fi
  [ ! -e "$SB4/cf-af3" ] && [ ! -e "$SB4/cf-af3.tu_one.o.stamp" ] || exit 1
  echo -DB=1 > "$SB4/af3/options"
  run4 ${mode:+"$mode"}
  [ "$(ncomp tu_one.cu)" = 1 ] || { echo "FAIL: reused a stale options stamp" >&2; exit 1; }
  run4 ${mode:+"$mode"}
  want4 "unchanged after options retry $mode" 0 0 0
done
# A nested file can change without touching its parent.
export NVCC_PREPEND_FLAGS="--options-file options"
echo "-optf child" > "$SB4/af3/options"
echo -DB=1 > "$SB4/af3/child"
run4 --incremental
echo -DB=2 > "$SB4/af3/child"
run4 --incremental
want4 "changed nested options file" 1 1 1
unset NVCC_PREPEND_FLAGS
export NVCC_CCBIN=cc-a
run4 --incremental
want4 "set NVCC_CCBIN=cc-a" 1 1 1
export NVCC_CCBIN=cc-b
run4 --incremental
want4 "changed NVCC_CCBIN=cc-b" 1 1 1
run4 --incremental
want4 "unchanged NVCC_CCBIN=cc-b" 0 0 0
unset NVCC_CCBIN
run4 --incremental
want4 "removed NVCC_CCBIN" 1 1 1
run4 --incremental --archs=90a
want4 "changed incremental architecture" 1 1 1
run4 --incremental --archs=90a
want4 "unchanged incremental architecture" 0 0 0
run4 --incremental --archs=80
want4 "restored incremental architecture" 1 1 1

# 14. Direct g++ link (including spaces and relative --cuda-home) and NVCC fallback on overrides.
unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
SB5="$TMP/sb5"
CUDA_SPACE="$TMP/CUDA Toolkit"
mkdir -p "$CUDA_SPACE/lib64"
: > "$CUDA_SPACE/lib64/libcudart_static.a"
CUDA_ABS="$(cd "$CUDA_SPACE/lib64" && pwd -P)"
make_sandbox "$SB5"
mkdir -p "$SB5/af3/src" "$SB5/ef2/src" "$SB5/cpp/af3/src" "$SB5/cpp/bioemu2/src" "$SB5/plm"
touch "$SB5/af3/src/af3.cu" "$SB5/af3/src/a.h" "$SB5/af3/src/a.cuh" \
      "$SB5/ef2/src"/trioutin16{.h,_tu.cu} \
      "$SB5/ef2/src/a.inc" "$SB5/ef2/src/triin90.cuh" "$SB5/ef2/src/pair90.cuh" "$SB5/ef2/src/atomffn90.cuh" \
      "$SB5/cpp/a.h" "$SB5/cpp/af3/src/a.cuh" "$SB5/cpp/bioemu2/src/a.h" "$SB5/plm/a.cuh"
cat > "$SB5/bin/g++" <<'EOF'
#!/usr/bin/env bash
set -eu
out=""
{ printf 'GXX_ARGS:'; for a in "$@"; do printf ' [%s]' "$a"; done; printf '\n'; } >> "$(dirname "$0")/gxx.log"
while [ $# -gt 0 ]; do
  [ "$1" = -o ] && { out="$2"; shift; }
  shift
done
[ -n "$out" ] && { printf '#!/usr/bin/env bash\n' > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB5/bin/g++"
cp "$SB3/bin/nvcc" "$SB5/bin/nvcc"
: > "$SB5/bin/gxx.log"
: > "$SB5/bin/nvcc.log"
( cd "$TMP" && PATH="$SB5/bin:/usr/bin:/bin" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null 2>&1 ) ||
  { echo "FAIL: direct g++ link with relative spaced --cuda-home failed" >&2; exit 1; }
grep -Fq "[-L$CUDA_ABS]" "$SB5/bin/gxx.log" ||
  { echo "FAIL: direct g++ link did not resolve relative spaced -L path" >&2; exit 1; }
if grep -q 'cf-af3.building' "$SB5/bin/nvcc.log"; then
  echo "FAIL: expected direct g++ link, but nvcc linked cf-af3" >&2; exit 1
fi
# Unchanged repeat must satisfy the ordinary ready check without relinking.
: > "$SB5/bin/gxx.log"
: > "$SB5/bin/nvcc.log"
( cd "$TMP" && PATH="$SB5/bin:/usr/bin:/bin" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null 2>&1 ) ||
  { echo "FAIL: unchanged direct-link repeat failed" >&2; exit 1; }
if grep -Fq 'cf-af3.building' "$SB5/bin/gxx.log" || grep -q 'cf-af3.building' "$SB5/bin/nvcc.log"; then
  echo "FAIL: unchanged repeat should skip linking" >&2; exit 1
fi
# The explicit toolkit still identifies the direct link when nvcc leaves PATH.
( cd "$TMP" && PATH="$SB3/no-cuda" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null ) ||
  { echo "FAIL: lost a stamped direct link without nvcc" >&2; exit 1; }
if PATH="$SB3/no-cuda" bash "$SB5/build.sh" --archs=90a af3 >/dev/null 2>&1; then
  echo "FAIL: reused a direct link without its toolkit path" >&2; exit 1
fi
# Static -> override (nvcc fallback) -> static transitions must invalidate the ordinary stamp without deleting cf-af3/.arch.
for env_case in "NVCC_PREPEND_FLAGS=--cudart=shared" "NVCC_APPEND_FLAGS=-L/alt/lib" "NVCC_CCBIN=g++"; do
  : > "$SB5/bin/gxx.log"
  : > "$SB5/bin/nvcc.log"
  ( cd "$TMP" && env "$env_case" PATH="$SB5/bin:/usr/bin:/bin" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null 2>&1 ) ||
    { echo "FAIL: nvcc fallback failed for $env_case" >&2; exit 1; }
  grep -q 'cf-af3.building' "$SB5/bin/nvcc.log" ||
    { echo "FAIL: expected nvcc fallback for $env_case without deleting cf-af3" >&2; exit 1; }
  if grep -Fq 'cf-af3.building' "$SB5/bin/gxx.log"; then
    echo "FAIL: direct g++ link ran despite $env_case" >&2; exit 1
  fi
  : > "$SB5/bin/gxx.log"
  : > "$SB5/bin/nvcc.log"
  ( cd "$TMP" && PATH="$SB5/bin:/usr/bin:/bin" bash "$SB5/build.sh" --archs=90a "--cuda-home=./CUDA Toolkit" af3 >/dev/null 2>&1 ) ||
    { echo "FAIL: return to direct g++ link failed after $env_case" >&2; exit 1; }
  grep -Fq 'cf-af3.building' "$SB5/bin/gxx.log" ||
    { echo "FAIL: expected direct g++ relink after clearing $env_case" >&2; exit 1; }
  if grep -q 'cf-af3.building' "$SB5/bin/nvcc.log"; then
    echo "FAIL: nvcc linked after clearing $env_case" >&2; exit 1
  fi
done

# 15. Only the quoted-include walk can see these files outside the stamp globs.
# Cross a batch boundary, a directory symlink, a file symlink and a cycle.
mkdir -p "$SB4/left" "$SB4/right side"
ln -s left "$SB4/alias"
ln -s "../right side/start.h" "$SB4/left/link.h"
printf '#include "../../alias/first.h"\n' >> "$SB4/af3/src/af3.cu"
for i in {1..70}; do
  printf '#include "sibling%s.h"\n' "$i" >> "$SB4/left/first.h"
  touch "$SB4/left/sibling$i.h"
done
printf '#include "../right side/leaf.h"\n#include "link.h"\n' > "$SB4/left/sibling1.h"
# The compiler looks up leaf.h beside left/link.h, not beside its target.
printf '#include "leaf.h"\n#include "../left/first.h"\n' > "$SB4/right side/start.h"
touch "$SB4/left/leaf.h" "$SB4/right side/leaf.h" "$SB4/left/unused.h"
# Count just the sibling scans. A time threshold would depend on host load.
cat > "$SB4/bin/sed" <<'EOF'
#!/usr/bin/env bash
case "$*" in */left/sibling*.h*) echo "$(( $# - 2 ))" >> "$SCANS" ;; esac
exec "$REAL_SED" "$@"
EOF
chmod +x "$SB4/bin/sed"
REAL_SED="$(command -v sed)" SCANS="$SB4/scans" run4
rm "$SB4/bin/sed"
want4 "new include graph" 1 1 1
awk '$1 > 64 { bad=1 } { n+=$1 } END { exit (bad || n != 70 || NR != 2) }' "$SB4/scans" ||
  { echo "FAIL: expected two bounded scans of 70 siblings, got $(wc -l < "$SB4/scans")" >&2; exit 1; }
echo change > "$SB4/left/unused.h"
run4
want4 "unreferenced sibling" 0 0 0
for leaf in "right side/leaf.h" left/leaf.h left/sibling70.h; do
  echo change > "$SB4/$leaf"
  run4
  want4 "edit to $leaf" 1 1 1
  run4
  want4 "unchanged after $leaf" 0 0 0
done

# 16. The second host tool reaches top-level headers through cpp/rfd4p/src.
rf="$SB4/cpp/rfd4p/featurise"
mkdir -p "$SB4/rfd4p/src"
echo '#include "../src/generate.cuh"' > "$rf/featurise.cpp"
printf '#include "../../../rfd4p/src/decoder.cuh"\n#include "../../../rfd4p/src/sampler.cuh"\n' \
  > "$SB4/cpp/rfd4p/src/generate.cuh"
touch "$SB4/rfd4p/src/"{decoder,sampler}.cuh
run4
for name in decoder sampler; do
  before="$(cat "$rf/rfd4p-featurise.stamp")"
  echo change > "$SB4/rfd4p/src/$name.cuh"
  run4
  [ "$(cat "$rf/rfd4p-featurise.stamp")" != "$before" ] ||
    { echo "FAIL: missed transitive rfd4p header $name.cuh" >&2; exit 1; }
  want4 "host-only edit to $name.cuh" 0 0 0
done

# 17. Save a shared external header after the driver reads it or between
# units (including a driver hit). Serialise only this fixture.
printf '#!/bin/sh\necho 1\n' > "$SB4/bin/nproc"
chmod +x "$SB4/bin/nproc"
export CPATH="$TMP/first:$TMP/second"
for unit in af3 tu_one; do echo '#include <overlay.cuh>' >> "$SB4/af3/src/$unit.cu"; done
for save in during between; do
  for start in cold warm; do
    rm -f "$SB4"/cf-af3*
    echo before > "$TMP/first/overlay.cuh"
    if [ "$start" = warm ]; then
      run4 --incremental
      unit=tu_one
      [ "$save" != during ] || unit=af3
      echo '// force one miss' >> "$SB4/af3/src/$unit.cu"
    fi
    if STUB_SAVE="$save" run4 --incremental; then
      echo "FAIL: linked despite a save $save ($start)" >&2; exit 1
    fi
    if [ "$save" = during ]; then [ ! -e "$SB4/cf-af3.o.stamp" ]; fi
    if [ "$start" = cold ]; then [ ! -e "$SB4/cf-af3" ]; else grep -qx before "$SB4/cf-af3"; fi
    if [ "$start/$save" = warm/between ]; then want4 "earlier hit" 0 1 0; fi
    [ "$(grep -c ' -M ' "$SB4/bin/nvcc.log")" = 3 ]
    run4 --incremental
    grep -qx after_ "$SB4/cf-af3.o"
    grep -qx after_ "$SB4/cf-af3"
    run4 --incremental
    want4 "unchanged after $save ($start)" 0 0 0
  done
done

echo "PASS test_build_sh"
