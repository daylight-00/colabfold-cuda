#!/usr/bin/env bash
# Build the ports for this machine's GPU, and the featurisers beside them:
#
#   bash build.sh                              cf-af3, cf-af2 and cf-ef2
#   bash build.sh [af3] [af2] [ef2] [bioemu2] [rfd4p] [msap]   the ports named
#   bash build.sh featurise                    the featurisers alone (no GPU, no nvcc)
#
# The featurisers (cpp/featurise: host C++, a job JSON in and each port's input out, and the weight fetcher) are
# built first and always. Each port is compiled for the card nvidia-smi reports (sm_75 a T4, sm_89 an L4, sm_80 an
# A100, sm_90a an H100/H200), in parallel, each to a temporary file moved into place only when whole, so cf-<port>
# is either absent or a finished binary. A port already built for this card from these sources is left alone. While
# a build runs, build.pid beside this script holds its pid (and /tmp/localfold-cuda-build, best effort, for
# LocalFold's Colab worker); the log is build.log beside this script.
#
# For a binary that runs on other cards (no GPU needed to build):
#   --archs="75 80 86 89 90"                   compile for each of these, plus PTX of the last for newer cards
#                                              (100 and 120, Blackwell, need CUDA 12.8 or newer)
#   --rpath='$ORIGIN/../../nvidia/cublas/lib'   where the binaries look for cuBLAS (pip's nvidia-cublas-cu12)
#   --cuda-home=<toolkit dir>                  where CUPTI's header and libcudart_static.a are looked for
#   --define=NAME[=VALUE]                      repeatable; TEST builds only (e.g. LF_SCRATCH_PROOF, AF3_Z_F16=0)
#   --incremental                              keep per-TU objects under .build/cf-<port>/ with nvcc -MD dependency
#                                              tracking and skip link when all objects and executable are current
#   --jobs=<N>                                 max concurrent TU compiles per port (default: bounded by CPU and RAM)
#   --split-compile=<K>                        override -Xptxas --split-compile=K (default: bounded with --jobs)
#   --nvcc-link                                force nvcc as final linker instead of direct g++ non-RDC link
#   --uncompressed                             pass --compress-mode=none (CUDA 12.8+; faster cold launch, larger binary)
#
# No environment variable is read except CFW_KERNELS=1 (keyed into .arch and per-TU stamps so dev/fastbuild
# kernel-mode outputs never mask exact builds) and standard NVCC_* / CPATH overrides (also keyed into stamps).
# Native single-card sm_90a / sm_100a builds emit SASS only (pass --archs=... for portable PTX).
#
# Fast AF3 Hopper iteration (do not use stubbed dev/opus/fastbuild.sh for timed totals): check existing runtime
# switches first; for local edits use `bash build.sh af3 --incremental`, or dev/opus/build/README.md
# (check-launchers.py, warp-quick.py --relink, or warp-split.py).
set -uo pipefail
shopt -s nullglob
here="$(cd "$(dirname "$0")" && pwd)"
# cpp/ is the submodule sokrypton/colabfold-cpp: a clone without --recursive (or a tarball made without
# git ls-files --recurse-submodules) has it empty
[ -f "$here/cpp/featurise/featurise.cpp" ] || { echo "cpp/ is empty: run  git submodule update --init  (it is sokrypton/colabfold-cpp)" >&2; exit 1; }

archs=""; rpath_dir=""; cuda_home=""; ports=(); defines=()
incremental=""; jobs_arg=""; split_compile_arg=""; nvcc_link=""; uncompressed=""
for a in "$@"; do
  case "$a" in
    --archs=?*) archs="${a#--archs=}" ;;
    --rpath=?*) rpath_dir="${a#--rpath=}" ;;
    --cuda-home=?*) cuda_home="${a#--cuda-home=}" ;;
    --define=?*) defines+=("-D${a#--define=}") ;;
    --incremental) incremental=1 ;;
    --jobs=?*) jobs_arg="${a#--jobs=}" ;;
    --split-compile=?*) split_compile_arg="${a#--split-compile=}" ;;
    --nvcc-link) nvcc_link=1 ;;
    --uncompressed) uncompressed=1 ;;
    --*) echo "unknown flag $a (--archs=\"<cc> ...\", --rpath=<dir>, --cuda-home=<dir>, --define=NAME[=VALUE], --incremental, --jobs=<N>, --split-compile=<K>, --nvcc-link, --uncompressed)" >&2; exit 1 ;;
    *) ports+=("$a") ;;
  esac
done
if [ -n "$jobs_arg" ]; then
  [[ "$jobs_arg" =~ ^[1-9][0-9]*$ ]] || { echo "--jobs= takes a positive base-10 integer (no leading zeros), not '$jobs_arg'" >&2; exit 1; }
fi
if [ -n "$split_compile_arg" ]; then
  [[ "$split_compile_arg" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "--split-compile= takes a non-negative base-10 integer (no leading zeros), not '$split_compile_arg'" >&2; exit 1; }
fi
for a in $archs; do
  case "$a" in *[!0-9a]*|'') echo "--archs= takes compute capabilities like \"75 80 90\", not '$a'" >&2; exit 1 ;; esac
done
# Deduplicate repeated port names so one port is never built twice concurrently.
if [ ${#ports[@]} -gt 0 ]; then
  named=("${ports[@]}"); ports=()
  for a in "${named[@]}"; do case " ${ports[*]-} " in *" $a "*) ;; *) ports+=("$a") ;; esac; done
else
  ports=(af3 af2 ef2)
fi
for port in "${ports[@]}"; do      # (named before anything is forked: a typo must not leave half a build running)
  case "$port" in af3|af2|ef2|msap|mfold|bioemu2|rfd4p|featurise) ;; *) echo "unknown port $port (af3, af2, ef2, msap, mfold, bioemu2, rfd4p, featurise)" >&2; exit 1 ;; esac
done

cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')"
arch="sm_$cc"; [ "$cc" = 100 ] && arch=sm_100a   # (a B200: the arch-specific target, which carries the tcgen05 kernels)
[ "$cc" = 90 ] && arch=sm_90a     # (an H100/H200: the arch-specific target, which carries the wgmma kernels - ef2/src/triin90.cuh)
archflags="-arch=$arch"
case "$arch" in *a) archflags="-gencode arch=compute_${arch#sm_},code=$arch" ;; esac
if [ -n "$archs" ]; then           # every listed card's SASS, and the newest's PTX for a card newer still
  # (90 as sm_90a: the wgmma kernels; the PTX for newer cards below stays plain compute_<last>, which a 9.0-only kernel is never launched from)
  # (--threads 0 compiles the architectures in parallel; the LINK goes without it, because CUDA 13.0's parallel device
  # link of more than one object loses its own temp file: "nvlink fatal: Could not read file ..._dlink.reg.c")
  archflags="--threads 0"; for a in $archs; do t=$a; [ "$a" = 90 ] && t=90a; archflags+=" -gencode arch=compute_$t,code=sm_$t"; done
  archflags+=" -gencode arch=compute_${archs##* },code=compute_${archs##* }"
  arch="sm_${archs// /,sm_}"; cc="multi"
fi
rpath=(); [ -z "$rpath_dir" ] || rpath=(-Xlinker -rpath -Xlinker "$rpath_dir")

# Resolve nvcc, ptxas, CUPTI, static cudart, and optional compiler features.
nvcc_bin="$(command -v nvcc 2>/dev/null || true)"
nvcc_real=""; nvcc_id=""; nvcc_help=""; ptxas_supports_split=""; af3_stub_flag=(); compress_flag=()
roots=()
[ -n "$cuda_home" ] && roots+=("$cuda_home")
if [ -n "$nvcc_bin" ]; then
  nvcc_real="$(readlink -f "$nvcc_bin" 2>/dev/null || echo "$nvcc_bin")"
  nvcc_ver="$("$nvcc_bin" --version 2>&1 || true)"
  nvcc_help="$("$nvcc_bin" --help 2>&1 || true)"
  nvcc_id="$(printf '%s\0%s\0%s' "$nvcc_bin" "$nvcc_real" "$nvcc_ver" | sha256sum | cut -d' ' -f1)"
  roots+=("$(dirname "$(dirname "$nvcc_bin")")" "$(dirname "$(dirname "$nvcc_real")")")
  ptxas_bin=""
  for cand in "$(dirname "$nvcc_bin")/ptxas" "$(dirname "$nvcc_real")/ptxas" "$(command -v ptxas 2>/dev/null || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then ptxas_bin="$cand"; break; fi
  done
  if [ -n "$ptxas_bin" ] && [[ "$("$ptxas_bin" --help 2>&1)" == *--split-compile* ]]; then
    ptxas_supports_split=1
  fi
  if [[ "$nvcc_help" == *--static-global-template-stub* ]]; then
    af3_stub_flag=(-static-global-template-stub=false)
  fi
  if [ -n "$uncompressed" ]; then
    if [[ "$nvcc_help" == *--compress-mode* ]]; then
      compress_flag=(--compress-mode=none)
    else
      echo "warning: --uncompressed requested, but nvcc lacks --compress-mode; ignoring" >&2
    fi
  fi
fi
[ -n "${CUDA_HOME:-}" ] && roots+=("$CUDA_HOME")
[ -n "${CUDA_PATH:-}" ] && roots+=("$CUDA_PATH")

cupti=()
for root in "${roots[@]}"; do
  [ -n "$root" ] && [ -f "$root/extras/CUPTI/include/cupti.h" ] && { cupti=(-I"$(cd "$root/extras/CUPTI/include" && pwd -P)"); break; }
done

# Direct host linking for non-RDC builds: every TU in build.sh is compiled with plain -c (not -dc / -rdc=true),
# so each .o already carries its own final .nv_fatbin. Calling nvcc as the final linker still runs nvlink over all
# objects only to emit an empty _dlink.cubin (taking minutes on multi-TU builds like cf-af3). When libcudart_static.a
# is located under the selected CUDA toolkit and no --nvcc-link or NVCC_* override is active, link directly with g++;
# otherwise fall back to nvcc.
cuda_link_libs=()
if [ -z "$nvcc_link" ] && [ -n "$nvcc_bin$cuda_home" ] && [ -z "${NVCC_CCBIN+x}" ] \
   && [ -z "${NVCC_PREPEND_FLAGS-}" ] && [ -z "${NVCC_APPEND_FLAGS-}" ]; then
  arch_dir="$(uname -m)-linux"
  for root in "${roots[@]}"; do
    [ -n "$root" ] || continue
    subs=("lib64" "targets/$arch_dir/lib")
    [ "$(uname -m)" != aarch64 ] || subs+=("targets/sbsa-linux/lib")
    for sub in "${subs[@]}" "lib"; do
      if [ -f "$root/$sub/libcudart_static.a" ]; then
        cuda_link_libs=(-L"$(cd "$root/$sub" && pwd -P)")
        break 2
      fi
    done
  done
  if [ ${#cuda_link_libs[@]} -eq 0 ] && [[ "$nvcc_real" == /usr/bin/* ]] \
     && [ -f "/usr/lib/$(uname -m)-linux-gnu/libcudart_static.a" ]; then
    cuda_link_libs=(-L"/usr/lib/$(uname -m)-linux-gnu")
  fi
fi

command -v g++ >/dev/null || { echo "g++ not found: install a C++17 compiler (g++ 9 or newer)" >&2; exit 1; }

# Serialize / fail fast if another build.sh is already running in this same checkout before touching
# build.pid, build.log, .building files, status files, or link.stamp.
lockfile="$here/.build.lock"
lockdir=""
if command -v flock >/dev/null 2>&1; then
  exec 9>"$lockfile" || { echo "cannot open build lock $lockfile" >&2; exit 1; }
  flock -n 9 || { echo "another build.sh is already running in $here (lock: $lockfile)" >&2; exit 1; }
else
  lockdir="$here/.build.lockdir"
  mkdir "$lockdir" 2>/dev/null || { echo "another build.sh is already running in $here (lock: $lockdir)" >&2; exit 1; }
fi

# Per-checkout pid and log so concurrent checkouts never clobber one another; best-effort /tmp marker for Colab.
marker="$here/build.pid" log="$here/build.log"
echo $$ > "$marker"
oldmarker=/tmp/localfold-cuda-build
[ -L "$oldmarker" ] || { echo $$ > "$oldmarker"; } 2>/dev/null || true
trap 'rm -f "$marker"; [ -z "$lockdir" ] || rmdir "$lockdir" 2>/dev/null || true; [ "$(cat "$oldmarker" 2>/dev/null)" != $$ ] || rm -f "$oldmarker" 2>/dev/null || true' EXIT
: > "$log"

# Hash a sorted deduplicated manifest of file paths and contents (sensitive to additions, deletions, renames, edits).
hash_files() {
  local -a uniq=()
  local f
  if [ $# -eq 0 ]; then
    printf '' | sha256sum | cut -d' ' -f1
    return 0
  fi
  mapfile -t uniq < <(
    for f in "$@"; do
      [ -f "$f" ] && printf '%s\n' "$f"
    done | LC_ALL=C sort -u
  )
  if [ ${#uniq[@]} -eq 0 ]; then
    printf '' | sha256sum | cut -d' ' -f1
    return 0
  fi
  sha256sum -- "${uniq[@]}" | sha256sum | cut -d' ' -f1
}

# Walk quoted #include "..." dependencies recursively starting from the given files.
includes() {
  local -A seen=()
  local todo=() batch=() dir base f inc p
  for f in "$@"; do [ -f "$f" ] && todo+=("$f"); done
  while [ ${#todo[@]} -gt 0 ]; do
    dir="${todo[-1]%/*}"; batch=()
    base="$(readlink -f "${dir:-/}" 2>/dev/null || echo "$dir")"
    while [ ${#todo[@]} -gt 0 ] && [ "${todo[-1]%/*}" = "$dir" ] && [ ${#batch[@]} -lt 64 ]; do
      f="${todo[-1]}"; unset 'todo[-1]'
      f="${base%/}/${f##*/}"
      [ -z "${seen[$f]+x}" ] || continue
      seen[$f]=1; batch+=("$f")
    done
    [ ${#batch[@]} -gt 0 ] || continue
    while IFS= read -r inc || [ -n "$inc" ]; do
      p="$base/$inc"; [ -f "$p" ] && todo+=("$p")
    done < <(sed -n 's/^\xef\xbb\xbf//; s/^[[:space:]]*#[[:space:]]*include[[:space:]]*"\([^"]*\)".*/\1/p' "${batch[@]}")
  done
  printf '%s\n' "${!seen[@]}" | LC_ALL=C sort
}

self_id="$(sha256sum < "$0" | cut -d' ' -f1)"

# NVCC's options files can change defines without changing the environment or -M deps; skip object caching then.
nvcc_options_file=""
case "${NVCC_PREPEND_FLAGS-} ${NVCC_APPEND_FLAGS-}" in
  *-optf*|*--options-file*) nvcc_options_file=1 ;;
esac

define_key=""
if [ ${#defines[@]} -gt 0 ]; then
  define_key="$(printf '%s\0' "${defines[@]}" | sha256sum | cut -d' ' -f1)"
fi
nvcc_env_key="$(printf '%s\0' \
  "${NVCC_CCBIN+1}" "${NVCC_CCBIN-}" \
  "${NVCC_PREPEND_FLAGS-}" "${NVCC_APPEND_FLAGS-}" \
  "${CPATH-}" "${CPLUS_INCLUDE_PATH-}" "${CFW_KERNELS-}" \
  | sha256sum | cut -d' ' -f1)"

# Parse an nvcc -M/-MD depfile and hash every dependency path+content (independent of .o).
deps_sig() {
  local src="$1" dep="$2" text f found=""
  [ -s "$dep" ] || return 1
  text="$(cat "$dep")" || return 1
  text=${text//$'\\\n'/ }
  [[ "$text" =~ ^qb-unit[[:space:]]*: && "$text" != *$'\n'* && "$text" != *\\* ]] || return 1
  local -a files=()
  read -r -a files <<< "${text#*:}" || return 1
  [ ${#files[@]} -gt 0 ] || return 1
  for f in "${files[@]}"; do
    [ -f "$f" ] || return 1
    [ "$src" -ef "$f" ] && found=1
  done
  [ -n "$found" ] || return 1
  sha256sum -- "${files[@]}" | sha256sum | cut -d' ' -f1
}

# Per-TU object stamp: hashes port, role (driver|extra), script/compiler/env identity, exact flags,
# the built object itself, and the already-validated dependency digest dsig.
objstamp() {
  [ -z "$nvcc_options_file" ] || return 1
  local port="$1" role="$2" obj="$3" src="$4" dsig="$5"
  shift 5
  [ -n "$dsig" ] && [ -s "$obj" ] || return 1
  {
    printf '%s\0' "$port" "$role" "$self_id" "$nvcc_bin" "$nvcc_id" \
      "${NVCC_CCBIN+1}" "${NVCC_CCBIN-}" "${NVCC_PREPEND_FLAGS-}" "${NVCC_APPEND_FLAGS-}" \
      "${CPATH-}" "${CPLUS_INCLUDE_PATH-}" "${CFW_KERNELS-}" "$src" "$dsig" "$@" &&
    sha256sum -- "$obj"
  } | sha256sum | cut -d' ' -f1
}

# Compile one TU; writes "cached" or "rebuilt" to status_file on success.
# Fails closed if any input source/header changes during compilation so .stamp is never poisoned.
compile_obj() {
  local port="$1" role="$2" obj="$3" src="$4" status_file="$5" dep="$3.d.building" dep_pre="$3.d.pre" sig pre_dsig="" post_dsig=""
  shift 5
  rm -f "$status_file" "$dep" "$dep_pre" "$obj.building" "$obj.stamp.building" || return 1
  if [ -z "$incremental" ]; then
    rm -f "$obj.stamp" || return 1
    if ! "$@" -c "$src" -o "$obj.building"; then
      rm -f "$obj.building" "$obj"
      return 1
    fi
    mv -f "$obj.building" "$obj" || return 1
    printf 'rebuilt\n' > "$status_file"
    return 0
  fi
  if [ -s "$obj.stamp" ] && [ -s "$obj" ] &&
     "$@" -M "$src" -MT qb-unit -MF "$dep_pre" &&
     pre_dsig="$(deps_sig "$src" "$dep_pre")" &&
     sig="$(objstamp "$port" "$role" "$obj" "$src" "$pre_dsig" "$@")" && [ "$sig" = "$(cat "$obj.stamp")" ]; then
    rm -f "$dep_pre" || return 1
    echo "up to date: $obj"
    printf 'cached\n' > "$status_file"
    return 0
  fi
  # Snapshot dependency contents BEFORE nvcc -c (reusing pre_dsig if already computed above).
  if [ -z "$pre_dsig" ]; then
    if "$@" -M "$src" -MT qb-unit -MF "$dep_pre"; then
      pre_dsig="$(deps_sig "$src" "$dep_pre" || true)"
    fi
  fi
  rm -f "$obj.stamp" "$dep" "$dep_pre" "$obj" || return 1
  if ! "$@" -MD -MT qb-unit -MF "$dep" -c "$src" -o "$obj.building"; then
    rm -f "$obj.building" "$dep" "$obj"
    return 1
  fi
  if [ -n "$pre_dsig" ]; then
    post_dsig="$(deps_sig "$src" "$dep" || true)"
    if [ "$pre_dsig" != "$post_dsig" ]; then
      rm -f "$obj.building" "$dep" "$obj" "$obj.stamp"
      echo "FAILED: source or included header changed during compile of $src; result discarded"
      return 1
    fi
  fi
  mv -f "$obj.building" "$obj" || return 1
  if [ -n "$pre_dsig" ] && sig="$(objstamp "$port" "$role" "$obj" "$src" "$post_dsig" "$@")"; then
    printf '%s\n' "$sig" > "$obj.stamp.building" && mv -f "$obj.stamp.building" "$obj.stamp" || return 1
  else
    echo "Not caching $obj (no usable pre/post dependencies)"
  fi
  rm -f "$dep"
  printf 'rebuilt\n' > "$status_file"
  return 0
}

pids=()
# the featurisers: ONE binary (cpp/featurise/featurise.cpp) linked as each tool's name (-ldl: zstd.h dlopens the
# decompressor, and before glibc 2.34 - the wheel's manylinux_2_28 - dlopen is libdl's, not libc's), rebuilt when any of its
# sources changed - g++, the host's only compiler need
fstamp="$(hash_files "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "$here"/cpp/featurise/*.cpp | cut -c1-16)"
fbin="$here/cpp/featurise/featurise"
if [ ! -x "$fbin" ] || [ "$(cat "$fbin.stamp" 2>/dev/null)" != "$fstamp" ]; then
  ( g++ -std=c++17 -O2 -ffp-contract=off -pthread "$here/cpp/featurise/featurise.cpp" -ldl -o "$fbin.building" >> "$log" 2>&1 \
    && mv "$fbin.building" "$fbin" && echo "$fstamp" > "$fbin.stamp" && echo "built the featurisers" >> "$log" \
    || { rm -f "$fbin.building"; echo "FAILED the featurisers" >> "$log"; exit 1; } ) &
  pids+=($!)
fi
# ...and the same code as an object each port links (cpp/featurise/standalone.cpp: `af3 --job=...` featurises in
# its own process), by the same g++ with the same flags - so a standalone fold reads the featuriser's own bytes
sobj="$here/cpp/featurise/standalone.o"
spid=""
if [ ! -f "$sobj" ] || [ "$(cat "$sobj.stamp" 2>/dev/null)" != "$fstamp" ]; then
  rm -f "$sobj.stamp"
  ( g++ -std=c++17 -O2 -ffp-contract=off -pthread -c "$here/cpp/featurise/standalone.cpp" -o "$sobj.building" >> "$log" 2>&1 \
    && mv "$sobj.building" "$sobj" && echo "$fstamp" > "$sobj.stamp" \
    || { rm -f "$sobj.building"; echo "FAILED the standalone object" >> "$log"; echo failed > "$sobj.stamp"; exit 1; } ) &
  spid=$!
  pids+=($spid)
fi
for name in af3-featurise af2-featurise ef2-featurise bioemu2-featurise resolve-templates chem-probe fetch-weights msa-search; do
  ln -sfn featurise "$here/cpp/featurise/$name"
done
# RFD4-Proteina's featuriser is its OWN binary, not a link to the one above.
rfbin="$here/cpp/rfd4p/featurise/rfd4p-featurise"
rfpid=""
rfstamp="$(hash_files "$here"/cpp/rfd4p/featurise/*.cpp "$here"/cpp/rfd4p/featurise/*.h \
  "$here"/cpp/rfd4p/featurise/*.inc \
  "$here"/cpp/rfd4p/src/assign.h "$here"/cpp/rfd4p/src/superpose.h "$here"/cpp/rfd4p/src/schedule.h \
  "$here"/cpp/rfd4p/src/metrics_tags.h \
  "$here"/cpp/featurise/*.h | cut -c1-16)"
if [ ! -x "$rfbin" ] || [ ! -f "$here/cpp/rfd4p/featurise/featurise.o" ] || [ "$(cat "$rfbin.stamp" 2>/dev/null)" != "$rfstamp" ]; then
  ( g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/assign-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/assign-probe" >> "$log" 2>&1; \
    g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/superpose-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/superpose-probe" >> "$log" 2>&1; \
    g++ -std=c++17 -O2 -ffp-contract=off "$here/cpp/rfd4p/featurise/featurise.cpp" -ldl -o "$rfbin.building" \
      >> "$log" 2>&1 \
    && g++ -std=c++17 -O2 -ffp-contract=off -DRFD4P_FEATURISE_NO_MAIN \
         -c "$here/cpp/rfd4p/featurise/featurise.cpp" -o "$here/cpp/rfd4p/featurise/featurise.o.building" \
         >> "$log" 2>&1 \
    && mv "$here/cpp/rfd4p/featurise/featurise.o.building" "$here/cpp/rfd4p/featurise/featurise.o" \
    && mv "$rfbin.building" "$rfbin" && echo "$rfstamp" > "$rfbin.stamp" \
    && echo "built rfd4p-featurise" >> "$log" \
    || { rm -f "$rfbin.building" "$here/cpp/rfd4p/featurise/featurise.o.building"; echo "FAILED rfd4p-featurise" >> "$log"; exit 1; } ) &
  rfpid=$!
  pids+=($rfpid)
fi

# (no GPU: the featurisers still build, the ports cannot)
if [ "${ports[*]}" = featurise ]; then
  status=0; for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
  [ $status = 0 ] || { echo "featuriser build failed - $log:" >&2; tail -20 "$log" >&2; }
  exit $status
fi
if [ -z "$cc" ]; then for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
  echo "no NVIDIA GPU (nvidia-smi says nothing) - to build for a card that is not here, name it: --archs=\"80\"" >&2; exit 1; fi

# Static hardware capacity for deterministic bounded concurrency defaults.
cores="$(nproc 2>/dev/null || echo 2)"
mem_gb="$(awk '/^MemTotal:/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 16)"
[ "$mem_gb" -ge 1 ] 2>/dev/null || mem_gb=16

building=(); ready=()
for port in "${ports[@]}"; do
  case "$port" in featurise) continue ;; af3|af2) fast=--use_fast_math ;; ef2|msap|mfold|bioemu2|rfd4p) fast="" ;; *) echo "unknown port $port" >&2; exit 1 ;; esac
  prio=""; [ "$port" = af3 ] || prio="nice -n 10"
  out="$here/cf-$port"
  objdir="$here/.build/cf-$port"

  extra=(); link=("$sobj"); linkstamp="$sobj.stamp"; linkwant="$fstamp"; linkpid="$spid"
  [ "$port" != af3 ] || extra=("$here"/ef2/src/{triin90,pair90,atomffn90}.cuh)
  [ "$port" != msap ] || { extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu); link=(); linkpid=""; }
  [ "$port" != mfold ] || { extra=("$here"/ef2/src/*.cuh); link=(); linkpid=""; }
  [ "$port" != bioemu2 ] || extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu)
  [ "$port" != af2 ] || extra=("$here"/omm/relax/*.h "$here"/omm/relax/*.cuh "$here"/omm/relax/*.inc "$here"/omm/relax/relax_lib.cu "$here"/omm/relax/lbfgs/*)
  [ "$port" != rfd4p ] || { extra=("$here"/ef2/src/*.cuh "$here"/cpp/rfd4p/src/*.h "$here"/cpp/rfd4p/featurise/*.cpp \
    "$here"/cpp/rfd4p/featurise/*.h "$here"/cpp/rfd4p/featurise/*.inc); \
    link=("$here/cpp/rfd4p/featurise/featurise.o"); linkstamp="$rfbin.stamp"; linkwant="$rfstamp"; linkpid="$rfpid"; }

  # Discover all non-driver CUDA translation units for this port.
  others=()
  for x in "$here/$port"/src/*.cu; do
    [ "$(basename "$x")" = "$port.cu" ] || others+=("$x")
  done
  # Start the heaviest AF3 Hopper TUs first so they overlap with smaller units instead of forming a serial tail.
  if [ "$port" = af3 ] && [ ${#others[@]} -gt 1 ]; then
    heavy=(); rest=()
    for x in "${others[@]}"; do
      case "$(basename "$x")" in
        flash90*|tok90*|tout90*|rowcol8_90*|gout90*|goutggin90*|denoisegemm90*|atom90*|upswiglu90*|tin90*|opm*)
          heavy+=("$x") ;;
        *) rest+=("$x") ;;
      esac
    done
    others=(${heavy[@]+"${heavy[@]}"} ${rest[@]+"${rest[@]}"})
  fi
  case "$port" in msap|bioemu2) others+=("$here/ef2/src/fp8tri.cu") ;; esac
  case "$port" in af2|ef2|rfd4p) others+=("$here/af3/src/common_defaults.cu") ;; esac
  [ "$port" != af2 ] || others+=("$here/omm/relax/relax_lib.cu")

  # Compute bounded concurrency & matched ptxas --split-compile budget (deterministic from static hardware + TU count).
  total_tus=$((1 + ${#others[@]}))
  if [ -n "$jobs_arg" ]; then
    port_jobs="$jobs_arg"
  elif [ "$total_tus" -le 1 ]; then
    port_jobs=1
  else
    max_by_cpu=$(( cores >= 8 ? cores / 4 : (cores >= 4 ? cores / 2 : 1) ))
    max_by_mem=$(( mem_gb / 12 ))
    [ "$max_by_cpu" -ge 1 ] || max_by_cpu=1
    [ "$max_by_mem" -ge 1 ] || max_by_mem=1
    port_jobs="$total_tus"
    [ "$port_jobs" -le "$max_by_cpu" ] || port_jobs="$max_by_cpu"
    [ "$port_jobs" -le "$max_by_mem" ] || port_jobs="$max_by_mem"
  fi
  port_ptxsplit=()
  if [ -n "$ptxas_supports_split" ]; then
    if [ -n "$split_compile_arg" ]; then
      split_k="$split_compile_arg"
    elif [ "$port_jobs" -le 1 ]; then
      split_k=0
    else
      split_k=$(( cores / port_jobs ))
      [ "$split_k" -ge 1 ] || split_k=1
      [ "$split_k" -le 8 ] || split_k=8
    fi
    port_ptxsplit=(-Xptxas "--split-compile=$split_k")
  fi

  # Scope -static-global-template-stub=false to af3 only (leaving all other ports' safeguards intact).
  port_stub_flag=()
  [ "$port" != af3 ] || port_stub_flag=(${af3_stub_flag[@]+"${af3_stub_flag[@]}"})

  # Top-level source manifest: includes .h files, transitive quoted includes, and detects additions/deletions/renames.
  mapfile -t inc_files < <(includes "$here/$port"/src/*.cu ${extra[@]+"${extra[@]}"})
  src_hash="$(hash_files \
    "$here/$port"/src/*.cu "$here/$port"/src/*.cuh "$here/$port"/src/*.h \
    ${extra[@]+"${extra[@]}"} \
    "$here"/ef2/src/*.inc \
    "$here"/af3/src/*.cuh "$here"/af3/src/*.h \
    "$here"/cpp/*.h "$here"/cpp/af3/src/*.cuh "$here"/cpp/bioemu2/src/*.h \
    "$here"/plm/*.cuh \
    "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "$here"/cpp/featurise/*.cpp \
    ${inc_files[@]+"${inc_files[@]}"} | cut -c1-16)"
  objstamp_key=""; [ ${#link[@]} = 0 ] || objstamp_key="$linkwant"
  cfw_mode=""; [ "${CFW_KERNELS:-0}" = 1 ] && cfw_mode="cfw_kernels=1"
  linker_mode="nvcc"; [ ${#cuda_link_libs[@]} -eq 0 ] || linker_mode="g++"
  stamp="$arch $archflags ${port_ptxsplit[*]+${port_ptxsplit[*]}} ${port_stub_flag[*]+${port_stub_flag[*]}} ${compress_flag[*]+${compress_flag[*]}} $cfw_mode $objstamp_key $linker_mode $rpath_dir ${cupti[*]+${cupti[*]}} $define_key $nvcc_env_key nvcc=$nvcc_id src=$src_hash"
  [ -z "$incremental" ] || stamp="incremental $stamp"

  # The stamp includes the nvcc options file name but not its contents.
  if [ -z "$incremental" ] && [ -z "$nvcc_options_file" ] && [ -x "$out" ] && [ "$(cat "$out.arch" 2>/dev/null)" = "$stamp" ]; then
    ready+=("./cf-$port")
    continue
  fi
  if [ -z "$nvcc_bin" ]; then
    for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
    echo "nvcc not found: install the CUDA toolkit (12.x or 13.x, with cuBLAS) and put its bin/ on PATH" >&2
    exit 1
  fi

  building+=("./cf-$port")

  # Map each extra TU to a collision-free object path under objdir.
  objs=(); extra_status=()
  for x in ${others[@]+"${others[@]}"}; do
    rel="${x#"$here/"}"
    key="${rel//\//__}"
    key="${key%.cu}"
    objs+=("$objdir/extra.$key.o")
    extra_status+=("$objdir/extra.$key.status")
  done
  drv_obj="$objdir/driver.o"
  drv_status="$objdir/driver.status"

  ( cd "$here/$port" && mkdir -p "$objdir" && {
      # Remove stale extra TU objects from prior incremental builds if a .cu file was deleted.
      for old_o in "$objdir"/extra.*.o; do
        keep=""
        for cur_o in ${objs[@]+"${objs[@]}"}; do
          [ "$old_o" = "$cur_o" ] && { keep=1; break; }
        done
        if [ -z "$keep" ]; then
          rm -f "$old_o" "$old_o.stamp" "${old_o%.o}.status" "$old_o.d.building" "$old_o.building"
        fi
      done

      subpids=()
      # Start driver TU first (alongside heaviest extra TUs, bounded by port_jobs).
      compile_obj "$port" "driver" "$drv_obj" "src/$port.cu" "$drv_status" \
        $prio nvcc -O1 -std=c++17 $archflags \
        ${port_ptxsplit[@]+"${port_ptxsplit[@]}"} ${port_stub_flag[@]+"${port_stub_flag[@]}"} \
        ${compress_flag[@]+"${compress_flag[@]}"} \
        --default-stream per-thread $fast ${cupti[@]+"${cupti[@]}"} \
        ${defines[@]+"${defines[@]}"} >> "$log" 2>&1 &
      subpids+=($!)

      idx=0
      for x in ${others[@]+"${others[@]}"}; do
        while [ "$(jobs -rp | wc -l)" -ge "$port_jobs" ]; do sleep 0.1; done
        inc=()
        [ "$(basename "$x")" != relax_lib.cu ] || inc=(-I"$here/omm/relax" -I"$here/cpp/relax")
        # Shared AF3 TUs compiled for AF2 need AF2's thread_local TLS mode (distinct object key).
        case "$port:$x" in af2:*/af3/src/*) inc+=(-DLF_TLS=thread_local) ;; esac
        compile_obj "$port" "extra" "${objs[$idx]}" "$x" "${extra_status[$idx]}" \
          $prio nvcc -O1 -std=c++17 $archflags \
          ${port_ptxsplit[@]+"${port_ptxsplit[@]}"} ${port_stub_flag[@]+"${port_stub_flag[@]}"} \
          ${compress_flag[@]+"${compress_flag[@]}"} \
          --default-stream per-thread $fast ${cupti[@]+"${cupti[@]}"} \
          ${defines[@]+"${defines[@]}"} ${inc[@]+"${inc[@]}"} >> "$log" 2>&1 &
        subpids+=($!)
        idx=$((idx + 1))
      done

      subok=0
      for sp in "${subpids[@]}"; do wait "$sp" || subok=1; done
      [ $subok = 0 ]
    } \
    && until [ ${#link[@]} = 0 ] || [ "$(cat "$linkstamp" 2>/dev/null)" = "$linkwant" ]; do
         if [ -z "$linkpid" ] || ! kill -0 "$linkpid" 2>/dev/null; then
           [ "$(cat "$linkstamp" 2>/dev/null)" = "$linkwant" ] && break
           echo "FAILED $port: no featuriser object" >> "$log"; exit 1
         fi
         sleep 1; done \
    && {
      any_rebuilt=0
      [ "$(cat "$drv_status" 2>/dev/null)" = "cached" ] || any_rebuilt=1
      for sf in ${extra_status[@]+"${extra_status[@]}"}; do
        [ "$(cat "$sf" 2>/dev/null)" = "cached" ] || any_rebuilt=1
      done

      # Link input signature: distinguishes exact object list/hashes, featuriser object, linker, and flags.
      link_inputs_sig="$({
        printf '%s\0' "$port" "$linker_mode" "$archflags" "${cuda_link_libs[*]+${cuda_link_libs[*]}}" \
          "${rpath[*]+${rpath[*]}}" "$linkwant" "$drv_obj" "${objs[@]+"${objs[@]}"}" "${link[@]+"${link[@]}"}" &&
        sha256sum -- "$drv_obj" ${objs[@]+"${objs[@]}"} ${link[@]+"${link[@]}"}
      } | sha256sum | cut -d' ' -f1)"

      skip_link=""
      if [ -n "$incremental" ] && [ "$any_rebuilt" = 0 ] && [ -x "$out" ] && [ -s "$objdir/link.stamp" ]; then
        saved_in="$(sed -n '1p' "$objdir/link.stamp")"
        saved_bin="$(sed -n '2p' "$objdir/link.stamp")"
        cur_bin="$(sha256sum -- "$out" | cut -d' ' -f1)"
        if [ "$saved_in" = "$link_inputs_sig" ] && [ "$saved_bin" = "$cur_bin" ]; then
          skip_link=1
        fi
      fi

      if [ -n "$skip_link" ]; then
        echo "$stamp" > "$out.arch"
        echo "up to date (incremental, 0 compiles, 0 links): $out" >> "$log"
      else
        # Verify source manifest did not change mid-build before publishing the executable/stamp.
        mapfile -t post_inc_files < <(includes "$here/$port"/src/*.cu ${extra[@]+"${extra[@]}"})
        post_src_hash="$(hash_files \
          "$here/$port"/src/*.cu "$here/$port"/src/*.cuh "$here/$port"/src/*.h \
          ${extra[@]+"${extra[@]}"} \
          "$here"/ef2/src/*.inc \
          "$here"/af3/src/*.cuh "$here"/af3/src/*.h \
          "$here"/cpp/*.h "$here"/cpp/af3/src/*.cuh "$here"/cpp/bioemu2/src/*.h \
          "$here"/plm/*.cuh \
          "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "$here"/cpp/featurise/*.cpp \
          ${post_inc_files[@]+"${post_inc_files[@]}"} | cut -c1-16)"
        if [ "$post_src_hash" != "$src_hash" ]; then
          echo "FAILED $port: source tree changed during build; result not published" >> "$log"
          exit 1
        fi
        rm -f "$out.building" "$objdir/link.stamp"
        if [ ${#cuda_link_libs[@]} -gt 0 ]; then
          g++ -Wl,--start-group "$drv_obj" ${objs[@]+"${objs[@]}"} ${link[@]+"${link[@]}"} \
            "${cuda_link_libs[@]}" -lcublas -lcublasLt -lcudart_static -lrt -lpthread -ldl -Wl,--end-group \
            ${rpath[@]+"${rpath[@]}"} -o "$out.building" >> "$log" 2>&1 || { rm -f "$out.building"; exit 1; }
        else
          nvcc ${archflags/--threads 0/} "$drv_obj" ${objs[@]+"${objs[@]}"} ${link[@]+"${link[@]}"} \
            -lcublas -lcublasLt -ldl ${rpath[@]+"${rpath[@]}"} -o "$out.building" >> "$log" 2>&1 || { rm -f "$out.building"; exit 1; }
        fi
        new_bin_sha="$(sha256sum -- "$out.building" | cut -d' ' -f1)"
        rm -f "$out.arch" && mv -f "$out.building" "$out" && echo "$stamp" > "$out.arch" || exit 1
        if [ -n "$incremental" ]; then
          printf '%s\n%s\n' "$link_inputs_sig" "$new_bin_sha" > "$objdir/link.stamp.building" \
            && mv -f "$objdir/link.stamp.building" "$objdir/link.stamp" || exit 1
        else
          rm -rf "$objdir"
        fi
        echo "built $port for $arch (linker=$linker_mode, jobs=$port_jobs)" >> "$log"
      fi
    } \
    || { rm -f "$out.building"; echo "FAILED $port for $arch" >> "$log"; exit 1; } ) &
  pids+=($!)
done

[ ${#building[@]} = 0 ] || echo "compiling ${building[*]} for $arch - a few minutes (log: $log)"
status=0
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
[ $status = 0 ] || { echo "native build failed - $log:" >&2; tail -20 "$log" >&2; exit 1; }
[ ${#building[@]} = 0 ] || echo "built ${building[*]}"
[ ${#ready[@]} = 0 ] || echo "up to date: ${ready[*]}"
exit 0
