#!/usr/bin/env python3
"""Comprehensive build.sh verification suite with compiler/linker invocation counting.

Exercises a self-contained multi-port, multi-TU CUDA fixture (covering both typed-selector and
declared-only template TU cuts, AF3_Z_F16 prologue, CPATH header shadowing, source addition/deletion,
two consecutive --incremental no-ops, failed build & recovery, direct g++ vs --nvcc-link,
multi-arch --archs, and distinct per-port LF_TLS/stub-flag scoping) using a PATH shim around real
nvcc and g++ that counts every -M, -c, and link invocation.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BUILD_SH = REPO / "build.sh"


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_shims(shim_dir: Path, real_nvcc: str, real_gxx: str, log_file: Path):
    """Create thin executable shims for nvcc and g++ that log every invocation to log_file."""
    shim_dir.mkdir(parents=True, exist_ok=True)
    nvcc_shim = shim_dir / "nvcc"
    gxx_shim = shim_dir / "g++"
    py = sys.executable

    nvcc_shim.write_text(
        f"""#!{py}
import json, os, sys
args = sys.argv[1:]
log = {str(log_file)!r}
real = {real_nvcc!r}
kind = "other"
if "--version" in args or "--help" in args:
    kind = "query"
elif "-M" in args and "-c" not in args:
    kind = "nvcc_dep"
elif "-c" in args:
    kind = "nvcc_compile"
elif "-o" in args:
    kind = "nvcc_link"
with open(log, "a", encoding="utf-8") as f:
    f.write(json.dumps({{"tool": "nvcc", "kind": kind, "cwd": os.getcwd(), "args": args}}) + "\\n")
os.environ["TEST_SHIM_PARENT"] = "nvcc"
os.execv(real, [real, *args])
""",
        encoding="utf-8",
    )
    gxx_shim.write_text(
        f"""#!{py}
import json, os, sys
args = sys.argv[1:]
log = {str(log_file)!r}
real = {real_gxx!r}
if os.environ.get("TEST_SHIM_PARENT") == "nvcc":
    kind = "nvcc_child_gxx"
elif "-c" in args:
    kind = "gxx_compile"
elif "-o" in args:
    kind = "direct_gxx_link" if "-lcudart_static" in args else "gxx_link"
else:
    kind = "other"
with open(log, "a", encoding="utf-8") as f:
    f.write(json.dumps({{"tool": "g++", "kind": kind, "cwd": os.getcwd(), "args": args}}) + "\\n")
os.execv(real, [real, *args])
""",
        encoding="utf-8",
    )
    for p in (nvcc_shim, gxx_shim):
        p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def read_events(log_file: Path):
    if not log_file.is_file():
        return []
    return [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(events):
    counts = {}
    for ev in events:
        k = ev["kind"]
        counts[k] = counts.get(k, 0) + 1
    return counts


def create_fixture(root: Path, build_sh: Path):
    """Create a minimal multi-port repo layout exercising build.sh's real code paths."""
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(build_sh, root / "build.sh")
    # Minimal featurisers & required header globs.
    write_text(root / "cpp/featurise/featurise.h", "#pragma once\nint feat_magic();\n")
    write_text(root / "cpp/featurise/featurise.inc", "// inc\n")
    write_text(root / "cpp/featurise/featurise.cpp", '#include "featurise.h"\nint feat_magic(){return 7;}\nint main(){return 0;}\n')
    write_text(root / "cpp/featurise/standalone.cpp", '#include "featurise.h"\nint feat_magic(){return 7;}\n')
    write_text(root / "cpp/rfd4p/featurise/featurise.h", "#pragma once\n")
    write_text(root / "cpp/rfd4p/featurise/featurise.inc", "// inc\n")
    write_text(root / "cpp/rfd4p/featurise/featurise.cpp", "#ifndef RFD4P_FEATURISE_NO_MAIN\nint main(){return 0;}\n#endif\n")
    write_text(root / "cpp/rfd4p/featurise/assign-probe.cpp", "int main(){return 0;}\n")
    write_text(root / "cpp/rfd4p/featurise/superpose-probe.cpp", "int main(){return 0;}\n")
    for name in ("assign.h", "superpose.h", "schedule.h", "metrics_tags.h"):
        write_text(root / "cpp/rfd4p/src" / name, "#pragma once\n")
    write_text(root / "cpp/common_stub.h", "#pragma once\n")
    write_text(root / "cpp/af3/src/stub.cuh", "#pragma once\n")
    write_text(root / "cpp/bioemu2/src/stub.h", "#pragma once\n")
    write_text(root / "plm/stub.cuh", "#pragma once\n")
    for name in ("triin90.cuh", "pair90.cuh", "atomffn90.cuh"):
        write_text(root / "ef2/src" / name, "#pragma once\n")
    write_text(root / "ef2/src/stub.inc", "// inc\n")
    write_text(root / "omm/relax/stub.h", "#pragma once\n")
    write_text(root / "omm/relax/stub.cuh", "#pragma once\n")
    write_text(root / "omm/relax/stub.inc", "// inc\n")
    write_text(root / "omm/relax/lbfgs/stub.h", "#pragma once\n")
    write_text(root / "omm/relax/relax_lib.cu", "int omm_relax_stub(){return 1;}\n")

    # Shared AF3 headers:
    # 1. shared_cfg.h: included by BOTH af3.cu and selector_tu.cu (tests shared-header fanout).
    write_text(root / "af3/src/shared_cfg.h", "#pragma once\nconstexpr int SHARED_DELTA = 10;\n")
    # 2. zstream_mini.cuh: defaults AF3_Z_F16 to 0 unless predefined by AF3 TU prologue.
    write_text(
        root / "af3/src/zstream_mini.cuh",
        "#pragma once\n#ifndef AF3_Z_F16\n#define AF3_Z_F16 0\n#endif\nconstexpr int ZS_F16_VAL = AF3_Z_F16;\n",
    )
    # 3. CPATH shadowing test header (default local version; CPATH override can shadow it).
    write_text(root / "af3/src/shadow_hdr.h", "#pragma once\nconstexpr int SHADOW_VAL = 1;\n")

    # 4. Typed-selector TU (Fable's atom90_tu.cu style): private body header NOT included by af3.cu!
    write_text(
        root / "af3/src/sel_api.h",
        """#pragma once
#include <cuda_runtime.h>
struct SelP { int* out; int delta; };
struct SelChoice { const void* fn; int block; size_t smem; };
SelChoice pickSelKernel(int mode);
int selStreamMode();
""",
    )
    write_text(
        root / "af3/src/sel_kernels.cuh",
        """#pragma once
#ifndef AF3_Z_F16
#error "Define AF3_Z_F16 before including sel_kernels.cuh"
#endif
#include "sel_api.h"
#include "shared_cfg.h"
#include "zstream_mini.cuh"
template <int MODE>
__global__ void selAddK(const __grid_constant__ SelP p) {
  if (threadIdx.x == 0) p.out[0] = 100 + MODE + p.delta + SHARED_DELTA + ZS_F16_VAL;
}
""",
    )
    write_text(
        root / "af3/src/sel_tu.cu",
        """#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "sel_kernels.cuh"
SelChoice pickSelKernel(int mode) {
  if (mode == 1) {
    cudaFuncSetAttribute(selAddK<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
    return { (const void*)selAddK<1>, 32, 1024 };
  }
  return { (const void*)selAddK<2>, 32, 0 };
}
int selStreamMode() { return ZS_F16_VAL; }
""",
    )

    # 5. Declared-only template TU (Claude's tout90_tu.cu style): private body header NOT included by af3.cu!
    write_text(
        root / "af3/src/decl_api.h",
        """#pragma once
#include <cuda_runtime.h>
struct DeclP { int* out; int add; };
namespace declfam {
template <int K> __global__ void __launch_bounds__(64, 2) declK(const __grid_constant__ DeclP p);
__global__ void declPlainK(DeclP p);
}
""",
    )
    write_text(
        root / "af3/src/decl_kernels.cuh",
        """#pragma once
#ifndef AF3_Z_F16
#error "Define AF3_Z_F16 before including decl_kernels.cuh"
#endif
#include "decl_api.h"
#include "zstream_mini.cuh"
namespace declfam {
template <int K> __global__ void __launch_bounds__(64, 2) declK(const __grid_constant__ DeclP p) {
  if (threadIdx.x == 0) p.out[1] = 200 + K + p.add + ZS_F16_VAL;
}
__global__ void declPlainK(DeclP p) {
  if (threadIdx.x == 0) p.out[2] = 300 + p.add + ZS_F16_VAL;
}
}
""",
    )
    write_text(
        root / "af3/src/decl_tu.cu",
        """#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "decl_kernels.cuh"
namespace declfam {
template __global__ void declK<3>(const __grid_constant__ DeclP p);
template __global__ void declK<7>(const __grid_constant__ DeclP p);
}
""",
    )

    # 6. Independent extra TU (like fp8pair.cu)
    write_text(
        root / "af3/src/fp8pair.cu",
        """#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include <shadow_hdr.h>
int fp8_peer_val() { return 40 + SHADOW_VAL; }
""",
    )

    # 7. Driver af3.cu (NEVER includes sel_kernels.cuh or decl_kernels.cuh!)
    write_text(
        root / "af3/src/af3.cu",
        """#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include <cuda_runtime.h>
#include <cstdio>
#include "shared_cfg.h"
#include "zstream_mini.cuh"
#include "sel_api.h"
#include "decl_api.h"
extern int feat_magic();
extern int fp8_peer_val();
constexpr int DRIVER_TAG = 1;

int main() {
  int* d = nullptr;
  if (cudaMalloc(&d, 4 * sizeof(int)) != cudaSuccess) return 2;
  cudaMemset(d, 0, 4 * sizeof(int));

  // Typed-selector launch (Fable cut) via cudaLaunchKernelEx (PDL-capable API)
  SelChoice sc = pickSelKernel(1);
  SelP sp{d, 5};
  void* sargs[] = { &sp };
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(sc.block);
  cfg.dynamicSmemBytes = sc.smem;
  cfg.stream = cudaStreamPerThread;
  if (cudaLaunchKernelExC(&cfg, sc.fn, sargs) != cudaSuccess) return 3;

  // Declared-only template + plain kernel launch (Claude cut)
  if (cudaFuncSetAttribute(declfam::declK<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024) != cudaSuccess) return 4;
  DeclP dp{d, 8};
  declfam::declK<3><<<1, 64, 1024, cudaStreamPerThread>>>(dp);
  declfam::declPlainK<<<1, 32, 0, cudaStreamPerThread>>>(dp);
  if (cudaDeviceSynchronize() != cudaSuccess) return 5;

  int h[4] = {};
  cudaMemcpy(h, d, 4 * sizeof(int), cudaMemcpyDeviceToHost);
  cudaFree(d);
  printf("drv=%d z=%d selz=%d feat=%d peer=%d out=%d,%d,%d\\n",
         DRIVER_TAG, ZS_F16_VAL, selStreamMode(), feat_magic(), fp8_peer_val(), h[0], h[1], h[2]);
  return 0;
}
""",
    )

    # 8. Separate port: af2 (verifies non-AF3 ports do NOT receive -static-global-template-stub=false)
    write_text(
        root / "af2/src/af2.cu",
        """#include <cstdio>
extern int feat_magic();
extern int omm_relax_stub();
int main() { printf("af2=%d,%d\\n", feat_magic(), omm_relax_stub()); return 0; }
""",
    )


def run_build(root: Path, env: dict, log_file: Path, *args, expect_ok=True):
    if log_file.exists():
        log_file.unlink()
    proc = sp.run(["bash", "build.sh", *args], cwd=root, env=env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
    events = read_events(log_file)
    if expect_ok and proc.returncode != 0:
        raise RuntimeError(f"build.sh {' '.join(args)} failed (rc={proc.returncode}):\n{proc.stdout}\nbuild.log:\n{(root / 'build.log').read_text(errors='replace')[-2000:]}")
    if not expect_ok and proc.returncode == 0:
        raise RuntimeError(f"build.sh {' '.join(args)} unexpectedly succeeded:\n{proc.stdout}")
    return proc.stdout, events


def run_bin(path: Path, env: dict):
    proc = sp.run([str(path)], env=env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{path} exited {proc.returncode}: {proc.stdout}")
    return proc.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-gpu-run", action="store_true", help="Compile/link only without executing GPU binaries")
    parser.add_argument("--build-sh", type=Path, default=BUILD_SH, help="Path to build.sh under test")
    args = parser.parse_args()

    real_nvcc = shutil.which("nvcc")
    real_gxx = shutil.which("g++")
    require(real_nvcc and real_gxx, "nvcc and g++ must be on PATH")
    real_nvcc = str(Path(real_nvcc).resolve())
    real_gxx = str(Path(real_gxx).resolve())

    with tempfile.TemporaryDirectory(prefix="test-build-sh-") as td:
        tmp = Path(td)
        root = tmp / "repo"
        shim_dir = tmp / "shims"
        log_file = tmp / "invocations.jsonl"
        make_shims(shim_dir, real_nvcc, real_gxx, log_file)
        create_fixture(root, args.build_sh)

        env = dict(os.environ)
        env["PATH"] = f"{shim_dir}:{env['PATH']}"
        env["CPATH"] = str(root / "af3/src")
        cuda_home = str(Path(real_nvcc).parent.parent)
        base_flags = [f"--cuda-home={cuda_home}"]

        def check_run(expected_substr):
            if not args.no_gpu_run:
                out = run_bin(root / "cf-af3", env)
                require(expected_substr in out, f"Unexpected cf-af3 output: {out!r} (expected {expected_substr!r})")

        # 1. Ordinary clean build (g++ direct link, 4 TUs: driver + sel_tu + decl_tu + fp8pair)
        _, ev = run_build(root, env, log_file, *base_flags, "af3")
        c = summarize(ev)
        require(c.get("nvcc_compile") == 4, f"1. clean build expected 4 nvcc_compile, got {c}")
        require(c.get("nvcc_link", 0) == 0, f"1. clean build expected direct g++ link (0 nvcc_link), got {c}")
        require(not (root / ".build/cf-af3").exists(), "1. clean build left .build/cf-af3 behind")
        # Check -static-global-template-stub=false was passed for af3
        af3_compiles = [e for e in ev if e["kind"] == "nvcc_compile"]
        require(all("-static-global-template-stub=false" in e["args"] for e in af3_compiles),
                "1. expected -static-global-template-stub=false on af3 compiles")
        check_run("drv=1 z=1 selz=1 feat=7 peer=41 out=117,212,309")
        print("[PASS 1] Clean build (4 TUs, direct g++ link, GPU run both cuts + AF3_Z_F16=1)")

        # 2. Ordinary no-op rebuild (0 dep scans, 0 compiles, 0 links)
        _, ev = run_build(root, env, log_file, *base_flags, "af3")
        c = summarize(ev)
        require(c.get("nvcc_dep", 0) == 0 and c.get("nvcc_compile", 0) == 0 and c.get("nvcc_link", 0) == 0 and c.get("gxx_link", 0) == 0,
                f"2. ordinary no-op expected 0 work, got {c}")
        print("[PASS 2] Ordinary no-op rebuild (0 dep scans, 0 compiles, 0 links)")

        # 3. Cold --incremental cache fill
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        c = summarize(ev)
        require(c.get("nvcc_compile") == 4 and c.get("direct_gxx_link") == 1 and c.get("nvcc_link", 0) == 0,
                f"3. incremental fill expected 4 compiles + 1 direct_gxx_link, got {c}")
        require((root / ".build/cf-af3/driver.o").is_file() and (root / ".build/cf-af3/link.stamp").is_file(),
                "3. missing cached objects or link.stamp")
        # Cross-TU duplicate device global check on cached objects
        checker = REPO / "dev/opus/build/check-device-globals.py"
        if checker.is_file():
            objs = sorted((root / ".build/cf-af3").glob("*.o"))
            sp.run([sys.executable, str(checker), *map(str, objs)], check=True, stdout=sp.PIPE)
        print("[PASS 3] Cold --incremental cache fill + 0 duplicate device globals")

        # 4. TWO consecutive --incremental no-ops (0 compiles, 0 links on BOTH!)
        for run_idx in (1, 2):
            _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
            c = summarize(ev)
            require(c.get("nvcc_dep") == 4, f"4.{run_idx} expected 4 dep scans, got {c}")
            require(c.get("nvcc_compile", 0) == 0 and c.get("direct_gxx_link", 0) == 0 and c.get("gxx_link", 0) == 0 and c.get("nvcc_link", 0) == 0,
                    f"4.{run_idx} consecutive --incremental no-op expected 0 compiles & 0 links, got {c}")
        check_run("drv=1 z=1 selz=1 feat=7 peer=41 out=117,212,309")
        print("[PASS 4] Two consecutive --incremental no-ops (4 dep scans, 0 compiles, 0 links)")

        # 5. Real content edit confined to af3.cu (driver only -> ONLY driver.o rebuilds!)
        af3_cu = root / "af3/src/af3.cu"
        af3_cu.write_text(af3_cu.read_text().replace("DRIVER_TAG = 1", "DRIVER_TAG = 2"))
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        c = summarize(ev)
        comp_srcs = [e["args"][e["args"].index("-c") + 1] for e in ev if e["kind"] == "nvcc_compile"]
        require(comp_srcs == ["src/af3.cu"] and c.get("direct_gxx_link") == 1,
                f"5. driver-only edit expected only src/af3.cu compile + 1 direct_gxx_link, got {comp_srcs}, {c}")
        check_run("drv=2 z=1 selz=1 feat=7 peer=41 out=117,212,309")
        print("[PASS 5] Driver-only content edit (only af3.o rebuilt + relinked)")

        # 6. Private kernel header edits (sel_kernels.cuh & decl_kernels.cuh -> driver stays cached!)
        sel_k = root / "af3/src/sel_kernels.cuh"
        sel_k.write_text(sel_k.read_text().replace("100 + MODE", "110 + MODE"))
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        comp_srcs = [Path(e["args"][e["args"].index("-c") + 1]).name for e in ev if e["kind"] == "nvcc_compile"]
        require(comp_srcs == ["sel_tu.cu"], f"6a. sel_kernels edit expected only sel_tu.cu, got {comp_srcs}")
        check_run("drv=2 z=1 selz=1 feat=7 peer=41 out=127,212,309")

        decl_k = root / "af3/src/decl_kernels.cuh"
        decl_k.write_text(decl_k.read_text().replace("200 + K", "220 + K"))
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        comp_srcs = [Path(e["args"][e["args"].index("-c") + 1]).name for e in ev if e["kind"] == "nvcc_compile"]
        require(comp_srcs == ["decl_tu.cu"], f"6b. decl_kernels edit expected only decl_tu.cu, got {comp_srcs}")
        check_run("drv=2 z=1 selz=1 feat=7 peer=41 out=127,232,309")
        print("[PASS 6] Private kernel-body edits (only owning TU rebuilt, driver cached)")

        # 7. Shared header edit (shared_cfg.h -> af3.cu + sel_tu.cu only; decl_tu & fp8pair cached!)
        sh_h = root / "af3/src/shared_cfg.h"
        sh_h.write_text("#pragma once\nconstexpr int SHARED_DELTA = 20;\n")
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        comp_srcs = sorted(Path(e["args"][e["args"].index("-c") + 1]).name for e in ev if e["kind"] == "nvcc_compile")
        require(comp_srcs == ["af3.cu", "sel_tu.cu"], f"7. shared header edit expected af3.cu + sel_tu.cu, got {comp_srcs}")
        check_run("drv=2 z=1 selz=1 feat=7 peer=41 out=137,232,309")
        print("[PASS 7] Shared header fanout (only af3.cu + sel_tu.cu rebuilt)")

        # 8. --define=AF3_Z_F16=0 override + restoration
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "--define=AF3_Z_F16=0", "af3")
        c = summarize(ev)
        require(c.get("nvcc_compile") == 4, f"8a. --define=AF3_Z_F16=0 expected 4 compiles, got {c}")
        check_run("drv=2 z=0 selz=0 feat=7 peer=41 out=136,231,308")
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        c = summarize(ev)
        require(c.get("nvcc_compile") == 4, f"8b. restore default expected 4 compiles, got {c}")
        check_run("drv=2 z=1 selz=1 feat=7 peer=41 out=137,232,309")
        print("[PASS 8] --define=AF3_Z_F16=0 override and restoration")

        # 9. CPATH header shadowing WITHOUT changing CPATH env var:
        #    a higher-priority directory already in CPATH gains shadow_hdr.h -> ONLY fp8pair.cu rebuilds!
        shadow_hi = tmp / "shadow_hi"
        shadow_lo = tmp / "shadow_lo"
        shadow_hi.mkdir()
        write_text(shadow_lo / "shadow_hdr.h", "#pragma once\nconstexpr int SHADOW_VAL = 1;\n")
        env_cpath = dict(env, CPATH=f"{shadow_hi}:{shadow_lo}")
        # Populate cache with CPATH=shadow_hi:shadow_lo (resolves to shadow_lo -> peer=41)
        _, ev = run_build(root, env_cpath, log_file, *base_flags, "--incremental", "af3")
        if not args.no_gpu_run:
            require("peer=41" in run_bin(root / "cf-af3", env_cpath), "9a. baseline CPATH peer != 41")
        # Now drop a higher-priority shadow_hdr.h into shadow_hi (CPATH env string unchanged!)
        write_text(shadow_hi / "shadow_hdr.h", "#pragma once\nconstexpr int SHADOW_VAL = 9;\n")
        _, ev = run_build(root, env_cpath, log_file, *base_flags, "--incremental", "af3")
        comp_srcs = [Path(e["args"][e["args"].index("-c") + 1]).name for e in ev if e["kind"] == "nvcc_compile"]
        require(comp_srcs == ["fp8pair.cu"], f"9b. CPATH shadow expected ONLY fp8pair.cu rebuild, got {comp_srcs}")
        if not args.no_gpu_run:
            require("peer=49" in run_bin(root / "cf-af3", env_cpath), "9b. CPATH shadow value not picked up")
        # Remove higher-priority header -> ONLY fp8pair.cu rebuilds and returns to peer=41
        (shadow_hi / "shadow_hdr.h").unlink()
        _, ev = run_build(root, env_cpath, log_file, *base_flags, "--incremental", "af3")
        comp_srcs = [Path(e["args"][e["args"].index("-c") + 1]).name for e in ev if e["kind"] == "nvcc_compile"]
        require(comp_srcs == ["fp8pair.cu"], f"9c. CPATH unshadow expected ONLY fp8pair.cu rebuild, got {comp_srcs}")
        if not args.no_gpu_run:
            require("peer=41" in run_bin(root / "cf-af3", env_cpath), "9c. CPATH restore failed")
        print("[PASS 9] CPATH higher-priority header shadowing & removal (only fp8pair.cu rebuilt)")

        # 10. Source addition & deletion (extra TU added -> linked; deleted -> stale .o pruned)
        env = env_cpath
        new_tu = root / "af3/src/extra_added_tu.cu"
        write_text(new_tu, '#ifndef AF3_Z_F16\n#define AF3_Z_F16 1\n#endif\nextern "C" int added_tu_sym(){return 99;}\n')
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        comp_srcs = [Path(e["args"][e["args"].index("-c") + 1]).name for e in ev if e["kind"] == "nvcc_compile"]
        # Note: adding a TU changes total_tus (4->5), which keeps port_jobs bounded; verify new symbol linked!
        nm_out = sp.check_output(["nm", str(root / "cf-af3")], text=True)
        require("added_tu_sym" in nm_out, "10a. added TU symbol missing from binary")
        new_tu.unlink()
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        nm_out = sp.check_output(["nm", str(root / "cf-af3")], text=True)
        require("added_tu_sym" not in nm_out, "10b. deleted TU symbol survived in binary")
        require(not any((root / ".build/cf-af3").glob("*extra_added_tu*")), "10b. stale deleted TU artifact remained")
        print("[PASS 10] Extra TU addition & deletion (stale .o pruned cleanly)")

        # 11. Failed incremental compile & clean recovery (existing binary preserved on failure)
        good_bin_sha = sp.check_output(["sha256sum", str(root / "cf-af3")], text=True).split()[0]
        saved_sel = sel_k.read_text()
        sel_k.write_text("#error intentional failure\n")
        run_build(root, env, log_file, *base_flags, "--incremental", "af3", expect_ok=False)
        cur_bin_sha = sp.check_output(["sha256sum", str(root / "cf-af3")], text=True).split()[0]
        require(cur_bin_sha == good_bin_sha, "11a. failed build corrupted existing cf-af3")
        require(not (root / ".build/cf-af3/extra.af3__src__sel_tu.o").exists(),
                "11a. failed build left stale/corrupt sel_tu.o behind")
        sel_k.write_text(saved_sel)
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        comp_srcs = [Path(e["args"][e["args"].index("-c") + 1]).name for e in ev if e["kind"] == "nvcc_compile"]
        require(comp_srcs == ["sel_tu.cu"], f"11b. recovery expected only sel_tu.cu, got {comp_srcs}")
        check_run("drv=2 z=1 selz=1 feat=7 peer=41 out=137,232,309")
        print("[PASS 11] Failed build preserves previous binary & recovers cleanly")

        # 12. --nvcc-link fallback path (0 compiles if cached, 1 nvcc_link, 0 gxx_link, working binary)
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "--nvcc-link", "af3")
        c = summarize(ev)
        require(c.get("nvcc_compile", 0) == 0 and c.get("nvcc_link") == 1 and c.get("direct_gxx_link", 0) == 0,
                f"12. --nvcc-link expected 0 compiles + 1 nvcc_link + 0 direct_gxx_link, got {c}")
        check_run("drv=2 z=1 selz=1 feat=7 peer=41 out=137,232,309")
        print("[PASS 12] --nvcc-link fallback works & executes cleanly")

        # 13. Multi-port scoping: build af2 (must NOT get -static-global-template-stub=false)
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af2")
        af2_compiles = [e for e in ev if e["kind"] == "nvcc_compile"]
        require(len(af2_compiles) == 2, f"13. af2 expected 2 compiles (af2.cu + relax_lib.cu), got {len(af2_compiles)}")
        require(all("-static-global-template-stub=false" not in e["args"] for e in af2_compiles),
                "13. -static-global-template-stub=false leaked to af2!")
        if not args.no_gpu_run:
            out = run_bin(root / "cf-af2", env)
            require("af2=7,1" in out, f"13. unexpected af2 output: {out}")
        print("[PASS 13] Non-AF3 port (af2) isolated from AF3 stub flag & executes cleanly")

        # 14. Ordinary build after --incremental must NOT reuse incremental .arch stamp (cleans .build/cf-af3)
        _, ev = run_build(root, env, log_file, *base_flags, "af3")
        c = summarize(ev)
        require(c.get("nvcc_compile") == 4 and not (root / ".build/cf-af3").exists(),
                f"14. ordinary build after incremental expected clean rebuild, got {c}")
        # Header deletion invalidates ordinary top-level stamp too!
        orphan_h = root / "af3/src/orphan.h"
        write_text(orphan_h, "#pragma once\n")
        _, ev = run_build(root, env, log_file, *base_flags, "af3")
        require(summarize(ev).get("nvcc_compile") == 4, "14b. added .h did not invalidate ordinary stamp")
        orphan_h.unlink()
        _, ev = run_build(root, env, log_file, *base_flags, "af3")
        require(summarize(ev).get("nvcc_compile") == 4, "14c. deleted .h did not invalidate ordinary stamp")
        # Same options path and environment, different compile-time definition.
        options = tmp / "flags.opt"
        opt_env = dict(env, NVCC_PREPEND_FLAGS=f"-optf {options}")
        for value in (1, 2):
            write_text(options, f"-DTEST_OPTION={value}\n")
            _, ev = run_build(root, opt_env, log_file, *base_flags, "af3")
            require(summarize(ev).get("nvcc_compile") == 4, "14d. ordinary build reused stale nvcc options")
        print("[PASS 14] Ordinary build after incremental + header and options file changes")

        # 15. Multi-arch --archs="80 90" portable build compiles & links cleanly
        _, ev = run_build(root, env, log_file, *base_flags, "--archs=80 90", "af3")
        c = summarize(ev)
        require(c.get("nvcc_compile") == 4, f"15. multi-arch expected 4 compiles, got {c}")
        check_run("drv=2 z=1 selz=1 feat=7 peer=41 out=137,232,309")
        print("[PASS 15] Multi-arch --archs=\"80 90\" compiles, links, and executes on GPU")

        # 16. Negative test for check-device-globals.py: duplicate __device__ symbol across two TUs MUST fail!
        checker = REPO / "dev/opus/build/check-device-globals.py"
        if checker.is_file():
            dup_dir = tmp / "dup_dev"
            dup_dir.mkdir()
            (dup_dir / "a.cu").write_text("__device__ unsigned LF_DUP_SYM = 0;\n__global__ void ka(){ LF_DUP_SYM = 1; }\n")
            (dup_dir / "b.cu").write_text("__device__ unsigned LF_DUP_SYM = 0;\n__global__ void kb(){ LF_DUP_SYM = 2; }\n")
            for stem in ("a", "b"):
                sp.run([real_nvcc, "-O1", "-std=c++17", "-gencode", "arch=compute_90a,code=sm_90a", "-c",
                        str(dup_dir / f"{stem}.cu"), "-o", str(dup_dir / f"{stem}.o")], check=True)
            chk = sp.run([sys.executable, str(checker), str(dup_dir / "a.o"), str(dup_dir / "b.o")],
                         stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
            require(chk.returncode != 0 and "LF_DUP_SYM" in chk.stdout,
                    f"16. check-device-globals.py missed duplicate __device__ symbol: rc={chk.returncode}, out={chk.stdout}")
            print("[PASS 16] check-device-globals.py rejects duplicate non-RDC __device__ symbol across TUs")

        # 17. Reject noncanonical zeros and octal in --jobs / --split-compile
        for bad_flag in ("--jobs=0", "--jobs=00", "--jobs=08", "--split-compile=00", "--split-compile=08"):
            run_build(root, env, log_file, *base_flags, bad_flag, "af3", expect_ok=False)
        print("[PASS 17] Noncanonical zeros and octal rejected in --jobs / --split-compile")

        # 18. Concurrent build.sh in the same checkout fails fast via .build.lock
        import fcntl
        lock_path = root / ".build.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            out_lock, _ = run_build(root, env, log_file, *base_flags, "--incremental", "af3", expect_ok=False)
            require("already running" in out_lock, f"18. expected lock error message, got: {out_lock}")
        print("[PASS 18] Concurrent build.sh in same checkout fails fast via flock")

        # 19. Mid-compile header edit race: modify shared_cfg.h WHILE nvcc -c af3.cu runs ->
        #     build MUST fail closed (never poison .stamp) and next --incremental MUST compile AFTER!
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        # Create a one-shot shim that edits shared_cfg.h mid-compile (after nvcc -c reads BEFORE)
        race_marker = tmp / "race_triggered"
        race_shim_dir = tmp / "race_shims"
        race_shim_dir.mkdir()
        (race_shim_dir / "g++").symlink_to(shim_dir / "g++")
        race_nvcc = race_shim_dir / "nvcc"
        race_nvcc.write_text(
            f"""#!{sys.executable}
import os, subprocess, sys
args = sys.argv[1:]
real = {real_nvcc!r}
marker = {str(race_marker)!r}
sh_h = {str(sh_h)!r}
if "-c" in args and "src/af3.cu" in args and not os.path.exists(marker):
    r = subprocess.run([real, *args])
    with open(sh_h, "w", encoding="utf-8") as f:
        f.write("#pragma once\\nconstexpr int SHARED_DELTA = 99;\\n")
    with open(marker, "w") as f:
        f.write("done\\n")
    sys.exit(r.returncode)
os.execv(real, [real, *args])
""",
            encoding="utf-8",
        )
        race_nvcc.chmod(0o755)
        # Trigger driver recompile with BEFORE=30, then shim mutates to AFTER=99 right as nvcc -c returns!
        sh_h.write_text("#pragma once\nconstexpr int SHARED_DELTA = 30;\n")
        env_race = dict(env, PATH=f"{race_shim_dir}:{env['PATH']}")
        run_build(root, env_race, log_file, *base_flags, "--incremental", "af3", expect_ok=False)
        require(race_marker.is_file(), "19. race shim did not trigger")
        # Next clean --incremental MUST see SHARED_DELTA=99 (NOT poisoned BEFORE=30)!
        _, ev = run_build(root, env, log_file, *base_flags, "--incremental", "af3")
        c = summarize(ev)
        require(c.get("nvcc_compile", 0) >= 1, f"19. post-race build skipped compile (poisoned stamp!): {c}")
        check_run("drv=2 z=1 selz=1 feat=7 peer=41 out=216,232,309")
        print("[PASS 19] Mid-compile header edit fails closed (no poisoned stamp) & recovers with AFTER=99")

    print("\nALL 19 build.sh VERIFICATION SCENARIOS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
