"""Check the BF16 tensor kernel against dense FP32 attention on rounded inputs."""
import ctypes
import subprocess
import tempfile
from pathlib import Path

import torch


def main():
    major, minor = torch.cuda.get_device_capability()
    if major < 8:
        raise RuntimeError("This test needs a BF16 Tensor Core GPU")
    with tempfile.TemporaryDirectory() as tmp:
        unit = Path(tmp) / "test.cu"
        library = Path(tmp) / "test.so"
        unit.write_text("""
#include "attention.cuh"
extern "C" int run(float *x, float *out, int n, int d, bool local, int batch) {
    sf2::attentionBF<<<dim3((n+31)/32,d/64,batch),64>>>(x,out,n,d,local);
    return cudaDeviceSynchronize();
}
""")
        subprocess.run(["nvcc", "-O2", "-std=c++17", f"-arch=sm_{major}{minor}", "-shared",
                        "-Xcompiler=-fPIC", "-I", str(Path(__file__).resolve().parent / "src"),
                        str(unit), "-o", str(library)], check=True)
        run = ctypes.CDLL(str(library)).run
        run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_int]
        torch.manual_seed(32)
        torch.set_float32_matmul_precision("highest")
        worst = 0.
        for batch in (1, 5):
            for n in (1, 15, 16, 31, 32, 33, 48, 80, 128, 129, 311, 513):
                x = torch.randn(batch, n, 3, 2, 64, device="cuda") * 1.5
                q, k, v = x.bfloat16().float().permute(2, 0, 3, 1, 4)
                for local in (False, True):
                    out = x.new_empty(batch, n, 128)
                    torch.cuda.synchronize()
                    if run(x.data_ptr(), out.data_ptr(), n, 128, local, batch):
                        raise RuntimeError("CUDA attention launch failed")
                    scores = (q @ k.mT) * 0.125
                    if local:
                        r = torch.arange(n, device="cuda")
                        start = r[:, None] // 32 * 32
                        scores[..., (r < start - 48) | (r >= start + 80)] = -torch.inf
                    ref = (scores.softmax(-1) @ v).transpose(1, 2).reshape_as(out)
                    error = ((out - ref).norm() / ref.norm()).item()
                    if not error < 0.004:
                        raise RuntimeError(f"{n=} {local=} relative L2 error {error:g}")
                    worst = max(error, worst)
        print(f"48 attention cases passed, max relative L2 error {worst:g}")


if __name__ == "__main__":
    main()
