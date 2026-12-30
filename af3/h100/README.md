# H100 resident servers

The [profile](cf-h100.json) pairs two CUDA builds on H100. Each server takes prepared inputs, keeps its weights resident and writes eight samples with full confidence per seed.

| Family | Source | Server options | Recycles | Steps |
|---|---|---|---:|---:|
| af3 | [upstream 23bb1221](https://github.com/sokrypton/colabfold-cuda/commit/23bb122101eb5528ea69db6a500ee4ec67e7a567) | `--weights=… --no-fp8` | 10 | 100 |
| rosettafold3 | [research d941dac8](https://github.com/daylight-00/colabfold-cuda/commit/d941dac8b54aea3df0b05b3a37ffa46fe5b15d77) | `--bundle=… --fast --no-fp8 --conditioning-per-step --parallel-transition` | 9 | 50 |

AF3 uses Euler with the Karras schedule. RF3 uses its native sampler. Stage timing stays off. The regular build and Ada defaults are unchanged.

## Build

From the repository root, use a full Git checkout with Python 3, CUDA 12.8 and the [usual toolchain](../../README.md). The build reads the two commits and each commit's own `cpp` revision from the local Git objects. Fetch missing objects first.

```bash
git submodule update --init cpp
git fetch --no-tags --no-recurse-submodules https://github.com/sokrypton/colabfold-cuda.git 23bb122101eb5528ea69db6a500ee4ec67e7a567
git -C cpp fetch --no-tags origin d95ec54aba3dbf799cb3cb67d3f036a2dd38298d
bash af3/h100/build.sh work/h100
```

The output directory must be new. It contains two binaries, the research featuriser, the profile, the launcher and `SHA256SUMS`. Each source build needs its own checksum record. To stage the previously measured binaries instead, run `bash af3/h100/build.sh work/h100 "$AF3_BINARY" "$RF3_BINARY" "$FEATURISER"`. This path checks the two server binaries against the measured hashes and records the supplied featuriser digest.

## Serve

Set the two weight directories separately. The deployment replay used the AF3 bundle and the RF3 INT8 bundle. Keep only one bundle in each directory. The launcher uses a packaged `lib/ld-linux-x86-64.so.2` and its sibling libraries when present. Otherwise it uses the system loader.

```bash
(cd work/h100 && sha256sum -c SHA256SUMS)
CUDA_VISIBLE_DEVICES=0 python3 work/h100/serve.py af3 "$AF3_WEIGHTS" "$QUEUE_AF3"
CUDA_VISIBLE_DEVICES=1 python3 work/h100/serve.py rosettafold3 "$RF3_WEIGHTS" "$QUEUE_RF3"
```

Run the two commands in separate processes with distinct queues. Follow the native queue protocol. Each job supplies the prepared input directory, `--out=…` and `--seeds=…` on separate lines. The server supplies the profile defaults, so leave sampler, step, recycle and sample overrides out of the job. An external queue driver can read the same JSON and pass those defaults explicitly per job.
