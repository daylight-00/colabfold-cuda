# ktrace — CUPTI activity kernel tracer

A ~220-line `LD_PRELOAD` shim that records every kernel launch from CUPTI
*activity* records. It reads no performance counters, so it works where `ncu`
fails with `ERR_NVGPUCTRPERM` and needs no added privileges.

## Build and run

```bash
g++ -O2 -fPIC -shared -o libktrace.so dev/genie/ktrace.cpp \
    -I/usr/local/cuda/targets/x86_64-linux/include \
    -L/usr/local/cuda/targets/x86_64-linux/lib -lcupti

KT_OUT=k.csv KT_RAW=k.raw.csv LD_PRELOAD=./libktrace.so \
  ./cf-af3 in,in,in --bundle=... --family=openbind0 \
  --recycles=10 --samples=5 --steps=200 --seed=1 --approx=2 --spatt --out=a,b,c
```

| variable | meaning |
|---|---|
| `KT_OUT` | per-kernel aggregate CSV |
| `KT_RAW` | one row per timed launch: `start_ns,end_ns,stream,kernel` |
| `KT_RAW_GRID` | Set to `1` to append `gridX,gridY,gridZ` to `KT_RAW` for each timed launch. This distinguishes launches of the same kernel with different grid shapes. The default four columns and `KT_OUT` are unchanged. |
| `KT_SMS` | SM count for the `waves` column (default 132) |

Kernel names are mangled; pipe through `c++filt`. The **full template
specialization is preserved**, which is what makes this able to answer
"did that switch change the launched specialization?" when the output bytes are
identical by design.

## Reading it

`KT_OUT` begins with a summary comment line followed by rows sorted by total time:

```
# wall_ns=... busy_ns=... sum_kernel_ns=... idle_pct=... untimed=... reversed=... dropped=... cupti_err=...
ms,share_pct,calls,us_per_call,ctaMin,ctaMax,block,regs,smem,waves,kernel
```

- `untimed` / `reversed`: forced CUPTI flushes can deliver incomplete records
  (`start == 0` or `end == 0`) or out-of-order timestamps (`end < start`). These
  are counted separately and excluded from `wall_ns`, `busy_ns`, `ms`,
  `us_per_call`, and `KT_RAW` so they cannot skew the summary.
- `dropped` / `cupti_err`: non-zero values (along with a `stderr` warning)
  flag dropped CUPTI activity records or callback/enable/flush/iterator errors
  so partial traces are clearly distinguished from complete ones.
- `waves` is `ctaMax / KT_SMS` and is only a hint: it ignores how many CTAs are
  co-resident per SM, so a kernel with `waves > 1` but a small register and
  shared-memory footprint may still be fully resident. Check `regs` and `smem`
  before concluding anything about occupancy.

**For overlap, use `KT_RAW`, not the header.** Sort by `start_ns`, split the
timeline on multi-ms gaps as a heuristic for call boundaries to isolate one
warm call, then within that single call compare the sum of `end - start`
against the union of the spans. `sum / union` is the **average overlapping
kernel intervals during kernel-busy time**. Note that this measure includes
overlaps from dependent launches (e.g., tail/prolog overlap across launches)
and cannot by itself establish simultaneous SM residency. Dividing a summed
kernel time from one run by a wall time from another run does not measure it.

Example, OB0 `--approx=2 --spatt`, 200 tokens, one H100 SXM, one warm call:

```
span 351.5 ms   sum 414.3 ms   union 257.6 ms   sum/union 1.608   streams 60
```

Profiling inflates the span, so treat `span` and `idle_pct` as relative between
arms rather than absolute.
