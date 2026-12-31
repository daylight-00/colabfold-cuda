// (genie) CUPTI activity-only kernel tracer for cf-af3.
//
// Activity records only - no performance counters, so it works on hosts where
// ncu fails with ERR_NVGPUCTRPERM and needs no added privileges.
//
// Build:
//   g++ -O2 -fPIC -shared -o libktrace.so dev/genie/ktrace.cpp
//       -I/usr/local/cuda/targets/x86_64-linux/include
//       -L/usr/local/cuda/targets/x86_64-linux/lib -lcupti
//
// Run:
//   KT_OUT=k.csv KT_RAW=k.raw.csv LD_PRELOAD=./libktrace.so ./cf-af3 ...
//
// KT_OUT is a per-kernel aggregate (ms, calls, ctaMin/ctaMax, block, regs,
// smem, waves); KT_RAW is one row per timed launch (start_ns, end_ns, stream,
// kernel) for overlap analysis. The full template specialization is preserved,
// so this also settles whether a switch changed the launched specialization
// when the output bytes are identical by design.
#include <cupti.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {
struct Agg {
  unsigned long long ns = 0, n = 0, timed = 0, untimed = 0, reversed = 0;
  unsigned ctaMin = 0xffffffffu, ctaMax = 0, blk = 0, regs = 0, smem = 0;
};
struct Raw { unsigned long long s, e; unsigned stream; int name; };

std::map<std::string, Agg> g_agg;
std::map<std::string, int> g_nameIdx;
std::vector<std::string> g_names;
std::vector<Raw> g_raw;
// Keep the default raw record size unchanged for long traces.
struct Grid { int x, y, z; };
std::vector<Grid> g_grids;
bool g_wantGrid = false;
std::vector<std::pair<unsigned long long, unsigned long long>> g_spans;
std::mutex g_mu;
unsigned long long g_first = 0, g_last = 0, g_busy = 0;
unsigned long long g_untimed = 0, g_reversed = 0, g_dropped = 0;
CUptiResult g_regErr = CUPTI_SUCCESS;
CUptiResult g_enableErr = CUPTI_SUCCESS;
CUptiResult g_flushErr = CUPTI_SUCCESS;
CUptiResult g_iterErr = CUPTI_SUCCESS;
CUptiResult g_dropErr = CUPTI_SUCCESS;
bool g_wantRaw = false;

void logCuptiErr(const char* op, CUptiResult st) {
  if (st == CUPTI_SUCCESS) return;
  const char* msg = nullptr;
  cuptiGetResultString(st, &msg);
  fprintf(stderr, "[ktrace] CUPTI %s failed: %d (%s)\n", op, (int)st, msg ? msg : "unknown");
}

void bufReq(uint8_t** buf, size_t* size, size_t* maxRecs) {
  const size_t sz = 8u << 20;
  uint8_t* p = (uint8_t*)aligned_alloc(4096, sz);
  *buf = p;
  *size = p ? sz : 0;
  *maxRecs = 0;
}

void bufDone(CUcontext ctx, uint32_t streamId, uint8_t* buf, size_t, size_t valid) {
  CUpti_Activity* rec = nullptr;
  std::lock_guard<std::mutex> lk(g_mu);
  if (valid > 0) {
    CUptiResult st = CUPTI_SUCCESS;
    while ((st = cuptiActivityGetNextRecord(buf, valid, &rec)) == CUPTI_SUCCESS) {
      if (rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL &&
          rec->kind != CUPTI_ACTIVITY_KIND_KERNEL)
        continue;
      auto* k = (CUpti_ActivityKernel9*)rec;
      const char* nm = k->name ? k->name : "?";
      const unsigned long long ks = k->start, ke = k->end;

      Agg& a = g_agg[nm];
      a.n += 1;
      const unsigned ctas = (unsigned)k->gridX * (unsigned)k->gridY * (unsigned)k->gridZ;
      if (ctas < a.ctaMin) a.ctaMin = ctas;
      if (ctas > a.ctaMax) a.ctaMax = ctas;
      a.blk = (unsigned)k->blockX * (unsigned)k->blockY * (unsigned)k->blockZ;
      a.regs = k->registersPerThread;
      a.smem = (unsigned)(k->staticSharedMemory + k->dynamicSharedMemory);

      // Forced flush can deliver incomplete records (start==0 or end==0); guard
      // against missing or reversed timestamps before updating spans/durations/raw.
      if (ks == 0 || ke == 0) {
        ++a.untimed;
        ++g_untimed;
        continue;
      }
      if (ke < ks) {
        ++a.reversed;
        ++g_reversed;
        continue;
      }

      a.ns += ke - ks;
      a.timed += 1;
      if (!g_first || ks < g_first) g_first = ks;
      if (ke > g_last) g_last = ke;
      g_spans.emplace_back(ks, ke);

      if (g_wantRaw) {
        auto it = g_nameIdx.find(nm);
        int idx;
        if (it == g_nameIdx.end()) {
          idx = (int)g_names.size();
          g_names.emplace_back(nm);
          g_nameIdx[nm] = idx;
        } else {
          idx = it->second;
        }
        g_raw.push_back(Raw{ks, ke, (unsigned)k->streamId, idx});
        if (g_wantGrid) g_grids.push_back(Grid{k->gridX, k->gridY, k->gridZ});
      }
    }
    if (st != CUPTI_ERROR_MAX_LIMIT_REACHED) {
      if (g_iterErr == CUPTI_SUCCESS) g_iterErr = st;
      logCuptiErr("cuptiActivityGetNextRecord", st);
    }
  }
  size_t dropped = 0;
  CUptiResult dst = cuptiActivityGetNumDroppedRecords(ctx, streamId, &dropped);
  if (dst == CUPTI_SUCCESS) {
    g_dropped += (unsigned long long)dropped;
  } else {
    if (g_dropErr == CUPTI_SUCCESS) g_dropErr = dst;
    logCuptiErr("cuptiActivityGetNumDroppedRecords", dst);
  }
  free(buf);
}

unsigned long long unionNs(std::vector<std::pair<unsigned long long, unsigned long long>>& v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  unsigned long long u = 0, cs = v[0].first, ce = v[0].second;
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i].first > ce) { u += ce - cs; cs = v[i].first; ce = v[i].second; }
    else if (v[i].second > ce) { ce = v[i].second; }
  }
  return u + (ce - cs);
}

void dump() {
  std::lock_guard<std::mutex> lk(g_mu);
  g_busy = unionNs(g_spans);

  const int cuptiErr =
      (g_regErr != CUPTI_SUCCESS ? 1 : 0) |
      (g_enableErr != CUPTI_SUCCESS ? 2 : 0) |
      (g_flushErr != CUPTI_SUCCESS ? 4 : 0) |
      (g_iterErr != CUPTI_SUCCESS ? 8 : 0) |
      (g_dropErr != CUPTI_SUCCESS ? 16 : 0);

  if (g_untimed || g_reversed || g_dropped || cuptiErr) {
    fprintf(stderr,
            "[ktrace] WARNING: partial trace (untimed=%llu reversed=%llu dropped=%llu "
            "cupti_err=0x%x reg=%d enable=%d flush=%d iter=%d drop=%d)\n",
            g_untimed, g_reversed, g_dropped, (unsigned)cuptiErr,
            (int)g_regErr, (int)g_enableErr, (int)g_flushErr, (int)g_iterErr, (int)g_dropErr);
  }

  if (const char* out = getenv("KT_OUT")) {
    FILE* f = fopen(out, "w");
    if (f) {
      std::vector<std::pair<std::string, Agg>> v(g_agg.begin(), g_agg.end());
      std::sort(v.begin(), v.end(),
                [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
      unsigned long long tot = 0;
      for (const auto& p : v) tot += p.second.ns;
      const unsigned long long wall = g_last > g_first ? g_last - g_first : 0;
      fprintf(f,
              "# wall_ns=%llu busy_ns=%llu sum_kernel_ns=%llu idle_pct=%.2f "
              "untimed=%llu reversed=%llu dropped=%llu cupti_err=%d\n",
              wall, g_busy, tot, wall ? 100.0 * (1.0 - (double)g_busy / (double)wall) : 0.0,
              g_untimed, g_reversed, g_dropped, cuptiErr);
      fprintf(f, "ms,share_pct,calls,us_per_call,ctaMin,ctaMax,block,regs,smem,waves,kernel\n");
      const double sms = getenv("KT_SMS") ? atof(getenv("KT_SMS")) : 132.0;
      for (const auto& p : v) {
        const Agg& a = p.second;
        fprintf(f, "%.3f,%.3f,%llu,%.2f,%u,%u,%u,%u,%u,%.2f,\"%s\"\n", a.ns / 1e6,
                tot ? 100.0 * a.ns / tot : 0.0, a.n, a.timed ? a.ns / 1e3 / a.timed : 0.0,
                a.ctaMin == 0xffffffffu ? 0u : a.ctaMin, a.ctaMax, a.blk, a.regs, a.smem,
                sms > 0 ? a.ctaMax / sms : 0.0, p.first.c_str());
      }
      fclose(f);
    } else {
      fprintf(stderr, "[ktrace] failed to open KT_OUT=%s for writing\n", out);
    }
  }

  if (const char* rp = getenv("KT_RAW")) {
    FILE* g = fopen(rp, "w");
    if (g) {
      fprintf(g, "start_ns,end_ns,stream,kernel%s\n", g_wantGrid ? ",gridX,gridY,gridZ" : "");
      for (size_t i = 0; i < g_raw.size(); ++i) {
        const auto& r = g_raw[i];
        const char* name = g_names[(size_t)r.name].c_str();
        if (g_wantGrid) {
          const auto& grid = g_grids[i];
          fprintf(g, "%llu,%llu,%u,\"%s\",%d,%d,%d\n", r.s, r.e, r.stream, name, grid.x, grid.y, grid.z);
        } else {
          fprintf(g, "%llu,%llu,%u,\"%s\"\n", r.s, r.e, r.stream, name);
        }
      }
      fclose(g);
    } else {
      fprintf(stderr, "[ktrace] failed to open KT_RAW=%s for writing\n", rp);
    }
  }
}

struct Init {
  Init() {
    g_wantRaw = getenv("KT_RAW") != nullptr;
    const char* grid = getenv("KT_RAW_GRID");
    g_wantGrid = grid && grid[0] == '1' && grid[1] == '\0';
    g_regErr = cuptiActivityRegisterCallbacks(bufReq, bufDone);
    logCuptiErr("cuptiActivityRegisterCallbacks", g_regErr);
    if (g_regErr == CUPTI_SUCCESS) {
      g_enableErr = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
      logCuptiErr("cuptiActivityEnable", g_enableErr);
    }
    atexit([] {
      if (g_regErr == CUPTI_SUCCESS && g_enableErr == CUPTI_SUCCESS) {
        g_flushErr = cuptiActivityFlushAll(1);
        logCuptiErr("cuptiActivityFlushAll", g_flushErr);
      }
      dump();
    });
  }
} g_init;
}  // namespace
