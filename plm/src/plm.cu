// The towers used by ESMFold2 and Chai-1, without loading a folding model.
#include "../esmc.cuh"
#include "../esm2.cuh"
#include "../esm3_input.cuh"
#include "../../cpp/featurise/fetch.h"
#include <fstream>

static const std::string ALPHABET = "LAGVSERTIDPKQNFYMHWCX";

struct Record { std::string name, sequence; };

// FASTA: '>' headers (a record's name is the header's first word), sequences over any number of lines
static std::vector<Record> readFasta(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<Record> records;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line[0] == '>') {
      std::string name = line.substr(1);
      name = name.substr(0, name.find_first_of(" \t"));
      if (name.empty()) throw std::runtime_error(path + ": a record with no name");
      records.push_back({name, ""});
    } else {
      if (records.empty()) throw std::runtime_error(path + ": sequence before the first '>' header");
      for (char c : line) if (c != ' ' && c != '\t') records.back().sequence += c;
    }
  }
  if (records.empty()) throw std::runtime_error(path + ": no records");
  return records;
}

static void checkSequence(const std::string& name, const std::string& sequence) {
  if (sequence.empty()) throw std::runtime_error(name + ": empty sequence");
  if (sequence.find_first_not_of(ALPHABET) != std::string::npos)
    throw std::runtime_error(name + ": expected a single protein chain, standard uppercase letters or X");
  if (sequence.size() > 65534) throw std::runtime_error(name + ": longer than 65534 residues");
}

// int64 offsets (a float32 array, as the fold's _plm_offsets.npy is, is exact only to 2^24 residues)
static void writeOffsets(const std::string& path, const std::vector<int64_t>& offsets) {
  std::string header = "{'descr': '<i8', 'fortran_order': False, 'shape': (" + std::to_string(offsets.size()) + ",), }";
  size_t total = 10 + header.size() + 1;
  header += std::string((64 - total % 64) % 64, ' ') + "\n";
  FILE* f = openOut(path, "wb");
  fwrite("\x93NUMPY\x01\x00", 1, 8, f);
  uint16_t len = (uint16_t)header.size(); fwrite(&len, 2, 1, f);
  fwrite(header.data(), 1, header.size(), f);
  fwrite(offsets.data(), sizeof(int64_t), offsets.size(), f);
  closeNpy(f, path);
}

// Only the tower is captured. The caller updates IDs and downloads a fresh
// result for each record. Scratch addresses stay valid until the length changes.
struct EsmcReplay {
  cudaGraphExec_t exec = nullptr;
  const float* output = nullptr;
  size_t length = 0, consecutive = 0;

  EsmcReplay() = default;
  EsmcReplay(const EsmcReplay&) = delete;
  EsmcReplay& operator=(const EsmcReplay&) = delete;
  ~EsmcReplay() { reset(); }

  void reset(size_t next = 0) {
    if (exec) CK(cudaGraphExecDestroy(exec));
    exec = nullptr;
    output = nullptr;
    length = next;
    consecutive = 0;
  }

  template<class Forward> void capture(Forward forward) {
    cudaGraph_t graph = nullptr;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    forward();
    CK(cudaStreamEndCapture(STREAM, &graph));
    cudaError_t made = cudaGraphInstantiate(&exec, graph, 0);
    CK(cudaGraphDestroy(graph));
    if (made == cudaErrorMemoryAllocation) {
      cudaGetLastError();
      exec = nullptr;
      fprintf(stderr, "cf-plm: insufficient memory for the CUDA graph, running eagerly for this length\n");
      return;
    }
    CK(made);
    fprintf(stderr, "cf-plm: replaying ESM-C CUDA graph for %zu residues\n", length);
  }
};

static const char* USAGE =
  "cf-plm --model=esm2-3b|esmc-300m|esmc-600m|esmc-6b (--sequence=SEQ | --fasta=FILE) [--out=PREFIX]\n"
  "       [--layer=K] [--weights=DIR | --weights-dir=DIR] [--exact] [--no-fp8]\n"
  "cf-plm --model=esm3-small (--sequence=SEQ | --input=FILE.json) [--out=PREFIX]\n"
  "       [--weights=DIR | --weights-dir=DIR] [--exact]\n"
  "  --layer     the state after K blocks: 0 the embedding, the last (30, 36 or 80; the default) after the final\n"
  "              LayerNorm, a negative K counted back from it (-1 the last); no block past it is run\n"
  "  --sequence  one protein chain: PREFIX_embeddings.npy, one float32 row per residue\n"
  "  --graph     replay the ESM-C tower for consecutive equal-length FASTA records\n"
  "  --fasta     any number of chains, the weights loaded once: PREFIX_embeddings.npy (every record's rows in file\n"
  "              order), PREFIX_offsets.npy (int64, each record's first row and then the total) and PREFIX_ids.txt\n"
  "              (each record's name, the header's first word)\n";

static int run(int argc, char** argv) {
  processSettings(argc, argv);
  bool graph = false;
  bool exact = false, fast = false;
  std::string model, input, sequence, fasta, bundle, home, out = "plm", layerArg;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help" || a == "-h") { fputs(USAGE, stdout); return 0; }
    if (!a.find("--model=")) model = a.substr(8);
    else if (!a.find("--input=")) input = a.substr(8);
    else if (!a.find("--sequence=")) sequence = a.substr(11);
    else if (!a.find("--fasta=")) fasta = a.substr(8);
    else if (!a.find("--layer=")) layerArg = a.substr(8);
    else if (!a.find("--weights=")) bundle = a.substr(10);   // (--bundle=, its old name, rewritten by processSettings)
    else if (!a.find("--weights-dir=")) home = a.substr(14);
    else if (!a.find("--out=")) out = a.substr(6);
    else if (a == "--graph") graph = true;
    else if (a == "--exact") exact = true;
    else if (a == "--fast") fast = true;
    else throw std::runtime_error("unknown option: " + a + "\n" + USAGE);
  }
  const bool esm2Model = model == "esm2-3b";
  const bool small = model == "esmc-300m", medium = model == "esmc-600m";
  if (graph && (esm2Model || fasta.empty())) throw std::runtime_error("--graph requires ESM-C and --fasta");
  if (!home.empty() && !bundle.empty()) throw std::runtime_error("--weights= names the weights, --weights-dir= where they are fetched: give one");
  if (model == "esm3-small") {
    if (!fasta.empty() || !layerArg.empty() || sequence.empty() == input.empty() || (fast && exact) || out.empty())
      throw std::runtime_error(std::string("ESM3 requires one sequence or JSON input and exports the final layer only\n") + USAGE);
    // af3-any-model's int8 ESM3 (lm/esm3.int8.bin.zst), fetched; --weights= names another (the float lm/esm3.bin.zst)
    if (bundle.empty()) bundle = lf::fetch::blob(home.empty() ? lf::fetch::home() : home, "esm3");
    return esm3forward::embeddings(sequence, input, bundle, out, !exact);
  }
  if (!input.empty()) throw std::runtime_error("--input requires esm3-small");
  if ((!esm2Model && !small && !medium && model != "esmc-6b") || sequence.empty() == fasta.empty() || out.empty() ||
      (fast && exact))
    throw std::runtime_error(std::string("--model and one of --sequence or --fasta are required\n") + USAGE);
  if (!bundle.empty() && lf::isFloat32Export(bundle))
    throw std::runtime_error("--weights=" + bundle + " is a float32 export: cf-plm reads af3-any-model's checkpoint");
  const bool batch = !fasta.empty();
  std::vector<Record> records = batch ? readFasta(fasta) : std::vector<Record>{{"sequence", sequence}};
  for (auto& r : records) checkSequence(r.name, r.sequence);   // (every record, before any weights are fetched)
  if (bundle.empty()) {
    if (home.empty()) home = lf::fetch::home();
    // af3-any-model's int8 towers, all four (the page's int3 ESM-C bundles are 0.38 relRMS from the float model)
    bundle = lf::fetch::blob(home, esm2Model ? "esm2" : small ? "esmc_300m" : medium ? "esmc_600m" : "esmc");
  }
  const int width = small ? 960 : medium ? 1152 : 2560;
  const int layers = esm2Model ? 36 : small ? 30 : medium ? 36 : 80;
  // --layer=K: the state after K blocks (0 the embedding, layers the last after the final LayerNorm, the default; a
  // negative K counts back from it), and no block past it is run
  int layer = layers;
  if (!layerArg.empty()) {
    size_t used = 0;
    try { layer = std::stoi(layerArg, &used); } catch (...) { used = 0; }
    if (used != layerArg.size() || layerArg.empty()) throw std::runtime_error("--layer takes an integer, not " + layerArg);
    if (layer < 0) layer += layers + 1;
    if (layer < 0 || layer > layers)
      throw std::runtime_error(model + " has states 0.." + std::to_string(layers) + " (or -1..-" + std::to_string(layers + 1) +
                               "), not --layer=" + layerArg);
  }
  FAST = !exact;
  if (esm2Model) M.loadBundle(bundle, "e", nullptr, "esm2/blocks/");
  else M.loadBundle(bundle, "c", nullptr, "esmc/blocks/");
  if (esm2Model) {
    auto t = esm2::tower();
    if (t.C != width || t.layers != 36 || t.ffn != 10240) throw std::runtime_error("expected Chai-1's ESM2 3B bundle");
  } else if (!M.has(towerKey("final_norm/scale")) || lenW(towerKey("final_norm/scale")) != (size_t)width ||
             !M.has(towerKey("blocks/" + std::to_string(layers - 1) + "/attn_norm/scale")))
    throw std::runtime_error("ESM-C weights and model disagree");
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  void* workspace; CK(cudaMalloc(&workspace, 64 << 20)); CB(cublasSetWorkspace(H, workspace, 64 << 20));
  for (int i = 0; i < (int)M.segs.size(); ++i) M.upload(i);
  int ffn = 0;
  if (!esm2Model) {
    CB(cublasSetMathMode(H, FAST ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
    ffn = (int)dimOf(towerKey("blocks/0/fc2/weights"), 0);
  }
  // every record's rows streamed into one array, its shape known from the lengths before the first is computed
  std::vector<int64_t> offsets{0};
  for (auto& r : records) offsets.push_back(offsets.back() + (int64_t)r.sequence.size());
  const std::string embeddings = out + "_embeddings.npy";
  FILE* f = openNpy(embeddings, {(size_t)offsets.back(), (size_t)width});
  EsmcReplay replay;
  for (auto& r : records) {
    if (graph && replay.length != r.sequence.size()) replay.reset(r.sequence.size());
    const int n = (int)r.sequence.size();
    std::vector<int> tokens{0};
    for (char c : r.sequence) tokens.push_back(4 + (int)ALPHABET.find(c));
    tokens.push_back(2);
    int* ids = scratch<int>("plm.ids", n + 2);
    CK(cudaMemcpyAsync(ids, tokens.data(), tokens.size()*sizeof(int), cudaMemcpyHostToDevice, STREAM));
    auto save = [&](const float* x) {
      auto rows = download(x, (size_t)n * width);
      fwrite(rows.data(), sizeof(float), rows.size(), f);
    };
    if (esm2Model) {
      float* x = scratch<float>("plm.last", (size_t)n * width);
      esm2::embedChain(esm2::tower(), ids, n, x, layer < layers ? layer : -1);
      save(x);
    } else {
      Esmc e{n + 2, width, width/64, ffn, layers, 0, (float)sqrt(layers/36.)};
      int* chain = scratch<int>("plm.chain", n + 2);
      CK(cudaMemsetAsync(chain, 0, tokens.size()*sizeof(int), STREAM));
      auto forward = [&] {
        esmcTower(e, ids, chain, [&](int k, const float* x) {
          if (k == layer) replay.output = x + width;
        }, nullptr, nullptr, nullptr, layer < layers ? layer : -1, /*singleChain=*/true, /*matchFold=*/true);
      };
      // The first call sizes the scratch buffers and warms the cuBLAS plans.
      if (graph && ++replay.consecutive == 2) replay.capture(forward);
      if (replay.exec) CK(cudaGraphLaunch(replay.exec, STREAM));
      else forward();
      save(replay.output);
    }
  }
  closeNpy(f, embeddings);
  if (batch) {
    writeOffsets(out + "_offsets.npy", offsets);
    FILE* names = openOut(out + "_ids.txt", "w");
    for (auto& r : records) fprintf(names, "%s\n", r.name.c_str());
    closeNpy(names, out + "_ids.txt");
  }
  replay.reset();
  releaseScratch();
  CB(cublasDestroy(H));
  CK(cudaFree(workspace));
  return 0;
}

int main(int argc, char** argv) {
  try { return run(argc, argv); }
  catch (const std::exception& ex) { fprintf(stderr, "cf-plm: %s\n", ex.what()); return 1; }
}
