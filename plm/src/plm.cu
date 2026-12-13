// The towers used by ESMFold2 and Chai-1, without loading a folding model.
#include "../esmc.cuh"
#include "../esm2.cuh"
#include "../esm3_input.cuh"
#include "../../cpp/featurise/fetch.h"

static int run(int argc, char** argv) {
  processSettings(argc, argv);
  bool exact = false, fast = false;
  std::string model, input, sequence, bundle, home, out = "plm";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (!a.find("--model=")) model = a.substr(8);
    else if (!a.find("--input=")) input = a.substr(8);
    else if (!a.find("--sequence=")) sequence = a.substr(11);
    else if (!a.find("--bundle=")) bundle = a.substr(9);
    else if (!a.find("--weights-dir=")) home = a.substr(14);
    else if (!a.find("--out=")) out = a.substr(6);
    else if (a == "--exact") exact = true;
    else if (a == "--fast") fast = true;
    else throw std::runtime_error("unknown option: " + a);
  }
  if (model == "esm3-small") {
    if ((!bundle.empty() && !home.empty()) || sequence.empty() == input.empty() || (fast && exact) || out.empty())
      throw std::runtime_error("--model=esm3-small [--bundle=DIR | --weights-dir=DIR] (--sequence=SEQ | --input=FILE.json) [--out=PREFIX] [--fast | --exact]");
    if (bundle.empty()) {
      bundle = (home.empty() ? lf::fetch::home() : home) + "/af3am-esm3";
      if (!lf::fetch::exists(bundle + "/esm3.bin.zst"))
        throw std::runtime_error("install esm3.bin.zst in " + bundle + " or pass --bundle=DIR (see plm/README.md)");
    }
    return esm3forward::embeddings(sequence, input, bundle, out, !exact);
  }
  if (!input.empty()) throw std::runtime_error("--input requires esm3-small");
  const bool esm2Model = model == "esm2-3b";
  const bool small = model == "esmc-300m", medium = model == "esmc-600m";
  if ((!esm2Model && !small && !medium && model != "esmc-6b") || sequence.empty() || out.empty() ||
      (fast && exact) || (!home.empty() && !bundle.empty()))
    throw std::runtime_error("--model=esm2-3b|esmc-300m|esmc-600m|esmc-6b --sequence=SEQ [--bundle=DIR | --weights-dir=DIR] [--out=PREFIX] [--fast | --exact]");
  const std::string alphabet = "LAGVSERTIDPKQNFYMHWCX";
  if (sequence.find_first_not_of(alphabet) != std::string::npos || sequence.size() > 65534)
    throw std::runtime_error("expected a single protein chain, standard uppercase letters or X");
  std::vector<int> tokens{0};
  for (char c : sequence) tokens.push_back(4 + (int)alphabet.find(c));
  tokens.push_back(2);
  if (bundle.empty()) {
    if (home.empty()) home = lf::fetch::home();
    bundle = small || medium ? lf::fetch::bundle(home, small ? "esmc-300m" : "esmc")
                             : lf::fetch::blob(home, esm2Model ? "esm2" : "esmc");
  }
  const int width = small ? 960 : medium ? 1152 : 2560;
  const int layers = small ? 30 : medium ? 36 : 80;
  FAST = !exact;
  if (esm2Model) M.loadBundle(bundle, "e", nullptr, "", "esm2/blocks/");
  else M.loadBundle(bundle, "c", nullptr, "", findBlob(bundle).empty() ? "blocks/" : "esmc/blocks/");
  if (esm2Model) {
    auto t = esm2::tower();
    if (t.C != width || t.layers != 36 || t.ffn != 10240) throw std::runtime_error("expected Chai-1's ESM2 3B bundle");
  } else if (!M.has(towerKey("final_norm/scale")) || lenW(towerKey("final_norm/scale")) != (size_t)width ||
             !M.has(towerKey("blocks/" + std::to_string(layers - 1) + "/attn_norm/scale")))
    throw std::runtime_error("ESM-C weight bundle and model disagree");
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  void* workspace; CK(cudaMalloc(&workspace, 64 << 20)); CB(cublasSetWorkspace(H, workspace, 64 << 20));
  for (int i = 0; i < (int)M.segs.size(); ++i) M.upload(i);
  int n = (int)sequence.size();
  int* ids = scratch<int>("plm.ids", n + 2);
  CK(cudaMemcpyAsync(ids, tokens.data(), tokens.size()*sizeof(int), cudaMemcpyHostToDevice, STREAM));
  auto save = [&](const float* x) {
    writeNpy(out + "_embeddings.npy", download(x, sequence.size()*width), {sequence.size(), (size_t)width});
  };
  if (esm2Model) {
    float* x = scratch<float>("plm.last", sequence.size()*width);
    esm2::embedChain(esm2::tower(), ids, n, x);
    save(x);
  } else {
    CB(cublasSetMathMode(H, FAST ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
    if (FAST && M.has("c/blocks/0/qkv/weights")) {
      Wh("c/blocks/0/qkv/weights");
      compactWeights(M.at("c/blocks/0/qkv/weights").seg, towerHalf);
    }
    bool transposed = M.has("c/blocks/0/fc2/weightsT");
    int ffn = transposed ? (int)dimOf("c/blocks/0/fc2/weightsT", 1) : (int)dimOf(towerKey("blocks/0/fc2/weights"), 0);
    Esmc e{n + 2, width, width/64, ffn, layers, 0, (float)sqrt(layers/36.)};
    int* chain = scratch<int>("plm.chain", n + 2);
    CK(cudaMemsetAsync(chain, 0, tokens.size()*sizeof(int), STREAM));
    // Match EF2's fused dual LayerNorm rounding. Discard the first result (the shim input).
    // Its affine parameters have no effect on the second result read by attention.
    esmcTower(e, ids, chain, [&](int k, const float* x) {
      if (k == layers) save(x + width);
    }, scratch<float>("plm.shim", (size_t)e.rows * width), Cw("blocks/0/attn_norm/scale"), Cw("blocks/0/attn_norm/offset"));
  }
  releaseScratch();
  CB(cublasDestroy(H));
  CK(cudaFree(workspace));
  return 0;
}

int main(int argc, char** argv) {
  try { return run(argc, argv); }
  catch (const std::exception& ex) { fprintf(stderr, "cf-plm: %s\n", ex.what()); return 1; }
}
