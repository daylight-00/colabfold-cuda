// Sequence-only residue embeddings from unquantized tower bundles.
#include "../esmc.cuh"
#include <fstream>
#include <filesystem>
#include <limits>

static int run(int argc, char** argv) {
  if (argc != 6) {
    fprintf(stderr, "usage: cf-plm MODEL BUNDLE fp32|tf32 SEQUENCES.txt OUTPUT_DIR\n");
    return 2;
  }
  const std::string model = argv[1], precision = argv[3];
  const bool esm3 = model == "esm3-small";
  Esmc e{};
  if (model == "esmc-300m") e = {0, 960, 15, 2560, 30, 0};
  else if (model == "esmc-600m") e = {0, 1152, 18, 3072, 36, 0};
  else if (esm3) e = {0, 1536, 24, 4096, 48, 0};
  else throw std::runtime_error("expected esmc-300m, esmc-600m or esm3-small");
  if (precision != "fp32" && precision != "tf32") throw std::runtime_error("expected fp32 or tf32");
  e.residualScale = float(sqrt(e.layers / 36.0));
  std::ifstream input(argv[4]);
  if (!input) throw std::runtime_error("cannot read sequence file");
  const std::string alphabet = "LAGVSERTIDPKQNFYMHWCXBUZO";
  std::vector<std::string> records;
  for (std::string s; std::getline(input, s); ) {
    if (!s.empty() && s.back() == '\r') s.pop_back();
    if (s.empty() || s.find_first_not_of(alphabet) != std::string::npos ||
        s.size() > size_t(std::numeric_limits<int>::max() / (4 * e.model) - 2))
      throw std::runtime_error("invalid sequence on line " + std::to_string(records.size()+1));
    records.push_back(s);
  }
  if (input.bad() || records.empty()) throw std::runtime_error("missing sequence data");
  std::filesystem::create_directories(argv[5]);
  M.loadBundle(argv[2], "c");
  if (lenW(towerKey("final_norm/scale")) != size_t(e.model) ||
      lenW(towerKey("blocks/0/fc2/weights")) != size_t(e.ffn)*e.model)
    throw std::runtime_error("model and weight bundle disagree");
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  if (precision == "tf32") CB(cublasSetMathMode(H, CUBLAS_TF32_TENSOR_OP_MATH));
  for (int i = 0; i < (int)M.segs.size(); ++i) M.upload(i);
  float* table = nullptr;
  if (esm3) {
    // Precomputed default tracks for sequence-only ESM3 Small Open, including BOS/EOS.
    std::vector<float> host(64 * e.model);
    std::ifstream f(std::string(argv[2]) + "/token_table.f32", std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(host.data()), host.size()*sizeof(float)) || f.peek() != EOF)
      throw std::runtime_error("expected a 64 x 1536 FP32 token_table.f32");
    table = upload(host.data(), host.size());
  }
  for (size_t i = 0; i < records.size(); ++i) {
    const std::string& s = records[i];
    std::vector<int> host{0};
    for (char c : s) host.push_back(4 + (int)alphabet.find(c));
    host.push_back(2);
    e.rows = (int)host.size();
    int* ids = scratch<int>("plm.ids", e.rows);
    int* chain = scratch<int>("plm.chain", e.rows);
    CK(cudaMemcpyAsync(ids, host.data(), e.rows*sizeof(int), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemsetAsync(chain, 0, e.rows*sizeof(int), STREAM));
    esmcTower(e, ids, chain, [&](int layer, const float* state) {
      if (layer == e.layers)
        writeNpy(std::string(argv[5]) + "/" + std::to_string(i) + ".npy",
                 download(state + e.model, s.size()*e.model), {s.size(), (size_t)e.model});
    }, nullptr, nullptr, nullptr, table, esm3);
  }
  releaseScratch();
  if (table) CK(cudaFree(table));
  CB(cublasDestroy(H));
  return 0;
}

int main(int argc, char** argv) {
  try { return run(argc, argv); }
  catch (const std::exception& e) { fprintf(stderr, "cf-plm: %s\n", e.what()); return 1; }
}
