// Sequence-only residue embeddings from unquantized tower bundles.
#include "../esmc.cuh"
#include "../esm2.cuh"
#include "../esm3.cuh"
#include "../esm3_encoder.cuh"
#include "../esm3_input.cuh"
#include "../esm3_decoder.cuh"
#include "../esm3_function.cuh"
#include <fstream>
#include <filesystem>
#include <limits>

static int run(int argc, char** argv) {
  if (argc>1 && !strncmp(argv[1],"--",2)) return esm3forward::embeddings(argc,argv);
  bool attentions = argc == 7 && !strcmp(argv[1], "esm3-forward") && !strcmp(argv[6], "--attentions");
  bool batching = argc == 7 && !strncmp(argv[1], "esmc-", 5) && !strncmp(argv[6], "--batch-size=", 13);
  bool eager = argc == 7 && !strncmp(argv[1], "esmc-", 5) && !strcmp(argv[6], "--no-graph");
  if (argc != 6 && !attentions && !batching && !eager) {
    fprintf(stderr, "usage: cf-plm MODEL BUNDLE fp32|tf32|bf16 SEQUENCES.txt OUTPUT_DIR [--batch-size=N | --no-graph]\n");
    return 2;
  }
  const std::string model = argv[1], precision = argv[3];
  if (model == "esm3-function" && precision == "fp32") return esm3forward::functionDecoder(argv[2],argv[4],argv[5]);
  if (model == "esm3-decode" && precision == "fp32") return esm3forward::structureDecoder(argv[2],argv[4],argv[5]);
  if (model == "esm3-encode" && precision == "fp32") return esm3forward::structureEncoder(argv[2],argv[4],argv[5]);
  if (model == "esm3-forward") return esm3forward::run(argv[2], precision, argv[4], argv[5], attentions);
  const bool esm3 = model == "esm3-small";
  const bool isEsm2 = model.rfind("esm2-", 0) == 0;
  Esmc e{};
  size_t limit = batching ? esm3forward::esmcBatchSize(argv[6]+13) : 1;
  const bool esmc = model.rfind("esmc-", 0) == 0;
  if (esmc) e = esm3forward::esmcSpec(model);
  else if (esm3) e = {0, 1536, 24, 4096, 48, 0};
  else if (model == "esm2-8m") e = {0, 320, 20, 1280, 6, 0};
  else if (model == "esm2-35m") e = {0, 480, 20, 1920, 12, 0};
  else if (model == "esm2-150m") e = {0, 640, 20, 2560, 30, 0};
  else if (model == "esm2-650m") e = {0, 1280, 20, 5120, 33, 0};
  else if (model == "esm2-3b") e = {0, 2560, 40, 10240, 36, 0};
  else if (model == "esm2-15b") e = {0, 5120, 40, 20480, 48, 0};
  else throw std::runtime_error("unknown PLM: " + model);
  if (precision != "fp32" && precision != "tf32" && !(esmc && precision == "bf16"))
    throw std::runtime_error("expected fp32 or tf32 (ESM-C also accepts bf16)");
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
  M.loadBundle(argv[2], isEsm2 ? "e" : "c");
  if (esmc) esm3forward::validateWeights(&e);
  else if (isEsm2) {
    if (lenW("e/esm2/final_norm/scale") != size_t(e.model) ||
        lenW("e/" + esm2::blockName(e.layers-1, "qkv", "weights")) != 3ull*e.model*e.model)
      throw std::runtime_error("ESM2 model and weight bundle disagree");
  } else if (lenW(towerKey("final_norm/scale")) != size_t(e.model) ||
      lenW(towerKey("blocks/0/fc2/weights")) != size_t(e.ffn)*e.model)
    throw std::runtime_error("model and weight bundle disagree");
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  if (precision == "tf32") CB(cublasSetMathMode(H, CUBLAS_TF32_TENSOR_OP_MATH));
  TowerPrecision mode = precision == "bf16" ? TowerPrecision::BF16 :
                        precision == "tf32" ? TowerPrecision::TF32 : TowerPrecision::FP32;
  if (esmc) mode = esm3forward::uploadTower(mode, false);
  else for (int i = 0; i < (int)M.segs.size(); ++i) M.upload(i);
  float* table = nullptr;
  if (esm3) {
    // Precomputed default tracks for sequence-only ESM3 Small Open, including BOS/EOS.
    std::vector<float> host(64 * e.model);
    std::ifstream f(std::string(argv[2]) + "/token_table.f32", std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(host.data()), host.size()*sizeof(float)) || f.peek() != EOF)
      throw std::runtime_error("expected a 64 x 1536 FP32 token_table.f32");
    table = upload(host.data(), host.size());
  }
  esm3forward::EsmcBatcher queue{e, mode, limit, !eager, {}, {}};
  for (size_t i = 0; i < records.size(); ++i) {
    const std::string& s = records[i];
    if (esmc) {
      esm3forward::embedOne(s, {}, std::string(argv[5]) + "/" + std::to_string(i) + ".npy", mode, &queue);
      continue;
    }
    std::vector<int> host{0};
    for (char c : s) host.push_back(4 + (int)alphabet.find(c));
    host.push_back(2);
    e.rows = (int)host.size();
    int* ids = scratch<int>("plm.ids", e.rows);
    int* chain = scratch<int>("plm.chain", e.rows);
    CK(cudaMemcpyAsync(ids, host.data(), e.rows*sizeof(int), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemsetAsync(chain, 0, e.rows*sizeof(int), STREAM));
    if (isEsm2) {
      float* output = scratch<float>("esm2.result", s.size()*e.model);
      esm2::embedChain({e.layers, e.model, e.heads, e.ffn, 0.88f}, ids, (int)s.size(), output, true);
      writeNpy(std::string(argv[5]) + "/" + std::to_string(i) + ".npy",
               download(output, s.size()*e.model), {s.size(), (size_t)e.model});
      continue;
    }
    esmcTower(e, ids, chain, [&](int layer, const float* state) {
      if (layer == e.layers)
        writeNpy(std::string(argv[5]) + "/" + std::to_string(i) + ".npy",
                 download(state + e.model, s.size()*e.model), {s.size(), (size_t)e.model});
    }, nullptr, nullptr, nullptr, table, esm3, TowerPrecision::FP32, /*singleChain=*/true);
  }
  queue.finish();
  releaseScratch();
  if (table) CK(cudaFree(table));
  CB(cublasDestroy(H));
  return 0;
}

int main(int argc, char** argv) {
  try { return run(argc, argv); }
  catch (const std::exception& e) { fprintf(stderr, "cf-plm: %s\n", e.what()); return 1; }
}
