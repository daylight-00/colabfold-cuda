#pragma once
#include "esm3_encoder.cuh"
#include "../cpp/featurise/json.h"
#include "../cpp/featurise/fetch.h"

namespace esm3forward {
// ESM3's local frame uses CA as origin and the C -> CA axis. Atom37 has
// N, CA, C first, so a backbone-only input has the same layout.
inline void frame(Row& r, const lf::Json& residue) {
  if (residue.isNull()) return;
  if (!residue.isArray() || (residue.a.size()!=3 && residue.a.size()!=37))
    throw std::runtime_error("expected N, CA, C or atom37 coordinates per residue");
  float p[3][3]{};
  int present=0;
  for (size_t i=0; i<residue.a.size(); ++i) {
    const auto& atom=residue.a[i];
    if (atom.isNull()) continue;
    if (!atom.isArray() || atom.a.size()!=3) throw std::runtime_error("expected xyz or null");
    for (int j=0; j<3; ++j) {
      const auto& value=atom.a[j];
      if (!value.isNumber() || !(std::abs(value.n)<1e6)) throw std::runtime_error("invalid coordinate");
      if (i<3) p[i][j]=float(value.n);
    }
    r.confidence=1;
    if (i<3) ++present;
  }
  if (present!=3) return;
  float x[3], y[3];
  auto dot=[](const float* a,const float* b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; };
  auto unit=[&](float* v) {
    float norm=std::sqrt(dot(v,v)+1e-10f);
    for (int d=0; d<3; ++d) v[d]/=norm;
  };
  for (int d=0; d<3; ++d) {
    r.origin[d]=p[1][d];
    x[d]=p[1][d]-p[2][d];
    y[d]=p[0][d]-p[1][d];
  }
  unit(x);
  float xy=dot(x,y);
  for (int d=0; d<3; ++d) y[d]-=xy*x[d];
  unit(y);
  for (int d=0; d<3; ++d) {
    int a=(d+1)%3, b=(d+2)%3;
    r.rotation[3*d]=x[d];
    r.rotation[3*d+1]=y[d];
    r.rotation[3*d+2]=x[a]*y[b]-x[b]*y[a];
  }
  r.valid=1;
}

inline void structureTokens(std::vector<Row>& rows) {
  const int n=int(rows.size())-2, k=std::min(n,16), chunk=256;
  std::vector<std::pair<float,int>> distances(n);
  std::vector<Row> group(chunk*k);
  Row* device=scratch<Row>("vq.rows",chunk*k);
  int* ids=scratch<int>("vq.codes",chunk);
  for (int start=1; start<=n; start+=chunk) {
    int count=std::min(chunk,n-start+1);
    for (int q=start; q<start+count; ++q) {
      for (int i=1; i<=n; ++i) {
        float d2=0;
        for (int d=0; d<3; ++d) {
          float dx=rows[q].origin[d]-rows[i].origin[d];
          d2+=dx*dx;
        }
        distances[i-1]={rows[q].valid && rows[i].valid ? d2 : INFINITY,i};
      }
      std::partial_sort(distances.begin(),distances.begin()+k,distances.end());
      if (!rows[q].valid) distances[0].second=q;
      for (int j=0; j<k; ++j) {
        int i=distances[j].second;
        Row& neighbor=group[(q-start)*k+j];
        neighbor=rows[i];
        neighbor.seq=33+std::clamp(i-distances[0].second,-32,32);
      }
    }
    CK(cudaMemcpyAsync(device,group.data(),count*k*sizeof(Row),cudaMemcpyHostToDevice,STREAM));
    encodeNeighborhoods(device,count,k,ids);
    int codes[chunk];
    CK(cudaMemcpyAsync(codes,ids,count*sizeof(int),cudaMemcpyDeviceToHost,STREAM));
    CK(cudaStreamSynchronize(STREAM));
    for (int j=0; j<count; ++j) rows[start+j].structure=codes[j];
  }
  releaseScratch();
}

// Check the fixed kernel layouts before uploading any weights.
inline void validateWeights() {
  auto shape = [](const std::string& name, std::initializer_list<size_t> dims) {
    std::string key = "c/" + name;
    bool ok = M.has(key) && M.at(key).kind == 't' && M.meta(key + "#r") == dims.size();
    int i = 0;
    for (size_t d : dims) ok = ok && dimOf(key, i++) == d;
    if (!ok) throw std::runtime_error("missing or mis-shaped ESM3 tensor: " + name);
  };
  if (M.has("c/heads/sequence_head/0/weight"))
    throw std::runtime_error("expected esm3/convert.py --embeddings-only bundle");
  shape("embed/weights", {64,C});
  shape("tracks/function", {8,260,192});
  shape("tracks/residue", {1478,C});
  shape("tracks/ss8", {11,C});
  shape("tracks/sasa", {19,C});
  shape("tracks/structure_tokens", {4101,C});
  shape("tracks/plddt", {2,C});
  shape("tracks/structure_per_res_plddt", {2,C});
  shape("geom/proj", {C,3840});
  shape("geom/out_proj", {768,C});
  shape("geom/s_norm", {C});
  shape("geom/rotation_scale_per_head", {Heads});
  shape("geom/distance_scale_per_head", {Heads});
  for (int i=0; i<48; ++i) {
    std::string p = "blocks/" + std::to_string(i) + "/";
    for (auto name : {"attn_norm/scale", "attn_norm/offset", "ffn_norm/scale", "ffn_norm/offset",
                      "k_norm/scale", "q_norm/scale"}) shape(p+name, {C});
    shape(p+"qkv/weights", {C,3*C});
    shape(p+"attn_out/weights", {C,C});
    shape(p+"fc1/weights", {C,8192});
    shape(p+"fc2/weights", {4096,C});
  }
  shape("vq/relative_positional_embedding/embedding/weight", {66,1024});
  shape("vq/codebook/embeddings", {4096,128});
  shape("vq/pre_vq_proj/weight", {1024,128});
  shape("vq/pre_vq_proj/bias", {128});
  for (int i=0; i<2; ++i) {
    std::string p = "vq/transformer/blocks/" + std::to_string(i) + "/";
    shape(p+"geom_attn/rotation_scale_per_head", {128});
    shape(p+"geom_attn/distance_scale_per_head", {128});
    for (auto name : {"geom_attn/s_norm/weight", "geom_attn/s_norm/bias", "ffn/0/weight", "ffn/0/bias"})
      shape(p+name, {1024});
    auto linear = [&](const std::string& name, size_t in, size_t out) {
      shape(p+name+"/weight", {in,out});
      shape(p+name+"/bias", {out});
    };
    linear("geom_attn/proj", 1024,1920);
    linear("geom_attn/out_proj", 384,1024);
    linear("ffn/1", 1024,8192);
    linear("ffn/3", 4096,1024);
  }
}

inline void embedOne(std::string seq, const std::string& text, const std::string& out, TowerPrecision precision) {
  lf::Json input;
  if (seq.empty()) {
    input=lf::JsonReader(text,true).parse();
    for (const auto& field:input.o)
      if (field.first!="sequence" && field.first!="coordinates") throw std::runtime_error("unexpected field: "+field.first);
    auto s=input.get("sequence");
    if (!s || !s->isString()) throw std::runtime_error("expected sequence string");
    seq=s->s;
  }
  const std::string alphabet="LAGVSERTIDPKQNFYMHWCXBUZO";
  if (seq.empty() || seq.size()>65534 || seq.find_first_not_of(alphabet)!=std::string::npos)
    throw std::runtime_error("expected one non-empty protein sequence (up to 65534 residues)");
  auto xyz=input.get("coordinates");
  if (xyz && (!xyz->isArray() || xyz->a.size()!=seq.size())) throw std::runtime_error("sequence and coordinates must match");
  std::vector<Row> rows(seq.size()+2);
  rows.front().structure=4098;
  rows.back().seq=2;
  rows.back().structure=4097;
  for (size_t i=0; i<seq.size(); ++i) {
    rows[i+1].seq=4+int(alphabet.find(seq[i]));
    rows[i+1].structure=4096;
    if (xyz) frame(rows[i+1],xyz->a[i]);
  }
  if (xyz) structureTokens(rows);
  const float* x=backbone(rows, {}, false, precision);
  writeNpy(out,download(x+C,seq.size()*C),{seq.size(),C});
  releaseScratch();
}

inline int embeddings(int argc, char** argv) {
  std::map<std::string,std::string> args;
  TowerPrecision precision = TowerPrecision::FP32;
  bool mode = false;
  for (int i=1; i<argc; ++i) {
    std::string arg=argv[i];
    if (arg=="--exact" || arg=="--tf32" || arg=="--fast") {
      if (mode) throw std::runtime_error("choose one of --exact, --tf32 or --fast");
      mode = true;
      if (arg=="--fast") precision = TowerPrecision::BF16;
      if (arg=="--tf32") precision = TowerPrecision::TF32;
      continue;
    }
    auto pos=arg.find('=');
    auto key=arg.substr(0,pos);
    if ((key!="--model" && key!="--bundle" && key!="--weights-dir" && key!="--sequence" &&
         key!="--input" && key!="--inputs" && key!="--out") || pos==std::string::npos ||
        pos+1==arg.size() || !args.emplace(key,arg.substr(pos+1)).second)
      throw std::runtime_error("invalid or repeated option: "+key);
  }
  bool batch=args.count("--inputs");
  if (args["--model"]!="esm3-small" || (args.count("--bundle") && args.count("--weights-dir")) ||
      args.count("--sequence")+args.count("--input")+batch!=1 || (batch && !args.count("--out")))
    throw std::runtime_error("--model=esm3-small [--bundle=DIR | --weights-dir=DIR] (--sequence=SEQ | --input=FILE.json | --inputs=FILE.jsonl --out=DIR) [--exact | --tf32 | --fast]");
  std::string bundle=args["--bundle"];
  if (bundle.empty()) {
    bundle=(args.count("--weights-dir") ? args.at("--weights-dir") : lf::fetch::home())+"/af3am-esm3";
    if (!lf::fetch::exists(bundle+"/esm3.bin.zst"))
      throw std::runtime_error("install esm3.bin.zst in "+bundle+" or pass --bundle=DIR");
  }
  std::string out=args.count("--out") ? args.at("--out") : "esm3";
  std::ifstream file;
  if (!args.count("--sequence")) {
    file.open(args.at(batch ? "--inputs" : "--input"));
    if (!file) throw std::runtime_error("cannot open input JSON");
  }
  if (batch && std::filesystem::exists(out)) throw std::runtime_error("choose a new output directory");
  M.loadBundle(bundle,"c");
  validateWeights();
  CB(cublasCreate(&H)); CB(cublasSetStream(H,STREAM));
  for (int i=0; i<(int)M.segs.size(); ++i) M.upload(i);
  // Keep the discrete structure token assignment in FP32, including on the fast path.
  bool fast = precision == TowerPrecision::BF16;
  bool bf16 = fast && bf16Kernels();
  if (bf16) {
    auto project = [](const std::string& k) {
      return towerHalf(k) || k == "c/geom/proj" || k == "c/geom/out_proj";
    };
    int seg = M.at("c/geom/proj").seg;
    size_t extra = M.segs[seg].deviceBytes;
    for (const auto& [k,e] : M.index)
      if (e.kind == 't' && e.seg == seg && project(k)) extra -= 2 * e.length;
    bf16 = roomFor(extra);
    if (bf16) {
      for (const auto& [k,e] : M.index)
        if (e.kind == 't' && e.seg == seg && project(k)) Wbf(k);
      compactWeights(seg, project);
    }
  }
  if (fast && !bf16) {
    fprintf(stderr, "ESM3: BF16 kernels or workspace unavailable, using FP32\n");
    precision=TowerPrecision::FP32;
  }
  if (batch) {
    if (!std::filesystem::create_directories(out)) throw std::runtime_error("choose a new output directory");
    std::string line;
    size_t i=0;
    while (std::getline(file,line)) {
      try {
        embedOne({},line,out+"/"+std::to_string(i)+".npy",precision);
      } catch (const std::exception& e) {
        throw std::runtime_error("input line "+std::to_string(i+1)+": "+e.what());
      }
      ++i;
    }
    if (!i || file.bad()) throw std::runtime_error("empty or unreadable JSONL input");
  } else {
    std::string text;
    if (file.is_open()) text.assign(std::istreambuf_iterator<char>(file),{});
    embedOne(args["--sequence"],text,out+"_embeddings.npy",precision);
  }
  CB(cublasDestroy(H));
  return 0;
}
}  // namespace esm3forward
