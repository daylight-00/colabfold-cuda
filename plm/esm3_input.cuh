#pragma once
#include "esm3_encoder.cuh"
#include "../cpp/featurise/json.h"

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

inline int embeddings(int argc, char** argv) {
  std::map<std::string,std::string> args;
  for (int i=1; i<argc; ++i) {
    std::string arg=argv[i];
    auto pos=arg.find('=');
    auto key=arg.substr(0,pos);
    if ((key!="--model" && key!="--bundle" && key!="--sequence" && key!="--input" && key!="--out")
        || pos==std::string::npos || pos+1==arg.size() || !args.emplace(key,arg.substr(pos+1)).second)
      throw std::runtime_error("invalid or repeated option: "+key);
  }
  if (args["--model"]!="esm3-small" || !args.count("--bundle") || args.count("--sequence")==args.count("--input"))
    throw std::runtime_error("--model=esm3-small --bundle=DIR (--sequence=SEQ | --input=FILE.json) [--out=PREFIX]");
  lf::Json input;
  std::string seq;
  if (args.count("--input")) {
    std::ifstream file(args.at("--input"));
    if (!file) throw std::runtime_error("cannot open input JSON");
    std::string text((std::istreambuf_iterator<char>(file)),{});
    input=lf::JsonReader(text,true).parse();
    for (const auto& field:input.o)
      if (field.first!="sequence" && field.first!="coordinates") throw std::runtime_error("unexpected field: "+field.first);
    auto s=input.get("sequence");
    if (!s || !s->isString()) throw std::runtime_error("expected sequence string");
    seq=s->s;
  } else seq=args.at("--sequence");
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
  std::string out=(args.count("--out") ? args.at("--out") : "esm3")+"_embeddings.npy";
  M.loadBundle(args.at("--bundle"),"c");
  if (!M.has("c/geom/proj") || !M.has("c/vq/codebook/embeddings") || M.has("c/heads/sequence_head/0/weight")
      || lenW("c/geom/proj")!=3840*C || lenW("c/vq/codebook/embeddings")!=4096*128)
    throw std::runtime_error("expected esm3/convert.py --embeddings-only bundle");
  CB(cublasCreate(&H)); CB(cublasSetStream(H,STREAM));
  for (int i=0; i<(int)M.segs.size(); ++i) M.upload(i);
  if (xyz) structureTokens(rows);
  const float* x=backbone(rows);
  writeNpy(out,download(x+C,seq.size()*C),{seq.size(),C});
  releaseScratch();
  CB(cublasDestroy(H));
  return 0;
}
}  // namespace esm3forward
