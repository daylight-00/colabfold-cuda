// CUDA storage, local FP32 safetensors and mmCIF output. The executable never downloads weights.
#pragma once
#include "../../cpp/featurise/json.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>

namespace sf2 {
namespace fs = std::filesystem;
using std::string;
using std::vector;

void check(bool ok, const string& what) {
    if (!ok) throw std::runtime_error(what);
}
void gpu(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS failure " + std::to_string(int(status)));
}
int blocks(int n) { return (n + 255) / 256; }

struct Matrix {
    int rows = 0, cols = 0;
    std::shared_ptr<float> data;
    Matrix() = default;
    Matrix(int r, int c) : rows(r), cols(c) {
        check(r > 0 && c > 0 && int64_t(r)*c <= INT_MAX-256, "Invalid matrix size");
        float* ptr;
        gpu(cudaMallocAsync(&ptr, bytes(), cudaStreamPerThread));
        data.reset(ptr, [](float* p){ cudaFreeAsync(p, cudaStreamPerThread); });
    }
    float* p() const { return data.get(); }
    int size() const { return rows*cols; }
    size_t bytes() const { return size()*sizeof(float); }
    void shape(int r, int c) const {
        check(rows == r && cols == c, "Unexpected shape " + std::to_string(rows) + "x" +
              std::to_string(cols) + ", expected " + std::to_string(r) + "x" + std::to_string(c));
    }
    vector<float> host() const {
        vector<float> out(size());
        gpu(cudaMemcpy(out.data(), p(), bytes(), cudaMemcpyDeviceToHost));
        return out;
    }
};

const lf::Json& field(const lf::Json& obj, const string& key) {
    auto* v = obj.get(key);
    check(v, "Missing JSON field " + key);
    return *v;
}
int64_t natural(const lf::Json& v) {
    check(v.isNumber() && v.n >= 0 && v.n <= (1LL<<36) && v.n == std::floor(v.n), "Invalid integer");
    return int64_t(v.n);
}
string readText(const fs::path& file) {
    std::ifstream in(file);
    check(in.good(), "Cannot read " + file.string());
    return string(std::istreambuf_iterator<char>(in), {});
}

struct Tensors {
    std::map<string, Matrix> items;
    bool has(const string& name) const { return items.count(name); }
    const Matrix& get(const string& name) const {
        auto it = items.find(name);
        if (it == items.end()) throw std::runtime_error("Missing tensor " + name);
        return it->second;
    }
    float* ptr(const string& name, int cols) const {
        auto& v = get(name);
        v.shape(1, cols);
        return v.p();
    }
    using OnWeight=std::function<void(const string&,Matrix&)>;
    void load(const fs::path& file,const OnWeight& onWeight={},bool mixesOnly=false) {
        std::ifstream in(file, std::ios::binary);
        uint64_t n = 0;
        in.read(reinterpret_cast<char*>(&n), 8);
        check(in && n && n <= (1<<24), "Bad or missing safetensors file " + file.string());
        string header(n, ' ');
        in.read(header.data(), n);
        check(in.good(), "Short safetensors header");
        auto root = lf::JsonReader(header, true).parse();
        uint64_t fileSize = fs::file_size(file);
        vector<char> buffer(8<<20);
        for (const auto& [name, info] : root.o) {
            if (name == "__metadata__") continue;
            if (mixesOnly && name!="esm_combine.0" && name!="esm_combine.1") continue;
            auto& dims = field(info, "shape").a;
            auto& offsets = field(info, "data_offsets").a;
            bool plddt=name=="plddt_weight" && dims.size()==3 && natural(dims[0])==24 &&
                        natural(dims[1])==2048 && natural(dims[2])==50;
            check(field(info, "dtype").s == "F32" && (dims.size()==1 || dims.size()==2 || plddt)
                  && offsets.size()==2 && !has(name), "Invalid FP32 tensor " + name);
            auto r = plddt ? 24*2048 : dims.size()==1 ? 1 : natural(dims.front()), c = natural(dims.back());
            auto begin = natural(offsets[0]), end = natural(offsets[1]);
            check(r <= INT_MAX && c <= INT_MAX && r*c <= INT_MAX-256 &&
                  end-begin == 4*r*c && 8+n+end <= fileSize, "Invalid bounds for " + name);
            Matrix m(r, c);
            in.seekg(8+n+begin);
            for (size_t i=0; i<m.bytes(); i+=buffer.size()) {
                size_t len = std::min(buffer.size(), m.bytes()-i);
                in.read(buffer.data(), len);
                check(in.good(), "Short read of " + name);
                gpu(cudaMemcpy(m.p()+i/4, buffer.data(), len, cudaMemcpyHostToDevice));
            }
            if (onWeight) onWeight(name,m);
            items.emplace(name, std::move(m));
        }
    }
    void weights(const fs::path& dir,const OnWeight& onWeight={}) {
        if (fs::exists(dir/"model.safetensors.index.json")) {
            auto index = lf::JsonReader(readText(dir/"model.safetensors.index.json"), true).parse();
            std::map<string, bool> files;
            for (auto& [name, shard] : field(index, "weight_map").o) {
                check(fs::path(shard.s).filename() == shard.s && fs::path(shard.s).extension()==".safetensors",
                      "Invalid shard name");
                files[shard.s] = true;
            }
            for (auto& entry : files) load(dir/entry.first,onWeight);
        } else load(dir/"model.safetensors",onWeight);
    }
};

void writePose(const fs::path& out, const string& tmpl, const Matrix& coords) {
    auto xyz = coords.host();
    std::ostringstream body;
    body.precision(8);
    body << std::fixed;
    size_t start = 0;
    for (float x : xyz) {
        check(std::isfinite(x), "Nonfinite coordinate");
        auto next = tmpl.find("@CFXYZ@", start);
        check(next != string::npos, "Too few template coordinates");
        body << tmpl.substr(start, next-start) << x;
        start = next+7;
    }
    check(tmpl.find("@CFXYZ@", start)==string::npos, "Extra template coordinates");
    body << tmpl.substr(start);
    std::ofstream file(out);
    file << body.str();
    file.close();
    check(file.good(), "Cannot write " + out.string());
}
}  // namespace sf2
