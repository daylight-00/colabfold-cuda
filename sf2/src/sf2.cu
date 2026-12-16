// Standalone coordinate-only SimpleFold2 port for research. See ../NOTICE.
#include "sampler.cuh"
#include <charconv>
#include <chrono>

namespace sf2 {
int number(const string& text, int low, int high) {
    int x=0;
    auto end=text.data()+text.size();
    auto parsed=std::from_chars(text.data(),end,x);
    check(parsed.ec==std::errc() && parsed.ptr==end && x>=low && x<=high, "Invalid number "+text);
    return x;
}
int run(int argc, char** argv) {
    fs::path dir, out;
    vector<fs::path> jobs;
    int steps=200, samples=5, seed=42, poseBatch=1;
    bool fast=false, tune=false;
    bool trace=false, tf32=false, bf16=false, graph=false, denseAttention=false;
    for (int i=1; i<argc; ++i) {
        string a=argv[i];
        if (a=="--help") {
            std::cout << "cf-sf2 --weights-dir=DIR --job=DIR [--job=DIR ...] --out=DIR\n"
                         "       [--steps=200] [--seed=42] [--samples=5] [--tf32 | --bf16 [--fp32-attention]] [--graph] [--trace]\n       [--fast] [--pose-batch=1] [--tune]\n"
                         "Prepared SimpleFold2 jobs, one mmCIF per consecutive seed. Research only.\n";
            return 0;
        }
        if (a=="--trace") trace=true;
        else if (a=="--fast") fast=true;
        else if (a=="--tune") tune=true;
        else if (a.find("--pose-batch=")==0) poseBatch=number(a.substr(13),1,5);
        else if (a=="--tf32") tf32=true;
        else if (a=="--bf16") bf16=true;
        else if (a=="--graph") graph=true;
        else if (a=="--fp32-attention") denseAttention=true;
        else if (a.find("--job=")==0) jobs.emplace_back(a.substr(6));
        else if (a.find("--out=")==0) out=a.substr(6);
        else if (a.find("--weights-dir=")==0) dir=a.substr(14);
        else if (a.find("--steps=")==0) steps=number(a.substr(8),1,10000);
        else if (a.find("--samples=")==0) samples=number(a.substr(10),1,10000);
        else if (a.find("--seed=")==0) seed=number(a.substr(7),0,INT_MAX-10000);
        else throw std::runtime_error("Unknown argument "+a);
    }
    check(!dir.empty() && !jobs.empty() && !out.empty(), "Require --weights-dir, --job and --out. See --help");
    check(!(tf32 && bf16),"--bf16 and --tf32 are mutually exclusive");
    check(!denseAttention || bf16,"--fp32-attention requires --bf16");
    check(bf16 || !(fast || tune),"--fast and --tune require --bf16");
    check(!trace || poseBatch==1,"--trace requires --pose-batch=1");
    cudaMemPool_t pool;
    gpu(cudaDeviceGetDefaultMemPool(&pool,0));
    uint64_t limit=UINT64_MAX;
    gpu(cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&limit));
    Net net(tf32);
    net.fast=fast;
    net.plans.enabled=tune;
    net.weights(dir);
    net.validate();
    net.tensorAttention=bf16 && !denseAttention;
    if (bf16) net.prepareBf16();
    for (auto path : jobs) {
        if (path.filename().empty()) path=path.parent_path();
        string name=path.filename().string();
        check(!name.empty() && name!="." && name!="..", "Invalid job path");
        auto info=lf::JsonReader(readText(path/"job.json"),true).parse();
        auto& seeds=field(info,"seeds");
        check(seeds.isArray(),"Invalid seed list");
        if (!seeds.a.empty()) {
            check(poseBatch==1,"Pose batching requires shared MSA features");
            for (int i=0; i<samples; ++i) {
                bool found=false;
                for (const auto& s : seeds.a) if (natural(s)==seed+i) found=true;
                check(found && fs::is_regular_file(path/("features_"+std::to_string(seed+i)+".safetensors")),
                      "Missing prepared MSA seed "+std::to_string(seed+i));
            }
        }
        auto tmpl=readText(path/"template.cif");
        auto dest=out/name;
        check(!fs::exists(dest),"Output exists: "+dest.string());
        std::unique_ptr<Job> job;
        std::unique_ptr<VelocityGraph> replay;
        auto start=std::chrono::steady_clock::now();
        for (int i=0; i<samples; i+=poseBatch) {
            int count=std::min(poseBatch,samples-i);
            string s=std::to_string(seed+i);
            string suffix=seeds.a.empty() ? "" : "_"+s;
            if (!job || !suffix.empty()) {
                replay.reset();
                job.reset();
                job=std::make_unique<Job>(net,path/("features"+suffix+".safetensors"));
                check(natural(field(info,"atoms"))==job->n && natural(field(info,"tokens"))==job->t,
                      "Mismatched job metadata");
            }
            if (job->batch!=count) {
                replay.reset();
                job->setBatch(count);
            }
            if (graph && !replay) replay=std::make_unique<VelocityGraph>();
            for (int j=0; j<count; ++j)
                check(fs::create_directories(dest/("seed_"+std::to_string(seed+i+j))),"Cannot create seed directory");
            auto coords=sample(*job,steps,seed+i,trace ? dest/("seed_"+s) : fs::path{},replay.get());
            for (int j=0; j<count; ++j) {
                s=std::to_string(seed+i+j);
                Matrix pose;
                pose.rows=job->n;
                pose.cols=3;
                pose.data=std::shared_ptr<float>(coords.data,coords.p()+j*pose.size());
                writePose(dest/("seed_"+s)/(name+"_seed_"+s+"_sample_0.cif"),tmpl,pose);
            }
        }
        auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout << name << "  atoms=" << job->n << " tokens=" << job->t << " samples=" << samples
                  << " seed=" << seed << " steps=" << steps << " precision=" << (bf16 ? "bf16" : tf32 ? "tf32" : "fp32") << " graph=" << graph
                  << " attention=" << (net.tensorAttention ? "bf16" : "fp32")
                  << " fast=" << fast << " pose_batch=" << poseBatch << " tune=" << tune
                  << " seconds=" << elapsed << std::endl;
    }
    return 0;
}
}  // namespace sf2

int main(int argc, char** argv) {
    try { return sf2::run(argc,argv); }
    catch (const std::exception& e) {
        std::cerr << "cf-sf2: " << e.what() << "\n";
        return 1;
    }
}
