// Standalone SimpleFold2 port for research. See ../NOTICE.
#include "sampler.cuh"
#include "sequence.cuh"
#include "scoring.cuh"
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
    fs::path dir, out, e1Dir, esmcDir, ccd, lapack, rdkit, confidence;
    bool dense=false;
    using Clock=std::chrono::steady_clock;
    auto entered=Clock::now();
    std::cerr << "cf-sf2 | SimpleFold2 with Profluent-E1 and ESM-C | research only\n";
    vector<std::pair<bool,string>> sources;
    vector<Query> jobs;
    string cache="host";
    int steps=200, samples=5, seed=42, poseBatch=1;
    bool fast=false, tune=false;
    bool trace=false, tf32=false, bf16=false, graph=false, denseAttention=false;
    for (int i=1; i<argc; ++i) {
        string a=argv[i];
        if (a=="--help") {
            std::cout << "cf-sf2 --weights-dir=DIR --e1=DIR --esmc=DIR --sequence=SEQ --out=DIR\n"
                         "       or --job=FASTA|JSON|PREPARED_DIR (repeatable, PLMs for native jobs)\n"
                         "       [--steps=200] [--seed=42] [--samples=5] [--tf32 | --bf16 [--fp32-attention]] [--graph] [--trace]\n"
                         "       [--plm-cache=host|device|none] [--ccd-dir=DIR] [--ligand-lapack=/path/to/liblapacke.so]\n"
                         "       [--ligand-rdkit=/path/to/sf2-rdkit.so] [--fast] [--pose-batch=1] [--tune]\n"
                         "       [--confidence-dir=DIR [--write-pae]]\n"
                         "SimpleFold2 protein sequences or prepared jobs, one mmCIF per consecutive seed. Research only.\n";
            return 0;
        }
        if (a=="--trace") trace=true;
        else if (a=="--write-pae") dense=true;
        else if (a.find("--confidence-dir=")==0) {
            confidence=a.substr(17);
            check(!confidence.empty(),"Missing --confidence-dir");
        }
        else if (a=="--fast") fast=true;
        else if (a=="--tune") tune=true;
        else if (a.find("--pose-batch=")==0) poseBatch=number(a.substr(13),1,5);
        else if (a=="--tf32") tf32=true;
        else if (a=="--bf16") bf16=true;
        else if (a=="--graph") graph=true;
        else if (a=="--fp32-attention") denseAttention=true;
        else if (a.find("--job=")==0) sources.emplace_back(false,a.substr(6));
        else if (a.find("--ligand-rdkit=")==0) {
            rdkit=a.substr(15);
            check(!rdkit.empty(),"Missing --ligand-rdkit path");
        }
        else if (a.find("--ligand-lapack=")==0) {
            lapack=a.substr(16);
            check(!lapack.empty(),"Missing --ligand-lapack path");
        }
        else if (a.find("--ccd-dir=")==0) ccd=a.substr(10);
        else if (a.find("--sequence=")==0) sources.emplace_back(true,a.substr(11));
        else if (a.find("--plm-cache=")==0) cache=a.substr(12);
        else if (a.find("--esmc=")==0) esmcDir=a.substr(7);
        else if (a.find("--e1=")==0) e1Dir=a.substr(5);
        else if (a.find("--out=")==0) out=a.substr(6);
        else if (a.find("--weights-dir=")==0) dir=a.substr(14);
        else if (a.find("--steps=")==0) steps=number(a.substr(8),1,10000);
        else if (a.find("--samples=")==0) samples=number(a.substr(10),1,10000);
        else if (a.find("--seed=")==0) seed=number(a.substr(7),0,INT_MAX-10000);
        else throw std::runtime_error("Unknown argument "+a);
    }
    check(!dir.empty() && !sources.empty() && !out.empty(), "Require --weights-dir, --sequence or --job, and --out. See --help");
    check(!(tf32 && bf16),"--bf16 and --tf32 are mutually exclusive");
    check(!denseAttention || bf16,"--fp32-attention requires --bf16");
    check(bf16 || !(fast || tune),"--fast and --tune require --bf16");
    check(!trace || poseBatch==1,"--trace requires --pose-batch=1");
    check(cache=="host" || cache=="device" || cache=="none","Invalid --plm-cache");
    std::set<string> names;
    LigandSolver solver(lapack,rdkit);
    bool native=false;
    vector<double> parse;
    for (auto& [literal,src]:sources) {
        auto tick=Clock::now();
        check(!src.empty(),"Empty input");
        jobs.push_back(literal?Query::sequence(src):Query::fromJob(src,ccd,solver));
        auto& q=jobs.back();
        parse.push_back(std::chrono::duration<double>(Clock::now()-tick).count());
        check(!q.name.empty() && q.name!="." && q.name!=".." && fs::path(q.name).filename()==q.name &&
              q.name.find(char(0))==string::npos && names.insert(q.name).second,"Invalid or duplicate job name");
        check(!fs::exists(out/q.name),"Output exists: "+(out/q.name).string());
        native|=q.prepared.empty();
    }
    check(!native || (!e1Dir.empty() && !esmcDir.empty()),"Native jobs require --e1 and --esmc");
    check(!dense || !confidence.empty(),"--write-pae requires --confidence-dir");
    check(!fs::exists(dir/"confidence.safetensors"),"Use the structure model for --weights-dir");
    Tensors mixes;
    vector<ScoreInput> saved;
    if (!confidence.empty()) {
        for (auto& q:jobs) {
            check(q.prepared.empty(),"Confidence requires native input to mix PLM states");
            check(q.tokens<=4095,"Too many tokens for confidence pair tensors");
        }
        check(fs::is_regular_file(confidence/"confidence.safetensors"),"Missing confidence head");
        auto meta=lf::JsonReader(readText(confidence/"export_metadata.json"),true).parse();
        check(field(meta,"model_name").s=="SimpleFold2-Confidence" && field(meta,"trunk_weights").s=="live",
              "Expected an Apple confidence checkpoint with live trunk weights");
        for (int i=1;i<=3;++i) {
            string name="model-0000"+std::to_string(i)+"-of-00003.safetensors";
            check(fs::is_regular_file(confidence/name),"Missing confidence shard "+name);
        }
        mixes.load(confidence/"model-00001-of-00003.safetensors",{},true);
        mixes.get("esm_combine.0").shape(1,31);
        mixes.get("esm_combine.1").shape(1,81);
        saved.resize(jobs.size());
    }
    cudaMemPool_t pool;
    gpu(cudaDeviceGetDefaultMemPool(&pool,0));
    uint64_t limit=UINT64_MAX;
    gpu(cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&limit));
    Net net(tf32);
    net.fast=fast;
    net.plans.enabled=tune;
    net.tensorAttention=bf16 && !denseAttention;
    if (bf16) net.loadBf16(dir);
    else net.weights(dir);
    net.validate();
    std::unique_ptr<NativeInput> input;
    if (native) {
        cudaDeviceProp props;
        gpu(cudaGetDeviceProperties(&props,0));
        check(props.major>=8,"Native PLMs require sm_80 or newer");
    }
    if (native) input=std::make_unique<NativeInput>(net,e1Dir,esmcDir,cache);
    for (size_t index=0;index<jobs.size();++index) {
        auto& query=jobs[index];
        auto start=Clock::now();
        auto& name=query.name;
        auto& path=query.prepared;
        lf::Json info,seeds;
        if (!path.empty()) {
            info=lf::JsonReader(readText(path/"job.json"),true).parse();
            seeds=field(info,"seeds");
            check(seeds.isArray(),"Invalid seed list");
        }
        if (!seeds.a.empty()) {
            check(poseBatch==1,"Pose batching requires shared MSA features");
            for (int i=0; i<samples; ++i) {
                bool found=false;
                for (const auto& s : seeds.a) if (natural(s)==seed+i) found=true;
                check(found && fs::is_regular_file(path/("features_"+std::to_string(seed+i)+".safetensors")),
                      "Missing prepared MSA seed "+std::to_string(seed+i));
            }
        }
        string tmpl;
        auto dest=out/name;
        check(!fs::exists(dest),"Output exists: "+dest.string());
        std::unique_ptr<Job> job;
        std::unique_ptr<VelocityGraph> replay;
        if (!query.ligands.empty())
            std::cerr << "cf-sf2: experimental ligand input ("
                      << (solver.solve?"LAPACKE_ssygvd":"Jacobi")
                      << (solver.embed?", RDKit":", colabfold-cpp")
                      << "). Verify component identity against Apple preprocessing.\n";
        if (solver.solve && !solver.embed && !query.ligands.empty())
            std::cerr << "cf-sf2: LAPACK preserves input atom order. Use Apple-matched order for comparisons.\n";
        double prep=0;
        if (path.empty()) {
            auto data=input->make(query,tmpl,confidence.empty()?nullptr:&mixes,
                                  confidence.empty()?nullptr:&saved[index]);
            prep=parse[index]+std::chrono::duration<double>(Clock::now()-start).count();
            if (trace) {
                fs::create_directories(dest);
                for (auto& [key,m]:data.items) dump(dest/(key+".f32"),m);
            }
            job=std::make_unique<Job>(net,std::move(data));
        } else tmpl=readText(path/"template.cif");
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
                if (!confidence.empty()) saved[index].poses.push_back(pose.host());
                writePose(dest/("seed_"+s)/(name+"_seed_"+s+"_sample_0.cif"),tmpl,pose);
            }
        }
        auto elapsed=parse[index]+std::chrono::duration<double>(Clock::now()-start).count();
        std::cout << name << "  atoms=" << job->n << " tokens=" << job->t << " samples=" << samples
                  << " seed=" << seed << " steps=" << steps << " precision=" << (bf16 ? "bf16" : tf32 ? "tf32" : "fp32") << " graph=" << graph
                  << " attention=" << (net.tensorAttention ? "bf16" : "fp32")
                  << " fast=" << fast << " pose_batch=" << poseBatch << " tune=" << tune
                  << " native=" << path.empty() << " input_seconds=" << prep << " seconds=" << elapsed << std::endl;
    }
    if (!confidence.empty()) {
        input.reset();
        net.items.clear();
        net.packed.clear();
        gpu(cudaDeviceSynchronize());
        gpu(cudaMemPoolTrimTo(pool,0));
        auto start=Clock::now();
        scoreJobs(confidence,out,jobs,saved,seed,bf16,dense,trace);
        std::cerr << "cf-sf2: confidence_seconds=" << std::chrono::duration<double>(Clock::now()-start).count()
                  << " trunk=" << (bf16?"bf16":"fp32") << " head=fp32\n";
    }
    std::cerr << "cf-sf2: process_seconds=" << std::chrono::duration<double>(Clock::now()-entered).count()
              << " jobs=" << jobs.size() << "\n";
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
