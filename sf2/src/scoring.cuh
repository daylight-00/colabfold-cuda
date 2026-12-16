// Output and model lifecycle for the optional SimpleFold2 confidence pass.
#pragma once
#include "score.cuh"

namespace sf2 {
// NumPy v1 arrays in a stored ZIP. All supported platforms are little-endian.
void writePae(const fs::path& file,const Layout& layout,const Summary& score) {
    int n=layout.chains.size();
    string data,central;
    auto word=[](uint32_t v,int bytes=4){ return string(reinterpret_cast<const char*>(&v),bytes); };
    auto entry=[&](string name,string type,const void* raw,size_t bytes,bool square=false) {
        string shape=std::to_string(n)+","+(square?std::to_string(n):"");
        string h="{'descr': '"+type+"', 'fortran_order': False, 'shape': ("+shape+"), }";
        h.append((64-(h.size()+11)%64)%64,' ');
        h+='\n';
        string array=string("\x93NUMPY\x01\x00",8)+word(h.size(),2)+h;
        array.append(static_cast<const char*>(raw),bytes);
        uint32_t crc=~0u;
        for (uint8_t v:array) {
            crc^=v;
            for (int k=0;k<8;++k) crc=(crc>>1)^((crc&1)?0xedb88320u:0);
        }
        string info=word(20,2)+word(0)+word(0x210000)+word(~crc)+word(array.size())+word(array.size())+word(name.size());
        central+=word(0x02014b50)+word(20,2)+info+string(10,0)+word(data.size())+name;
        data+=word(0x04034b50)+info+name+array;
    };
    vector<uint32_t> labels(4*n);
    for (int i=0;i<n;++i) {
        auto& id=layout.names[layout.chains[i]];
        std::copy(id.begin(),id.end(),labels.begin()+4*i);
    }
    entry("pae.npy","<f4",score.pae.data(),score.pae.size()*4,true);
    entry("pde.npy","<f4",score.pde.data(),score.pde.size()*4,true);
    entry("token_chain_ids.npy","<U4",labels.data(),labels.size()*4);
    entry("token_res_ids.npy","<i4",layout.residues.data(),n*4);
    std::ofstream out(file,std::ios::binary);
    out << data << central << word(0x06054b50) << word(0) << word(4,2) << word(4,2)
        << word(central.size()) << word(data.size()) << word(0,2);
    out.close();
    check(out.good(),"Cannot write "+file.string());
}

string annotated(const string& tmpl,const vector<float>& scores) {
    string s;
    size_t start=0;
    for (float v:scores) {
        auto pos=tmpl.find(" 0 1 ? @CFXYZ@",start);
        check(pos!=string::npos,"Missing B-factor in native template");
        s.append(tmpl,start,pos+1-start);
        s+=std::to_string(v);
        start=pos+2;
    }
    return s+tmpl.substr(start);
}

void scoreJobs(const fs::path& dir,const fs::path& out,const vector<Query>& jobs,
               vector<ScoreInput>& saved,int seed,bool bf16,bool dense,bool trace) {
    Net trunk(false);
    if (bf16) trunk.loadBf16(dir);
    else trunk.weights(dir);
    trunk.validate();
    ConfidenceHead head(dir);
    for (size_t k=0;k<jobs.size();++k) {
        auto& q=jobs[k];
        auto& data=saved[k];
        string tmpl;
        auto features=NativeInput::features(q,tmpl,trunk,[&](bool first,const string& seq)->const vector<float>& {
            return (first?data.e1:data.esmc).at(seq);
        });
        Job job(trunk,std::move(features));
        Layout layout(q,job.ranges.host());
        auto dest=out/q.name;
        vector<std::pair<double,string>> rows;
        for (int i=0;i<int(data.poses.size());++i) {
            auto& coords=data.poses[i];
            string label=std::to_string(seed+i),sub="seed_"+label,base=q.name+"_"+sub;
            auto folder=dest/sub;
            auto logits=head.predict(job,coords,trace?folder:fs::path{});
            Summary summary(q,layout,job,coords,logits);
            if (dense) writePae(folder/(base+"_pae.npz"),layout,summary);
            std::ofstream json(folder/(base+"_confidences.json"));
            json << summary.json;
            json.close();
            check(json.good(),"Cannot save confidence summary");
            Matrix xyz(job.n,3);
            gpu(cudaMemcpy(xyz.p(),coords.data(),xyz.bytes(),cudaMemcpyHostToDevice));
            string file=base+"_sample_0.cif";
            writePose(folder/(file+".tmp"),annotated(tmpl,logits.plddt),xyz);
            fs::rename(folder/(file+".tmp"),folder/file);
            std::ostringstream row;
            row << seed+i << "," << std::fixed << std::setprecision(4) << summary.rank << "," << summary.ptm << ",";
            if (summary.hasInterface) row << summary.iptm;
            row << "," << summary.mean << "," << summary.clash << "," << std::quoted(sub+"/"+file) << "\n";
            rows.emplace_back(summary.rank,row.str());
        }
        std::stable_sort(rows.begin(),rows.end(),[](auto& a,auto& b){return a.first>b.first;});
        std::ofstream ranking(dest/"ranking_scores.csv");
        ranking << "rank,seed,ranking_score,ptm,iptm,avg_plddt,has_clash,structure\n";
        int rank=0;
        for (auto& row:rows) ranking << ++rank << "," << row.second;
        ranking.close();
        check(ranking.good(),"Cannot write ranking");
        data={};
    }
}
} // namespace sf2
