// Native, MSA-free SF2 inputs. Keep the Apple atom order, one token per residue.
#pragma once
#include "plm.cuh"
#include "ligand.cuh"

namespace sf2 {
struct RefAtom { const char* name; int charge; int xyz[3]; };
struct Residue { char code; const char* name; int type, rep; vector<RefAtom> atoms; };
const Residue& residue(char code) {
    static const Residue table[]={
#include "residues.cuh"
    };
    for (auto& r:table) if (r.code==code) return r;
    throw std::runtime_error("Expected standard protein residues, got "+string(1,code));
}

struct Chain { string id, seq; };
struct Query {
    string name;
    vector<Chain> chains;
    fs::path prepared;
    int tokens=0;
    vector<Ligand> ligands;
    void addLigand(Ligand lig,const LigandSolver& solver) {
        check(!chains.empty(),"Specify proteins before ligands");
        check(!lig.id.empty() && lig.id.size()<=4 &&
              lig.id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")==string::npos,
              "Invalid ligand chain ID");
        for (auto& chain:chains) check(chain.id!=lig.id,"Duplicate chain ID");
        for (auto& other:ligands) {
            check(other.id!=lig.id,"Duplicate chain ID");
            check(other.mol.code!=lig.mol.code,"Repeated ligand component not supported");
        }
        lig.prepare(solver);
        tokens+=lig.mol.atoms.size();
        check(tokens<=8192,"Too many tokens");
        ligands.push_back(std::move(lig));
    }
    void add(string seq,string id="") {
        if (id.empty()) {
            check(chains.size()<26,"Use explicit chain IDs for more than 26 chains");
            id=string(1,char('A'+chains.size()));
        }
        check(id.size()<=4 && id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
              == string::npos,"Invalid chain ID");
        for (auto& chain:chains) check(chain.id!=id,"Duplicate chain ID "+id);
        check(!seq.empty() && seq.size()<=8188 && tokens+seq.size()<=8192,"Empty or oversized protein sequence");
        for (auto& c:seq) {
            if (c>='a' && c<='z') c=char(c-'a'+'A');
            residue(c);
        }
        tokens+=seq.size();
        chains.push_back({id,seq});
    }
    void addSequence(const string& s) {
        size_t start=0;
        for (;;) {
            auto i=s.find(':',start);
            add(s.substr(start,i-start));
            if (i==string::npos) break;
            start=i+1;
        }
    }
    static Query sequence(const string& s) {
        Query q{"sequence"};
        q.addSequence(s);
        return q;
    }
    static Query fromJob(fs::path p,const fs::path& ccd,const LigandSolver& solver) {
        if (p.filename().empty()) p=p.parent_path();
        if (fs::is_directory(p)) return {p.filename().string(),{},p};
        Query q{p.stem().string()};
        auto text=readText(p);
        auto first=text.find_first_not_of(" \r\n\t");
        check(first!=string::npos,"Empty job");
        if (text[first]=='>') {
            std::istringstream in(text.substr(first));
            string line,seq;
            bool header=false;
            while (std::getline(in,line)) {
                if (line.empty()) continue;
                if (line[0]=='>') {
                    // Typed Apple FASTA may contain DNA or ligand strings that
                    // would be silently accepted as amino acids.
                    string tag=line.substr(0,line.find_first_of(" \t\r"));
                    auto sep=tag.rfind('|');
                    if (sep!=string::npos) {
                        auto kind=tag.substr(sep+1);
                        check(kind!="dna" && kind!="rna" && kind!="ccd" && kind!="smiles" && kind!="protein",
                              "Typed FASTA is unsupported. Use Apple JSON for explicit chain types and IDs.");
                    }
                    if (header) q.addSequence(seq);
                    header=true;
                    seq.clear();
                } else for (char c:line) if (c!=' ' && c!='\t' && c!='\r') seq+=c;
            }
            q.addSequence(seq);
            return q;
        }
        auto root=lf::JsonReader(text,true).parse();
        auto& queries=field(root,"queries");
        check(root.o.size()==1 && queries.o.size()==1,"Expected one Apple SF2 query per JSON file");
        auto& entry=queries.o.front();
        q.name=entry.first;
        check(entry.second.o.size()==1,"Unsupported SF2 query fields");
        auto& chains=field(entry.second,"chains");
        check(chains.isArray(),"Expected an array of chains");
        for (auto& chain:chains.a) {
            auto& ids=field(chain,"chain_ids");
            auto kind=field(chain,"molecule_type").s;
            auto expected=3+int(chain.get("description")!=nullptr);
            check(chain.o.size()==size_t(expected),"Unsupported chain fields (MSA and modifications require prepared inputs)");
            if (kind=="ligand") {
                auto& id=ids.isArray() && ids.a.size()==1 ? ids.a[0].s : ids.s;
                if (auto smi=chain.get("smiles"))
                    q.addLigand(Ligand::smiles(id,smi->s,q.ligands.size()+1,solver),solver);
                else {
                    auto& code=field(chain,"ccd_codes");
                    q.addLigand(Ligand::ccd(id,code.isArray() && code.a.size()==1?code.a[0].s:code.s,ccd,solver),solver);
                }
                continue;
            }
            check(kind=="protein" && q.ligands.empty(),"Expected protein chains followed by optional ligand chains");
            auto seq=field(chain,"sequence").s;
            auto add=[&](const lf::Json& id) {
                check(id.isString() && !id.s.empty(),"Missing chain ID");
                q.add(seq,id.s);
            };
            if (ids.isArray()) {
                check(!ids.a.empty(),"Empty chain list");
                for (auto& id:ids.a) add(id);
            } else add(ids);
        }
        check(q.tokens>0,"Missing protein chains");
        return q;
    }
};

void position(float* out,const vector<float>& bases,float a,float b,float c,float d) {
    const float values[]={a,b,c,d};
    for (int axis=0;axis<4;++axis) for (int j=0;j<8;++j) {
        float v=values[axis]*(1.f/powf(bases.at(axis),j/8.f));
        *out++=cosf(v);
        *out++=sinf(v);
    }
}
void fourier(float* out,const vector<float>& freqs,float x) {
    for (int i=0;i<128;++i) {
        float v=x*freqs.at(i);
        out[i]=sinf(v);
        out[i+128]=cosf(v);
    }
}

// The structure and confidence trunks learn distinct mixtures of the same PLM layers.
struct ScoreInput {
    std::map<string,vector<float>> e1,esmc;
    vector<vector<float>> poses;
};

struct NativeInput {
    Plm e1, esmc;
    NativeInput(const Net& net,const fs::path& a,const fs::path& b,const string& mode)
        :e1(net,a,true,mode),esmc(net,b,false,mode) {}
    Tensors make(const Query& query,string& tmpl,const Tensors* mix=nullptr,ScoreInput* score=nullptr) const {
        return features(query,tmpl,e1.net,[&](bool first,const string& seq) {
            auto& model=first?e1:esmc;
            return model.run(seq,mix,score?&(first?score->e1:score->esmc)[seq]:nullptr).host();
        });
    }
    template<class States>
    static Tensors features(const Query& query,string& tmpl,const Net& net,States states) {
        int n=0,t=query.tokens;
        for (auto& chain:query.chains) for (char aa:chain.seq) n+=residue(aa).atoms.size();
        for (auto& lig:query.ligands) n+=lig.mol.atoms.size();
        auto atomBase=net.get("atom_encoder.blocks.0.attn.pos_embedder.bases").host();
        auto tokenBase=net.get("flow_trunk.blocks.0.attn.pos_embedder.bases").host();
        auto freq=net.get("coord_embedder.freqs").host(),idxFreq=net.get("index_embedder.freqs").host();
        vector<float> atom(n*2217),token(t*4137),ar(n*64),tr(t*64),rep(t),mapping(n);
        std::ostringstream cif;
        cif << "data_cf_sf2\n_entry.id cf_sf2\n#\n";
        std::map<string,int> entities;
        for (auto& c:query.chains) entities.emplace(c.seq,entities.size());
        cif << "loop_\n_entity_poly.entity_id\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n";
        for (auto& [seq,id]:entities) {
            cif << id+1 << " 'polypeptide(L)'\n;";
            for (size_t i=0;i<seq.size();i+=80) cif << seq.substr(i,80) << "\n";
            cif << ";\n";
        }
        cif << "#\n";
        bool bonds=false;
        for (auto& lig:query.ligands) for (auto& b:lig.mol.bonds) {
            if (!bonds) cif << "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n"
                               "_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n";
            bonds=true;
            cif << lig.mol.code << " " << lig.mol.atoms.at(b.from).name << " " << lig.mol.atoms.at(b.to).name
                << " " << (b.order==2?"DOUB":b.order==3?"TRIP":b.order==4?"AROM":"SING")
                << (b.order==4?" Y\n":" N\n");
        }
        cif << "#\nloop_\n";
        for (auto tag:{"group_PDB","type_symbol","label_atom_id","label_alt_id","label_comp_id",
                       "label_asym_id","label_entity_id","label_seq_id","pdbx_PDB_ins_code","auth_seq_id",
                       "auth_comp_id","auth_asym_id","auth_atom_id","id","B_iso_or_equiv","occupancy",
                       "pdbx_formal_charge","Cartn_x","Cartn_y","Cartn_z","pdbx_PDB_model_num"})
            cif << "_atom_site." << tag << "\n";
        int it=0,ia=0,asym=0;
        auto appendAtom=[&](int space,const float* xyz,const string& name,int element,float charge,bool ligand) {
            float* row=atom.data()+ia*2217;
            mapping[ia]=it;
            for (int j=0;j<3;++j) fourier(row+j*256,freq,xyz[j]);
            position(ar.data()+ia*64,atomBase,space,xyz[0],xyz[1],xyz[2]);
            std::copy_n(token.data()+4137*it,37,row+1536);
            fourier(row+1573,idxFreq,it);
            row[1829]=charge;
            row[1830]=row[1831]=1;
            row[1832]=ligand;
            row[1833+element]=1;
            for (int j=0;j<4;++j) row[1961+64*j+(j<int(name.size())?name[j]-32:0)]=1;
            ++ia;
        };
        std::map<int,int> copies;
        std::map<int,int> first;
        for (auto& chain:query.chains) {
            int entity=entities.at(chain.seq);
            int sym=copies[entity]++;
            int start=it;
            if (!sym) first[entity]=it;
            int pos=0;
            for (char aa:chain.seq) {
                auto& r=residue(aa);
                float* res=token.data()+4137*it;
                res[0]=res[5+r.type]=res[4133]=1.f;
                position(tr.data()+it*64,tokenBase,pos,entity,asym,sym);
                rep[it]=ia+r.rep;
                ++pos;
                for (auto& a:r.atoms) {
                    float xyz[3];
                    for (int j=0;j<3;++j) xyz[j]=(a.xyz[j]/1000.f)/5.f;
                    char e=a.name[0];
                    int element=e=='C'?6:e=='N'?7:e=='O'?8:16;
                    string name=a.name;
                    appendAtom(it,xyz,name,element,a.charge,false);
                    cif << "ATOM " << e << " " << name << " . " << r.name << " " << chain.id << " "
                        << entity+1 << " " << pos << " . " << pos << " " << r.name << " " << chain.id
                        << " " << name << " " << ia << " 0 1 ? @CFXYZ@ @CFXYZ@ @CFXYZ@ 1\n";
                }
                ++it;
            }
            // Reuse the two per-chain PLM mixes within a homomer only.
            if (sym) {
                for (int i=0;i<pos;++i)
                    std::copy_n(token.data()+4137*(first[entity]+i)+37,3840,token.data()+4137*(start+i)+37);
            } else {
                auto put=[&](bool first,int offset,int width) {
                    auto&& rows=states(first,chain.seq);
                    check(rows.size()==size_t(width)*pos,"Invalid PLM mix size");
                    for (int i=0;i<pos;++i)
                        std::copy_n(rows.data()+width*i,width,token.data()+4137*(start+i)+offset);
                };
                put(true,37,1280);
                put(false,37+1280,2560);
            }
            ++asym;
        }
        int space=it, entity=entities.size();
        for (auto& lig:query.ligands) {
            auto& mol=lig.mol;
            int size=mol.atoms.size(),resId=mol.smiles?0:1;
            for (int i=0;i<size;++i) {
                auto& a=mol.atoms[i];
                float* res=token.data()+4137*it;
                res[3]=res[4]=res[5+20]=res[4133+lig.stereo.at(i)]=1;
                for (int j=0;j<size-1;++j) res[3877+j]=lig.modes[i*(size-1)+j];
                position(tr.data()+it*64,tokenBase,0,entity,asym,0);
                rep[it]=ia;
                float xyz[]={float(a.x)/5.f,float(a.y)/5.f,float(a.z)/5.f};
                appendAtom(space,xyz,a.name,a.element,a.charge,true);
                cif << "HETATM " << lf::upper(lf::elementSymbols().at(a.element-1)) << " " << a.name
                    << " . " << mol.code << " " << lig.id << " " << entity+1 << " " << resId << " . " << resId << " " << mol.code
                    << " " << lig.id << " " << a.name << " " << ia << " 0 1 ? @CFXYZ@ @CFXYZ@ @CFXYZ@ 1\n";
                ++it;
            }
            ++entity;
            ++space;
            ++asym;
        }
        check(it==t && ia==n,"Inconsistent native atom count");
        tmpl=cif.str()+"#\n";
        Tensors inputs;
        auto add=[&](const string& key,int rows,int cols,const vector<float>& values) {
            Matrix m(rows,cols);
            check(size_t(m.size())==values.size(),"Internal feature size mismatch");
            gpu(cudaMemcpy(m.p(),values.data(),m.bytes(),cudaMemcpyHostToDevice));
            inputs.items.emplace(key,std::move(m));
        };
        add("atom",n,2217,atom);
        add("token",t,4137,token);
        add("atom_rope",n,64,ar);
        add("token_rope",t,64,tr);
        add("rep",1,t,rep);
        add("mapping",1,n,mapping);
        add("length",1,1,{logf(float(t))});
        inputs.items.emplace("mix0",net.get("esm_combine.0"));
        inputs.items.emplace("mix1",net.get("esm_combine.1"));
        return inputs;
    }
};
} // namespace sf2
