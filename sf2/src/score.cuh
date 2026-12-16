// Confidence metrics for the native protein and ligand input types. See ../NOTICE.
#pragma once
#include "confidence.cuh"
#include <array>
#include <iomanip>

namespace sf2 {
using Point=std::array<float,3>;
float distance2(const float* x,const float* y) {
    float r=0;
    for (int j=0;j<3;++j) r+=(x[j]-y[j])*(x[j]-y[j]);
    return r;
}
bool frameValid(const lf::Component& mol,int i) {
    if (mol.atoms.size()<3) return false;
    auto& center=mol.atoms[i];
    vector<std::pair<double,Point>> displacements;
    for (auto& a:mol.atoms) if (&a!=&center) {
        Point u={float(a.x-center.x),float(a.y-center.y),float(a.z-center.z)};
        displacements.emplace_back(std::inner_product(u.begin(),u.end(),u.begin(),0.),u);
    }
    std::stable_sort(displacements.begin(),displacements.end(),[](auto& a,auto& b){ return a.first<b.first; });
    auto& [aa,u]=displacements[0];
    auto& [bb,v]=displacements[1];
    return std::abs(std::inner_product(u.begin(),u.end(),v.begin(),0.)) <
           0.906307787*std::sqrt((1e-8+aa)*(1e-8+bb));
}

// ProtOr radii for the standard heavy atom dictionary, plus a 1.4 A probe.
float surfaceRadius(char aa,const string& name) {
    string key=aa+name;
    static const std::set<string> polar={"DOD2","EOE2","SOG","TOG1","YOH"};
    static const std::set<string> carbon={"DCG","ECD","FCG","HCG","NCG","QCD",
                                        "RCZ","WCG","WCD2","WCE2","YCG","YCZ"};
    static const std::set<string> aromatic={"FCD1","FCD2","FCE1","FCE2","FCZ","HCD2","HCE1","WCD1",
        "WCE3","WCH2","WCZ2","WCZ3","YCD1","YCD2","YCE1","YCE2"};
    if (name[0]=='N') return 3.04f;
    if (name[0]=='O') return polar.count(key)?2.86f:2.82f;
    if (name[0]=='S') return 3.17f;
    if (name=="C" || carbon.count(key)) return 3.01f;
    return aromatic.count(key)?3.16f:3.28f;
}

// Shrake-Rupley on each isolated protein chain, with 1000 Fibonacci points.
double disorder(const Query& q,const vector<float>& xyz) {
    static const vector<Point> sphere=[] {
        vector<Point> points;
        for (int i=0;i<1000;++i) {
            double phi=(3-std::sqrt(5.))*M_PI*i,z=0.999-0.002*i,r=std::sqrt(1-z*z);
            points.push_back({float(r*std::cos(phi)),float(r*std::sin(phi)),float(z)});
        }
        return points;
    }();
    static const string alphabet="ACDEFGHIKLMNPQRSTVWY";
    static const double maxArea[]={106,135,163,194,197,84,184,169,205,164,188,157,136,198,248,130,142,142,227,222};
    int first=0,count=0,total=0;
    for (auto& chain:q.chains) {
        int n=chain.seq.size();
        vector<float> radius;
        vector<int> token;
        for (int j=0;j<n;++j) for (auto& a:residue(chain.seq[j]).atoms) {
            radius.push_back(surfaceRadius(chain.seq[j],a.name));
            token.push_back(j);
        }
        vector<double> area(n);
        auto coord=[&](int j){return xyz.data()+3*(first+j);};
        for (int j=0;j<int(radius.size());++j) {
            vector<int> near;
            auto c=coord(j);
            for (int k=0;k<int(radius.size());++k) if (k!=j) {
                float r=radius[j]+radius[k];
                if (distance2(c,coord(k))<r*r) near.push_back(k);
            }
            int free=0;
            for (auto& u:sphere) {
                Point p;
                for (int l=0;l<3;++l) p[l]=c[l]+radius[j]*u[l];
                bool exposed=true;
                for (auto k:near) if (distance2(p.data(),coord(k))<radius[k]*radius[k]) {
                    exposed=false;
                    break;
                }
                free+=exposed;
            }
            area[token[j]]+=4*M_PI*radius[j]*radius[j]*free/1000.;
        }
        for (int j=0;j<n;++j) area[j]=std::min(1.,area[j]/maxArea[alphabet.find(chain.seq[j])]);
        for (int j=0;j<n;++j) {
            double value=area[j];
            if (n>=25) {
                value=0;
                for (int k=j-12;k<=j+12;++k) value+=area[k<0?-k:k>=n?2*n-2-k:k]/25;
            }
            count+=value>0.581;
        }
        total+=n;
        first+=radius.size();
    }
    return total?double(count)/total:0;
}

struct Layout {
    vector<string> names;
    vector<int> chains,valid,residues,begin{0},active,atomBegin{0};
    int proteins;
    Layout(const Query& q,const vector<float>& ranges):proteins(q.chains.size()) {
        auto finish=[&](const string& name) {
            if (std::find(valid.begin()+begin.back(),valid.end(),1)!=valid.end()) active.push_back(names.size());
            names.push_back(name);
            begin.push_back(valid.size());
            atomBegin.push_back(int(ranges.at(valid.size())));
        };
        for (auto& chain:q.chains) {
            for (int j=0;j<int(chain.seq.size());++j) {
                chains.push_back(names.size());
                valid.push_back(1);
                residues.push_back(j+1);
            }
            finish(chain.id);
        }
        for (auto& l:q.ligands) {
            for (int j=0;j<int(l.mol.atoms.size());++j) {
                chains.push_back(names.size());
                valid.push_back(frameValid(l.mol,j));
                residues.push_back(l.mol.smiles ? 0 : 1);
            }
            finish(l.id);
        }
        check(valid.size()==size_t(q.tokens),"Confidence layout mismatch");
    }
    bool clash(const vector<float>& xyz) const {
        for (int a=0;a<proteins;++a) for (int b=0;b<a;++b) {
            int64_t count=0;
            for (int i=atomBegin[a];i<atomBegin[a+1];++i)
                for (int j=atomBegin[b];j<atomBegin[b+1];++j)
                    count+=distance2(xyz.data()+3*i,xyz.data()+3*j)<1.21f;
            if (count>100 || count*2>std::min(atomBegin[a+1]-atomBegin[a],atomBegin[b+1]-atomBegin[b])) return true;
        }
        return false;
    }
};
double expectation(float* logits,bool contact=false) {
    float peak=*std::max_element(logits,logits+64);
    double total=0,value=0;
    for (int i=0;i<64;++i) {
        logits[i]=expf(logits[i]-peak);
        total+=logits[i];
        value+=logits[i]*(contact?double(i<19):(i+0.5)*0.5);
    }
    check(std::isfinite(total) && total>0,"Nonfinite confidence logits");
    for (int i=0;i<64;++i) logits[i]/=total;
    return value/total;
}
struct Summary {
    double rank,ptm,iptm,mean;
    bool clash,hasInterface;
    vector<float> pae,pde;
    string json;
    Summary(const Query& q,const Layout& layout,const Job& job,const vector<float>& xyz,HeadOutput& out) {
        int t=job.t;
        auto& id=layout.chains;
        auto& active=layout.active;
        auto& names=layout.names;
        auto rep=job.get("rep").host(),mapping=job.get("mapping").host();
        vector<bool> near(t);
        double gpde=0,mass=0,ipde=0,inter=0;
        for (int i=0;i<t;++i) for (int j=0;j<t;++j) {
            int k=(i*t+j)*64;
            pae.push_back(expectation(out.pae.data()+k));
            pde.push_back(expectation(out.pde.data()+k));
            double contact=expectation(out.dist.data()+k,true);
            gpde+=contact*pde.back();
            mass+=contact;
            if (id[i]!=id[j]) {
                inter+=contact;
                ipde+=contact*pde.back();
                if (distance2(xyz.data()+3*int(rep[i]),xyz.data()+3*int(rep[j]))<64) near[i]=true;
            }
        }
        double sum=0,weighted=0,weights=0;
        for (int i=0;i<job.n;++i) {
            check(std::isfinite(out.plddt[i]),"Invalid pLDDT");
            int token=int(mapping[i]);
            double w=id[token]>=layout.proteins?20:(near[token]?10:1);
            sum+=out.plddt[i];
            weighted+=w*out.plddt[i];
            weights+=w;
        }
        mean=sum/job.n;
        // Normalize by all selected tokens, but average only over valid frames.
        auto tm=[&](bool iface,int a=-1,int b=-1) {
            vector<int> frames;
            int n=0;
            for (int i=0;i<t;++i) if (a<0 || id[i]==a || id[i]==b) {
                ++n;
                if (layout.valid[i]) frames.push_back(i);
            }
            double d=1.24*std::cbrt(std::max(19,n)-15.)-1.8,scale[64],best=0;
            for (int k=0;k<64;++k) {
                double v=(k+0.5)*0.5/d;
                scale[k]=1/(1+v*v);
            }
            for (int i:frames) {
                double score=0;
                int count=0;
                for (int j:frames) if (!iface || id[i]!=id[j]) {
                    auto p=out.pae.data()+64*(i*t+j);
                    score+=std::inner_product(p,p+64,scale,0.);
                    ++count;
                }
                if (count) best=std::max(best,score/count);
            }
            return best;
        };
        ptm=tm(false);
        iptm=tm(true);
        hasInterface=active.size()>1;
        clash=layout.clash(xyz);
        auto fraction=disorder(q,xyz);
        rank=(hasInterface?0.8*iptm+0.2*ptm:ptm)+0.5*fraction-100*clash;
        std::ostringstream s;
        s << std::setprecision(10) << "{\n  \"ranking_score\": " << rank << ",\n  \"ptm\": " << ptm << ",\n  \"iptm\": ";
        if (hasInterface) s << iptm; else s << "null";
        s << ",\n  \"avg_plddt\": " << mean << ",\n  \"gpde\": " << gpde/(mass+1e-8)
          << ",\n  \"has_clash\": " << (clash?"true":"false") << ",\n  \"fraction_disordered\": " << fraction
          << ",\n  \"complex_iplddt\": " << weighted/(weights+1e-7) << ",\n  \"complex_ipde\": ";
        if (inter>0) s << ipde/(inter+1e-7); else s << "null";
        s << ",\n  \"chain_ptm\": {";
        for (int a:active) s << (a==active.front()?"":", ") << std::quoted(names[a]) << ": " << tm(false,a);
        s << "}";
        if (hasInterface) {
            s << ",\n  \"chain_pair_iptm\": {";
            std::map<int,double> ligands;
            for (int a:active) {
                s << (a==active.front()?"":", ") << std::quoted(names[a]) << ": {";
                int count=0;
                for (int b:active) if (a!=b) {
                    double value=tm(true,a,b);
                    s << (count++?", ":"") << std::quoted(names[b]) << ": " << value;
                    if (a>=layout.proteins && b<layout.proteins) ligands[a]+=value/layout.proteins;
                }
                s << "}";
            }
            s << "}";
            if (!ligands.empty()) {
                s << ",\n  \"ligand_iptm\": {";
                for (auto& [a,v]:ligands) s << (a==ligands.begin()->first?"":", ") << std::quoted(names[a]) << ": " << v;
                s << "}";
            }
        }
        json=s.str()+"\n}\n";
    }
};
} // namespace sf2
