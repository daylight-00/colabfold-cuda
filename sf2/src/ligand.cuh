// Optional native single-component ligand inputs. Geometry follows colabfold-cpp,
// not the RDKit conformer generator used in Apple's reference preparation.
#pragma once
#include "../../cpp/featurise/chem.h"
#include <numeric>
#include <dlfcn.h>

namespace sf2 {
// Optional LP64 LAPACKE driver matching the generalized FP32 solve used
// by scipy.linalg.eigh. Never look for shared libraries in a query or bundle.
struct LigandSolver {
    using Ssygvd=int(*)(int,int,char,char,int,float*,int,float*,int,float*);
    std::shared_ptr<void> handle;
    Ssygvd solve=nullptr;

    explicit LigandSolver(const fs::path& library) {
        if (library.empty()) return;
        check(library.is_absolute(),"--ligand-lapack needs an absolute library path");
        void* lib=dlopen(library.c_str(),RTLD_NOW|RTLD_LOCAL);
        if (!lib) throw std::runtime_error(string("Cannot load ligand LAPACKE: ")+dlerror());
        handle.reset(lib,[](void* p){dlclose(p);});
        auto config=reinterpret_cast<const char*(*)()>(dlsym(lib,"openblas_get_config"));
        if (config) check(string(config()).find("USE64BITINT")==string::npos,
                          "Expected LP64 OpenBLAS, got ILP64");
        solve=reinterpret_cast<Ssygvd>(dlsym(lib,"LAPACKE_ssygvd"));
        check(solve,"Missing LAPACKE_ssygvd in "+library.string());
    }

    vector<double> modes(const vector<double>& laplacian,int n) const {
        // The input is symmetric. On exit each column of L holds one mode.
        vector<float> L(laplacian.begin(),laplacian.end()),D(n*n),w(n);
        for (int i=0;i<n;++i) D[i*(n+1)]=L[i*(n+1)]+0.01f;
        constexpr int columnMajor=102;
        int info=solve(columnMajor,1,'V','L',n,L.data(),n,D.data(),n,w.data());
        check(info==0,"LAPACKE_ssygvd failed (info="+std::to_string(info)+")");
        vector<double> out(n*(n-1));
        for (int i=0;i<n;++i) for (int j=1;j<n;++j) {
            float value=sqrtf(float(n))*L[j*n+i];
            check(std::isfinite(value),"Nonfinite ligand spectral feature");
            out[i*(n-1)+j-1]=value;
        }
        return out;
    }
};

struct Ligand {
    string id;
    lf::Component mol;
    vector<int> stereo;
    vector<double> modes;

    static Ligand smiles(const string& id,const string& smiles,int index) {
        check(!smiles.empty() && smiles.size()<=4096 && smiles.find('.')==string::npos,
              "Expected one connected SMILES component");
        auto view=lf::chem::canon::rdkitView(smiles);
        check(view.heavyCount>0 && view.heavyCount<=257,"Unsupported SMILES atom count");
        auto& m=view.m;
        auto ranks=lf::chem::canon::assignAtomCIPRanks(m);
        Ligand l{id,lf::chem::smilesComponent(smiles,"LIG"+std::to_string(index))};
        check(int(l.mol.atoms.size())==view.heavyCount,"SMILES atom count mismatch");
        std::map<int,int> counts;
        for (int i=0;i<view.heavyCount;++i) {
            auto& a=l.mol.atoms[i];
            a.name=lf::upper(lf::elementSymbols().at(a.element-1))+std::to_string(counts[a.element]++);
            int tag=m.atoms[i].tag;
            int code=0;
            if (tag!=lf::chem::canon::CHI_UNSPECIFIED) {
                auto order=m.atomBonds[i];
                auto rank=[&](int b) { return ranks[m.other(b,i)]; };
                std::sort(order.begin(),order.end(),[&](int a,int b){ return rank(a)<rank(b); });
                check(order.size()==4,"Expected tetrahedral stereo");
                for (int k=1;k<4;++k) check(rank(order[k])!=rank(order[k-1]),"Ambiguous ligand stereocentre");
                bool ccw=tag==lf::chem::canon::CHI_CCW;
                if (lf::chem::canon::countSwaps(order,m.atomBonds[i])%2) ccw=!ccw;
                code=ccw?2:1;
            }
            l.stereo.push_back(code);
        }
        return l;
    }
    static Ligand ccd(const string& id,const string& code,const fs::path& dir) {
        check(!dir.empty(),"CCD inputs require --ccd-dir containing local CODE.cif files");
        check(!code.empty() && code.size()<=8 && code.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")==string::npos,
              "Invalid CCD identifier");
        auto text=readText(dir/(code+".cif"));
        Ligand l{id,lf::parseCcdComponent(text)};
        check(l.mol.code==code,"CCD component ID mismatch");
        auto t=lf::loopOf(text,"_chem_comp_atom");
        auto col=[&](const string& key) { return std::find(t.columns.begin(),t.columns.end(),key)-t.columns.begin(); };
        size_t name=col("atom_id"), stereo=col("pdbx_stereo_config");
        std::map<string,int> labels;
        for (auto& row:t.rows) {
            string tag=stereo<row.size()?row[stereo]:"";
            labels[row.at(name)]=tag=="R"?1:tag=="S"?2:0;
        }
        for (auto& a:l.mol.atoms) l.stereo.push_back(labels.at(a.name));
        return l;
    }

    // Solve L v = lambda D v via symmetric Jacobi on D^(-1/2) L D^(-1/2).
    // As in the reference, the constant mode is omitted. Signs and bases of
    // repeated eigenvalues may differ across eigensolvers.
    void prepare(const LigandSolver& solver) {
        int n=mol.atoms.size();
        check(n>0 && n<=257,"Expected 1 to 257 ligand heavy atoms");
        std::set<string> names;
        for (auto& atom:mol.atoms) {
            check(names.insert(atom.name).second,"Duplicate ligand atom name");
            check(atom.element>=2 && atom.element<=int(lf::elementSymbols().size()) &&
                  std::isfinite(atom.x) && std::isfinite(atom.y) && std::isfinite(atom.z) &&
                  std::isfinite(atom.charge) && atom.name.size()<=4 && !atom.name.empty() &&
                  atom.name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'")==string::npos,
                  "Unsupported CCD/SMILES atom "+atom.name);
        }
        if (n==1) return;
        vector<double> a(n*n),v(n*n),scale(n);
        for (auto& edge:mol.bonds) {
            int i=edge.from,j=edge.to;
            check(i>=0 && i<n && j>=0 && j<n && i!=j,"Invalid ligand bond");
            a[i*n+j]=a[j*n+i]=-1;
        }
        for (int i=0;i<n;++i) {
            double d=-std::accumulate(a.begin()+i*n,a.begin()+(i+1)*n,0.);
            a[i*n+i]=d;
            scale[i]=1/std::sqrt(d+0.01);
            v[i*n+i]=1;
        }
        if (solver.solve) {
            // Count connectivity on the graph, not by thresholding an FP32 eigenvalue.
            vector<int> stack{0};
            vector<bool> seen(n);
            seen[0]=true;
            for (size_t i=0;i<stack.size();++i) for (int j=0;j<n;++j)
                if (!seen[j] && a[stack[i]*n+j]<0) {
                    stack.push_back(j);
                    seen[j]=true;
                }
            check(int(stack.size())==n,"Disconnected ligand");
            modes=solver.modes(a,n);
            return;
        }
        for (int i=0;i<n*n;++i) a[i]*=scale[i/n]*scale[i%n];
        for (int sweep=0;;++sweep) {
            check(sweep<64,"Ligand eigensolver failed to converge");
            bool done=true;
            for (int i=0;i<n;++i) for (int j=i+1;j<n;++j) {
                double x=a[i*n+j];
                if (std::abs(x)<1e-12) continue;
                done=false;
                double tau=(a[j*n+j]-a[i*n+i])/(2*x);
                double t=std::copysign(1.,tau)/(std::abs(tau)+std::hypot(1.,tau));
                double c=1/std::sqrt(1+t*t),s=t*c;
                a[i*n+i]-=t*x;
                a[j*n+j]+=t*x;
                a[i*n+j]=a[j*n+i]=0;
                auto rotate=[&](double& p,double& q) {
                    double tmp=c*p-s*q;
                    q=s*p+c*q;
                    p=tmp;
                };
                for (int k=0;k<n;++k) {
                    if (k!=i && k!=j) {
                        rotate(a[k*n+i],a[k*n+j]);
                        a[i*n+k]=a[k*n+i];
                        a[j*n+k]=a[k*n+j];
                    }
                    rotate(v[k*n+i],v[k*n+j]);
                }
            }
            if (done) break;
        }
        vector<int> order(n);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int i,int j){return a[i*n+i]<a[j*n+j];});
        check(a[order[1]*(n+1)]>1e-9,"Disconnected ligand");
        modes.resize(n*(n-1));
        for (int i=0;i<n;++i) for (int j=1;j<n;++j)
            modes[i*(n-1)+j-1]=std::sqrt(double(n))*scale[i]*v[i*n+order[j]];
    }
};
} // namespace sf2
