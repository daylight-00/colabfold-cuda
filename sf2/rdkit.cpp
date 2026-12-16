// Optional RDKit implementation of the non-CCD SMILES path. See NOTICE.
#include "src/rdkit_api.cuh"
#include <GraphMol/SmilesParse/SmilesParse.h>
#include <GraphMol/SmilesParse/SmilesWrite.h>
#include <GraphMol/MolOps.h>
#include <GraphMol/DistGeomHelpers/Embedder.h>
#include <GraphMol/ForceFieldHelpers/UFF/UFF.h>
#include <GraphMol/ForceFieldHelpers/MMFF/MMFF.h>
#include <cstdio>
#include <memory>
#include <stdexcept>
using namespace RDKit;

namespace {
int stereo(const Atom* a) {
    std::string label;
    a->getPropIfPresent("_CIPCode",label);
    return label=="R"?1:label=="S"?2:0;
}

// Apple establishes stereochemistry on an embedded molecule before the
// reference conformer is built. Preserve every specified centre.
RWMol resolve(const char* text) {
    std::unique_ptr<RWMol> input(SmilesToMol(text));
    if (!input || !input->getNumAtoms() || input->getNumAtoms()>257)
        throw std::runtime_error("Invalid or oversized SMILES");
    std::unique_ptr<RWMol> canonical(SmilesToMol(MolToSmiles(*input,true)));
    if (!canonical) throw std::runtime_error("SMILES canonicalization failed");
    for (int seed=0;seed<5;++seed) {
        RWMol mol(*canonical);
        MolOps::addHs(mol);
        auto params=DGeomHelpers::ETKDGv3;
        params.randomSeed=seed;
        params.useRandomCoords=seed>0;
        params.timeout=120;
        if (DGeomHelpers::EmbedMolecule(mol,params)<0) continue;
        MMFF::MMFFOptimizeMolecule(mol,500);
        MolOps::removeHs(mol);
        MolOps::assignStereochemistryFrom3D(mol);
        bool valid=true;
        for (auto a:canonical->atoms())
            if (stereo(a) && stereo(a)!=stereo(mol.getAtomWithIdx(a->getIdx()))) valid=false;
        if (valid) return mol;
    }
    throw std::runtime_error("Cannot embed SMILES with the requested stereochemistry");
}
}

extern "C" int sf2_rdkit_v1(const char* smiles,Sf2Conformer* out) noexcept {
    try {
        auto mol=resolve(smiles);
        mol.clearConformers();
        MolOps::addHs(mol);
        auto params=DGeomHelpers::ETKDGv3;
        params.randomSeed=42;
        params.maxIterations=10;
        params.timeout=120;
        if (DGeomHelpers::EmbedMolecule(mol,params)<0) {
            params.maxIterations=10000;
            params.useRandomCoords=true;
            params.enforceChirality=false;
            if (DGeomHelpers::EmbedMolecule(mol,params)<0)
                throw std::runtime_error("Reference conformer embedding failed");
        }
        std::vector<std::pair<int,double>> result;
        UFF::UFFOptimizeMoleculeConfs(mol,result,1,200);
        MolOps::removeHs(mol);
        if (mol.getNumAtoms()>257 || mol.getNumBonds()>2048)
            throw std::runtime_error("Oversized ligand");
        out->n=mol.getNumAtoms();
        out->edges=mol.getNumBonds();
        for (auto a:mol.atoms()) {
            auto i=a->getIdx();
            auto& p=mol.getConformer().getAtomPos(i);
            out->atoms[i]={int(a->getAtomicNum()),a->getFormalCharge(),stereo(a),p.x,p.y,p.z};
        }
        for (auto b:mol.bonds()) {
            int order=b->getIsAromatic()?4:int(b->getBondType());
            if (order<1 || (order>3 && !b->getIsAromatic())) throw std::runtime_error("Unsupported bond type");
            out->bonds[b->getIdx()]={int(b->getBeginAtomIdx()),int(b->getEndAtomIdx()),order};
        }
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(out->error,sizeof(out->error),"%s",e.what());
    } catch (...) {
        std::snprintf(out->error,sizeof(out->error),"Unknown RDKit error");
    }
    return 1;
}

// Atomworks derives the stereocentres from the molecule. A CCD stereo
// annotation alone can include rapidly inverting tertiary amines.
extern "C" int sf2_ccd_stereo_v1(Sf2Conformer* data) noexcept {
    try {
        RWMol mol;
        auto conf=std::make_unique<Conformer>(data->n);
        for (int i=0;i<data->n;++i) {
            auto& a=data->atoms[i];
            Atom atom(a.element);
            atom.setFormalCharge(a.charge);
            mol.addAtom(&atom,true);
            conf->setAtomPos(i,{a.x,a.y,a.z});
        }
        for (int i=0;i<data->edges;++i) {
            auto& b=data->bonds[i];
            mol.addBond(b.from,b.to,b.order==4?Bond::AROMATIC:Bond::BondType(b.order));
        }
        mol.addConformer(conf.release());
        MolOps::sanitizeMol(mol);
        MolOps::assignStereochemistryFrom3D(mol);
        for (auto a:mol.atoms()) data->atoms[a->getIdx()].stereo=stereo(a);
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(data->error,sizeof(data->error),"%s",e.what());
    } catch (...) {
        std::snprintf(data->error,sizeof(data->error),"Unknown CCD stereo error");
    }
    return 1;
}
