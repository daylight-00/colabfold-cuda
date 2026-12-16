// Native optional plugin boundary. No C++ objects cross the shared library.
#pragma once
struct Sf2Conformer {
    struct Atom { int element,charge,stereo; double x,y,z; };
    struct Bond { int from,to,order; };
    int n,edges;
    Atom atoms[257];
    Bond bonds[2048];
    char error[512];
};
extern "C" int sf2_rdkit_v1(const char*,Sf2Conformer*) noexcept;
extern "C" int sf2_ccd_stereo_v1(Sf2Conformer*) noexcept;
