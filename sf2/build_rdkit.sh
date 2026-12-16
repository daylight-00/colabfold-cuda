#!/usr/bin/env bash
set -eu
prefix=${1:?Usage: build_rdkit.sh /path/to/rdkit-prefix [output.so]}
"${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -Wl,-z,defs "$(dirname "$0")"/rdkit.cpp \
    -I"$prefix/include/rdkit" -I"$prefix/include" -I"$prefix/include/eigen3" \
    -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" -lRDKitDistGeomHelpers -lRDKitSmilesParse \
    -lRDKitForceFieldHelpers -lRDKitForceField -lRDKitGraphMol -lRDKitRDGeneral \
    -o "${2:-sf2-rdkit.so}"
