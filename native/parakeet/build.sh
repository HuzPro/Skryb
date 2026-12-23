#!/usr/bin/env bash
# Builds npk.dll for AMD's RX 5000 to 9000 series with the ROCm SDK's hipcc; shares the GEMM, norm and attention kernels of ../engine.
set -euo pipefail
cd "$(dirname "$0")"
source ../engine/amd_archs.sh
HIPCC="${HIPCC:-$(python -c 'import _rocm_sdk_core, os; print(os.path.join(os.path.dirname(_rocm_sdk_core.__file__), "bin", "hipcc.exe"))')}"
mkdir -p build
"$HIPCC" --offload-arch="$AMD_ARCHS" -parallel-jobs=4 -O3 -std=c++20 -Wno-unused-result -shared ../engine/kernels.hip pk_kernels.hip engine.hip -o build/npk.dll
echo "built build/npk.dll"
