#!/usr/bin/env bash
# Builds qasr.dll and qasr-bench.exe for AMD's RX 5000 to 9000 series with the ROCm SDK's hipcc.
# HIPCC defaults to the rocm-sdk-core pip package in the global Python 3.12.
# Set SKIP_BENCH=1 to skip building qasr-bench.exe.
set -euo pipefail
cd "$(dirname "$0")"
source ./amd_archs.sh
HIPCC="${HIPCC:-$(python -c 'import _rocm_sdk_core, os; print(os.path.join(os.path.dirname(_rocm_sdk_core.__file__), "bin", "hipcc.exe"))')}"
mkdir -p build
FLAGS=(--offload-arch="$AMD_ARCHS" -parallel-jobs=4 -O3 -std=c++20 -Wno-unused-result)
"$HIPCC" "${FLAGS[@]}" -shared kernels.hip engine.hip cohere.hip whisper.hip -o build/qasr.dll
if [ "${SKIP_BENCH:-0}" != "1" ]; then
    "$HIPCC" -O2 -std=c++20 -x c++ bench.cpp -x none build/qasr.lib -o build/qasr-bench.exe
    echo "built build/qasr.dll build/qasr-bench.exe"
else
    echo "built build/qasr.dll"
fi
