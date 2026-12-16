#!/usr/bin/env bash
# Build locally after sourcing CANN's environment on the Ascend host.
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"

# Forward, fused backward and coefficient widths from the packed A3 build.
bisheng -x asc --npu-arch=dav-2201 -O2 -std=c++17 -fPIC -shared \
    -I"$ASCEND_HOME_PATH/aarch64-linux/asc" -I"$ASCEND_HOME_PATH/include" \
    -DVEC_F=6400 -DVEC_B=7680 -DVEC_S=11264 -DVEC_DEPTH=2 \
    -DVEC_MASS=1 -DVEC_ORDER=1 -DVEC_PACK=1 \
    stream.asc -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime \
    -o leagle_vector.so
