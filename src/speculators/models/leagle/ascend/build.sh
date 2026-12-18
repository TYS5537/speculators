#!/usr/bin/env bash
# The trainer supplies an absolute staging path. Manual builds stay in this directory.
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
output="${1:-leagle_vector.so}"
tmp=$(mktemp "$output.XXXXXX.so")
trap 'rm -f -- "$tmp"' EXIT

# Match _build_tag in ascend_loss.py, including for a standalone copied .so.
inputs=(build.sh stream.asc layout.h)
for version in "$ASCEND_HOME_PATH"/version.{cfg,info}; do
    if [[ -f "$version" ]]; then inputs+=("$version"); fi
done
digest=$(cat "${inputs[@]}" | sha256sum)

# Forward, fused backward and coefficient widths from the packed A3 build.
bisheng -x asc --npu-arch=dav-2201 -O2 -std=c++17 -fPIC -shared \
    -DLEAGLE_BUILD_TAG="leagle_build_${digest%% *}" \
    -I"$ASCEND_HOME_PATH/aarch64-linux/asc" -I"$ASCEND_HOME_PATH/include" \
    -DVEC_F=6400 -DVEC_B=7680 -DVEC_S=11264 -DVEC_DEPTH=2 \
    -DVEC_MASS=1 -DVEC_ORDER=1 -DVEC_PACK=1 \
    stream.asc -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime \
    -o "$tmp"
mv -f -- "$tmp" "$output"
