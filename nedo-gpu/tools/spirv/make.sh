#!/bin/sh
# Makes src/nativeMain/spirv from src/commonMain/glsl again. It needs glslang 15 or newer and SPIRV-Tools.
# `make.sh processor` makes them for Mesa's driver for the processor instead, to be checked there and not committed:
# with matrices of 8 by 8, and in loops, which that driver compiles in seconds where it takes minutes for whole copies.
set -e
cd "$(dirname "$0")/../../src"
glsl=commonMain/glsl
side=16
if [ "$1" = processor ]; then
    side=8
    glsl=$(mktemp -d)
    trap 'rm -r "$glsl"' EXIT
    for file in commonMain/glsl/*; do sed 's/\[\[unroll\]\]/[[dont_unroll]]/g' "$file" > "$glsl/${file##*/}"; done
fi
for program in encode update; do
    glslangValidator --quiet -V -DSIDE=$side --target-env vulkan1.3 -o "nativeMain/spirv/$program.spv" "$glsl/$program.comp"
    spirv-opt --strip-debug "nativeMain/spirv/$program.spv" -o "nativeMain/spirv/$program.spv"
    spirv-val --target-env vulkan1.3 "nativeMain/spirv/$program.spv"
done
