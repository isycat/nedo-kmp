#!/bin/sh
# Makes src/nativeMain/spirv, and src/vulkanTest/spirv, from src/commonMain/glsl again. It needs glslang 16.3 or newer and SPIRV-Tools.
# `make.sh processor` makes them for Mesa's driver for the processor instead, to be checked there and not committed:
# in loops, which that driver compiles in seconds where it takes minutes for whole copies, and with matrices of 8 by 8 where
# rows are added up in them, which it gets wrong for larger ones.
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
# make FOLDER NAME WAY ROWS: see registers.glsl.
make() {
    for program in encode update; do
        made="$1/spirv/$program$2.spv"
        glslangValidator --quiet -V -DSIDE=$side -DWAY="$3" -DROWS="$4" --target-env vulkan1.3 -o "$made" "$glsl/$program.comp"
        spirv-opt --strip-debug "$made" -o "$made"
        spirv-val --target-env vulkan1.3 "$made"
    done
}
make vulkanTest "" 1 $side
make nativeMain _any_maker 2 $side
side=16
make nativeMain _plain_16 3 16
make nativeMain _plain_8 3 8
