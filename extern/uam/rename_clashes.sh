#!/bin/sh
# prefix uamlib symbols that clash with portlibs libEGL.a (Mesa) so the Switch link works
A="$1"; E="$2"
aarch64-none-elf-nm -g --defined-only "$A" | awk 'NF==3{print $3}' | sort -u > /tmp/u.txt
aarch64-none-elf-nm -g --defined-only "$E" | awk 'NF==3{print $3}' | sort -u > /tmp/e.txt
comm -12 /tmp/u.txt /tmp/e.txt | awk '{print $1" uam_"$1}' > /tmp/rename.txt
[ -s /tmp/rename.txt ] && aarch64-none-elf-objcopy --redefine-syms=/tmp/rename.txt "$A"
exit 0
