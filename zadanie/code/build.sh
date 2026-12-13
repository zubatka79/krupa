#!/bin/sh
# Сборка C-симуляторов. Пути в коде жёстко заданы как /home/claude/... — либо положить папки туда,
# либо заменить пути (sed -i 's#/home/claude#'"$PWD"'#g' naked/*.py new2/*.py).
cd "$(dirname "$0")"
for f in naked/nk naked/nk2 naked/nk3 naked/nk4 naked/lab; do gcc -O3 -march=native -shared -fPIC -o $f.so $f.c; done
gcc -O3 -march=native -shared -fPIC -o new1/sim2.so new1/sim2.c
gcc -O3 -march=native -shared -fPIC -o new2/fo.so new2/fo.c
echo ok
