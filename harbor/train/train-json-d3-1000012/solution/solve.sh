#!/bin/bash
# Reference solution: pick the smallest of zlib/bz2/lzma (scores about 0.5)
set -e
mkdir -p /app
cat > /app/compress.py <<'PYEOF'
import sys, zlib, bz2, lzma
d = open(sys.argv[1], 'rb').read()
c = [b'z' + zlib.compress(d, 9), b'b' + bz2.compress(d, 9), b'l' + lzma.compress(d, preset=9 | lzma.PRESET_EXTREME)]
open(sys.argv[2], 'wb').write(min(c, key=len))
PYEOF
cat > /app/decompress.py <<'PYEOF'
import sys, zlib, bz2, lzma
b = open(sys.argv[1], 'rb').read()
f = {b'z'[0]: zlib.decompress, b'b'[0]: bz2.decompress, b'l'[0]: lzma.decompress}[b[0]]
open(sys.argv[2], 'wb').write(f(b[1:]))
PYEOF
