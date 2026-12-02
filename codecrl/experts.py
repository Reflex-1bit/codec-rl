"""Hand-written, validated expert solutions per data family (used for the SFT warm start and as a reference).

Each entry is (compress.py, decompress.py). All are short, stdlib-only and round-trip safe: every transform
falls back to plain compression (tag 0) when its precondition does not hold.
Templates are raw strings; @SEP@ and @X@ are substituted textually.
"""
X = "preset=9 | lzma.PRESET_EXTREME"

# --- columns: split every line into K fields on a separator, store each column contiguously -------------
COLS_C = r"""import sys, lzma
d = open(sys.argv[1], 'rb').read()
S = @SEP@
e = d.endswith(b'\n')
L = d[:len(d) - e].split(b'\n')
K = min(l.count(S) for l in L) + 1
R = [l.split(S, K - 1) for l in L]
if b'\x00' in d or K < 2:
    o = bytes([0, 0]) + lzma.compress(d, @X@)
else:
    o = bytes([K, e]) + lzma.compress(b'\x00'.join(b'\n'.join(r[i] for r in R) for i in range(K)), @X@)
open(sys.argv[2], 'wb').write(o)
"""
COLS_D = r"""import sys, lzma
b = open(sys.argv[1], 'rb').read()
x = lzma.decompress(b[2:])
if b[0]:
    C = [c.split(b'\n') for c in x.split(b'\x00')]
    x = b'\n'.join(@SEP@.join(c[i] for c in C) for i in range(len(C[0]))) + b'\n' * b[1]
open(sys.argv[2], 'wb').write(x)
"""

# --- dna: drop the line wrapping, remember the width -----------------------------------------------------
DNA_C = r"""import sys, lzma
d = open(sys.argv[1], 'rb').read()
h, _, q = d.partition(b'\n')
W = q.find(b'\n')
e = q.endswith(b'\n')
s = q.replace(b'\n', b'')
w = b'\n'.join(s[i:i + W] for i in range(0, len(s), W)) + b'\n' * e if 0 < W < 128 else b''
o = bytes([0]) + lzma.compress(d, @X@) if w != q else bytes([W | e << 7]) + lzma.compress(h + b'\n' + s, @X@)
open(sys.argv[2], 'wb').write(o)
"""
DNA_D = r"""import sys, lzma
b = open(sys.argv[1], 'rb').read()
x = lzma.decompress(b[1:])
if b[0]:
    h, _, s = x.partition(b'\n')
    W = b[0] & 127
    x = h + b'\n' + b'\n'.join(s[i:i + W] for i in range(0, len(s), W)) + b'\n' * (b[0] >> 7)
open(sys.argv[2], 'wb').write(x)
"""

# --- binary: split bytes by position inside fixed-size records (try several record sizes) ------------------
BIN_C = r"""import sys, lzma
d = open(sys.argv[1], 'rb').read()
def enc(s):
    n = len(d) // s * s
    return bytes([s]) + lzma.compress(b''.join(d[i:n:s] for i in range(s)) + d[n:], @X@)
o = min((enc(s) for s in (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32)), key=len)
open(sys.argv[2], 'wb').write(o)
"""
BIN_D = r"""import sys, lzma
b = open(sys.argv[1], 'rb').read()
x = lzma.decompress(b[1:])
s = b[0]
n = len(x) // s * s
m = n // s
o = bytearray(x)
for i in range(s):
    o[i:n:s] = x[i * m:(i + 1) * m]
open(sys.argv[2], 'wb').write(bytes(o))
"""

# --- plain: the smaller of lzma / bz2, with a one-byte tag ----------------------------------------------------
PLAIN_C = r"""import sys, lzma, bz2
d = open(sys.argv[1], 'rb').read()
o = min(b'l' + lzma.compress(d, @X@), b'b' + bz2.compress(d, 9), key=len)
open(sys.argv[2], 'wb').write(o)
"""
PLAIN_D = r"""import sys, lzma, bz2
b = open(sys.argv[1], 'rb').read()
open(sys.argv[2], 'wb').write((lzma if b[0] == 108 else bz2).decompress(b[1:]))
"""


def _fill(t: str, sep: str = "") -> str:
    return t.replace("@SEP@", sep).replace("@X@", X)


def expert(family: str) -> tuple[str, str]:
    from . import experts_v2 as v2
    if family == "csv":
        return v2.fill(v2.CSV_C), v2.fill(v2.CSV_D)  # delta + zigzag + varint per column (v1 column-transpose kept above)
    if family == "logs":
        return _fill(COLS_C, "b' '"), _fill(COLS_D, "b' '")
    if family == "dna":
        return _fill(DNA_C), _fill(DNA_D)
    if family == "binary":
        return v2.fill(v2.BIN_C), v2.fill(v2.BIN_D)  # 2nd-order delta per int field (v1 byte-position split kept above)
    return _fill(PLAIN_C), _fill(PLAIN_D)  # text, json, fastq: best of lzma/bz2 with the smallest decoder
