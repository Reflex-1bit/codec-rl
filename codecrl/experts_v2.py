"""Stronger modelling experts (delta + zigzag + varint, then lzma). Every transform is verified per column and
falls back to raw text for that column, and the whole file falls back to plain lzma, so round trips never break."""
X = "preset=9 | lzma.PRESET_EXTREME"

CSV_C = r"""import sys, lzma
d = open(sys.argv[1], 'rb').read()
def vi(n):
    o = bytearray()
    while n > 127:
        o.append(n & 127 | 128)
        n >>= 7
    o.append(n)
    return bytes(o)
def fmt(v, k):
    s = str(abs(v)).rjust(k + 1, '0')
    return ('-' * (v < 0) + (s[:-k] + '.' + s[-k:] if k else s)).encode()
def cols(d):
    L = d.split(b'\n')
    t = L.pop()
    h = L.pop(0)
    K = h.count(b',') + 1
    R = [l.split(b',') for l in L]
    if not R or any(len(r) != K for r in R):
        raise ValueError
    P = [vi(len(R)), vi(len(h)), h, vi(len(t)), t]
    for c in zip(*R):
        k = len(c[0]) - c[0].find(b'.') - 1 if b'.' in c[0] else 0
        try:
            V = [int(x.replace(b'.', b'')) for x in c]
            ok = all(fmt(v, k) == x for v, x in zip(V, c))
        except ValueError:
            ok = False
        if ok:
            s = b''.join(vi(abs(v - p) * 2 - (v < p)) for p, v in zip([0] + V, V))
            P += [bytes([k + 1]), vi(len(s)), s]
        else:
            s = b'\n'.join(c)
            P += [bytes([0]), vi(len(s)), s]
    return b''.join(P)
try:
    o = b'\x01' + lzma.compress(cols(d), @X@)
except (ValueError, IndexError):
    o = b'\x00' + lzma.compress(d, @X@)
open(sys.argv[2], 'wb').write(o)
"""
CSV_D = r"""import sys, lzma
b = open(sys.argv[1], 'rb').read()
x = lzma.decompress(b[1:])
if b[0]:
    p = 0
    def rd():
        global p
        n = s = 0
        while x[p] > 127:
            n |= (x[p] & 127) << s
            s += 7
            p += 1
        n |= x[p] << s
        p += 1
        return n
    def part():
        global p
        n = rd()
        p += n
        return x[p - n:p]
    N = rd()
    h = part()
    t = part()
    C = []
    while p < len(x):
        k = x[p] - 1
        p += 1
        s = part()
        if k < 0:
            C.append(s.split(b'\n'))
        else:
            V, q, v = [], 0, 0
            while q < len(s):
                n = sh = 0
                while s[q] > 127:
                    n |= (s[q] & 127) << sh
                    sh += 7
                    q += 1
                n |= s[q] << sh
                q += 1
                v += -(n + 1) // 2 if n & 1 else n // 2
                V.append(v)
            C.append([('-' * (v < 0) + (lambda m: m[:-k] + '.' + m[-k:] if k else m)(str(abs(v)).rjust(k + 1, '0'))).encode() for v in V])
    x = h + b'\n' + b''.join(b','.join(r) + b'\n' for r in zip(*C)) + t
open(sys.argv[2], 'wb').write(x)
"""


def fill(t: str) -> str:
    return t.replace("@X@", X)


BIN_C = r"""import sys, lzma, struct
d = open(sys.argv[1], 'rb').read()
def vi(n):
    o = bytearray()
    while n > 127:
        o.append(n & 127 | 128)
        n >>= 7
    o.append(n)
    return bytes(o)
def enc(c):
    f = struct.Struct('<I' + 'h' * c)
    n = len(d) // f.size
    o = bytearray(vi(n))
    for col in zip(*f.iter_unpack(d[:n * f.size])):
        a = b = 0
        for v in col:
            e = v - 2 * a + b
            o += vi(e * 2 if e >= 0 else -e * 2 - 1)
            b, a = a, v
    return bytes([c]) + lzma.compress(bytes(o) + d[n * f.size:], @X@)
open(sys.argv[2], 'wb').write(min((enc(c) for c in range(3, 9)), key=len))
"""
BIN_D = r"""import sys, lzma, struct
b = open(sys.argv[1], 'rb').read()
c = b[0]
x = lzma.decompress(b[1:])
p = 0
def rd():
    global p
    n = s = 0
    while x[p] > 127:
        n |= (x[p] & 127) << s
        s += 7
        p += 1
    n |= x[p] << s
    p += 1
    return n
n = rd()
C = []
for _ in range(c + 1):
    col, a, q = [], 0, 0
    for _ in range(n):
        z = rd()
        v = (-(z + 1) // 2 if z & 1 else z // 2) + 2 * a - q
        col.append(v)
        q, a = a, v
    C.append(col)
f = struct.Struct('<I' + 'h' * c)
open(sys.argv[2], 'wb').write(b''.join(f.pack(*r) for r in zip(*C)) + x[p:])
"""
