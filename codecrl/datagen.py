"""Deterministic synthetic data generators.

Each task has a *dialect* (derived from the task seed: vocabulary, schema,
repeat units, ...) shared by every file of that task, and per-file *content*
(derived from the seed plus a tag such as "visible" or "hidden:0"). The visible
sample therefore tells the agent about the structure of the hidden files, but
the hidden bytes themselves are different.

Pure standard library so generation is identical across machines.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import random
import struct

FAMILIES = ["text", "logs", "json", "csv", "dna", "fastq", "binary"]


def _rng(*parts) -> random.Random:
    # str seeds are hashed with sha512 by CPython: deterministic across runs.
    return random.Random(":".join(str(p) for p in parts))


# --------------------------------------------------------------------- text
_SYLL = ["ka", "lo", "mi", "ren", "ta", "vu", "shi", "do", "pa", "nel", "qu", "bo",
         "fi", "gar", "hen", "jo", "ku", "lim", "mor", "nu", "or", "pre", "sta", "tri"]


def _gen_text(d, c, size, diff):
    vocab_n = int(150 * 2 ** diff)
    words = []
    for _ in range(vocab_n):
        words.append("".join(d.choice(_SYLL) for _ in range(d.randint(1, 4))))
    s = 1.0 + 0.1 * d.random()
    cum, tot = [], 0.0
    for r in range(vocab_n):
        tot += 1.0 / (r + 1) ** s
        cum.append(tot)
    out, n = [], 0
    while n < size:
        sent = c.choices(words, cum_weights=cum, k=c.randint(5, 18))
        line = " ".join(sent).capitalize() + c.choice([".", ".", ".", "?", "!"])
        if c.random() < 0.12:
            line += "\n\n"
        else:
            line += " "
        out.append(line)
        n += len(line)
    return "".join(out).encode()[:size]


# --------------------------------------------------------------------- logs
def _gen_logs(d, c, size, diff):
    n_paths = int(15 * 2 ** diff)
    paths = ["/" + "/".join(d.choice(_SYLL) + str(d.randint(0, 9)) for _ in range(d.randint(1, 4)))
             for _ in range(n_paths)]
    ips = [".".join(str(d.randint(1, 254)) for _ in range(4)) for _ in range(int(40 * 2 ** diff))]
    uas = ["Mozilla/5.0 (X11; Linux x86_64) Gecko/%d" % d.randint(2010, 2026) for _ in range(6)]
    t = _dt.datetime(2026, 1, 1) + _dt.timedelta(seconds=c.randint(0, 10 ** 6))
    out, n = [], 0
    while n < size:
        t += _dt.timedelta(seconds=c.choice([0, 0, 1, 1, 2, 5]))
        status = c.choices([200, 301, 404, 500], weights=[80, 8, 9, 3])[0]
        line = '%s - - [%s +0000] "GET %s HTTP/1.1" %d %d "-" "%s"\n' % (
            c.choice(ips), t.strftime("%d/%b/%Y:%H:%M:%S"), c.choice(paths), status,
            c.randint(200, 5000 * (1 + diff)), c.choice(uas))
        out.append(line)
        n += len(line)
    return "".join(out).encode()[:size]


# --------------------------------------------------------------------- json
def _gen_json(d, c, size, diff):
    fields = []
    for i in range(d.randint(4, 8 + diff)):
        kind = d.choice(["enum", "int", "float", "str"])
        name = d.choice(_SYLL) + d.choice(_SYLL)
        opts = [d.choice(_SYLL) + str(d.randint(0, 99)) for _ in range(d.randint(3, 12 * (diff + 1)))]
        fields.append((name + str(i), kind, opts, d.randint(10, 10 ** (3 + diff))))
    out, n, rid = [], 0, c.randint(1000, 9000)
    while n < size:
        rid += c.choice([1, 1, 1, 2, 3])
        rec = {"id": rid}
        for name, kind, opts, hi in fields:
            if kind == "enum":
                rec[name] = c.choice(opts)
            elif kind == "int":
                rec[name] = c.randint(0, hi)
            elif kind == "float":
                rec[name] = round(c.random() * hi, 2)
            else:
                rec[name] = c.choice(opts) + "-" + c.choice(opts)
        line = json.dumps(rec) + "\n"
        out.append(line)
        n += len(line)
    return "".join(out).encode()[:size]


# ---------------------------------------------------------------------- csv
def _gen_csv(d, c, size, diff):
    ncol = d.randint(4, 8)
    scales = [d.choice([0.01, 0.1, 1.0, 10.0]) * (1 + diff) for _ in range(ncol)]
    decs = [d.randint(0, 4) for _ in range(ncol)]
    vals = [c.random() * 100 for _ in range(ncol)]
    hdr = "t," + ",".join("ch%d" % i for i in range(ncol)) + "\n"
    out, n, t = [hdr], len(hdr), c.randint(0, 10 ** 6)
    while n < size:
        t += 1
        row = [str(t)]
        for i in range(ncol):
            vals[i] += c.gauss(0, scales[i])
            row.append("%.*f" % (decs[i], vals[i]))
        line = ",".join(row) + "\n"
        out.append(line)
        n += len(line)
    return "".join(out).encode()[:size]


# ---------------------------------------------------------------------- dna
def _rand_dna(r, n, gc):
    w = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    return "".join(r.choices("ACGT", weights=w, k=n))


def _mutate(r, s, rate):
    out = []
    for ch in s:
        if r.random() < rate:
            out.append(r.choice("ACGT"))
        else:
            out.append(ch)
    return "".join(out)


def _gen_dna(d, c, size, diff):
    gc = 0.35 + 0.3 * d.random()
    units = [_rand_dna(d, d.randint(200, 1500), gc) for _ in range(8)]
    p_rep = [0.7, 0.5, 0.35, 0.2][min(diff, 3)]
    mut = [0.005, 0.02, 0.05, 0.1][min(diff, 3)]
    seq, total = [], 0
    while total < size:
        if c.random() < p_rep:
            piece = _mutate(c, c.choice(units), mut)
        else:
            piece = _rand_dna(c, c.randint(100, 800), gc)
        seq.append(piece)
        total += len(piece)
    s = "".join(seq)
    lines = [">seq%d len=%d\n" % (c.randint(1, 999), len(s))]
    lines += [s[i:i + 70] + "\n" for i in range(0, len(s), 70)]
    return "".join(lines).encode()[:size]


# ------------------------------------------------------------------- fastq
def _gen_fastq(d, c, size, diff):
    gc = 0.35 + 0.3 * d.random()
    genome = _rand_dna(d, 20000, gc)
    err = [0.001, 0.005, 0.01, 0.03][min(diff, 3)]
    L = d.choice([75, 100, 150])
    out, n, i = [], 0, 0
    while n < size:
        i += 1
        pos = c.randint(0, len(genome) - L)
        read = _mutate(c, genome[pos:pos + L], err)
        q, qs = 38, []
        for _ in range(L):
            q = max(2, min(41, q + c.choice([-2, -1, 0, 0, 0, 1])))
            qs.append(chr(33 + q))
        rec = "@read%d\n%s\n+\n%s\n" % (i, read, "".join(qs))
        out.append(rec)
        n += len(rec)
    return "".join(out).encode()[:size]


# ------------------------------------------------------------------ binary
def _gen_binary(d, c, size, diff):
    nch = d.randint(3, 8)
    freqs = [d.random() * 0.2 + 0.01 for _ in range(nch)]
    amps = [d.randint(500, 8000) for _ in range(nch)]
    noise = [1, 4, 16, 64][min(diff, 3)]
    frame = struct.Struct("<I" + "h" * nch)
    out, counter, t = bytearray(), c.randint(0, 2 ** 20), 0
    while len(out) < size:
        counter += 1
        t += 1
        vals = [int(amps[i] * math.sin(freqs[i] * t) + c.gauss(0, noise)) for i in range(nch)]
        out += frame.pack(counter & 0xFFFFFFFF, *vals)
    return bytes(out[:size])


_GENS = {"text": _gen_text, "logs": _gen_logs, "json": _gen_json, "csv": _gen_csv,
         "dna": _gen_dna, "fastq": _gen_fastq, "binary": _gen_binary}


def generate(family: str, dialect_seed, content_tag: str, size: int, difficulty: int,
             salt: str = "") -> bytes:
    """Generate one file. `salt` is mixed into the *content* seed only."""
    d = _rng("dialect", family, dialect_seed)
    c = _rng("content", family, dialect_seed, content_tag, salt)
    return _GENS[family](d, c, size, difficulty)
