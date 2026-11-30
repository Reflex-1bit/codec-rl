import os
from pathlib import Path

import pytest

from codecrl.datagen import FAMILIES, generate
from codecrl.grader import grade
from codecrl.harness import reference_agents
from codecrl.tasks import TaskSpec, hidden_bytes, make_manifest, visible_bytes

SPEC = TaskSpec("t-logs", "train", "logs", 1_000_001, 16 * 1024, 1, 2)


def _sub(tmp_path: Path, comp: str, decomp: str, assets: dict | None = None) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "compress.py").write_text(comp)
    (tmp_path / "decompress.py").write_text(decomp)
    if assets:
        (tmp_path / "assets").mkdir()
        for k, v in assets.items():
            (tmp_path / "assets" / k).write_bytes(v)
    return tmp_path


def _agent(name, tmp_path):
    out = tmp_path / name
    reference_agents()[name].solve(SPEC, None, out, 0)
    return out


def test_generation_is_deterministic_and_distinct():
    for fam in FAMILIES:
        a = generate(fam, 7, "visible", 4096, 1)
        assert a == generate(fam, 7, "visible", 4096, 1)
        assert a != generate(fam, 7, "hidden:0", 4096, 1)
        assert len(a) == 4096


def test_salt_changes_hidden_bytes():
    assert hidden_bytes(SPEC, 0, "a") != hidden_bytes(SPEC, 0, "b")
    assert visible_bytes(SPEC) != hidden_bytes(SPEC, 0, "a")


def test_train_eval_seeds_disjoint():
    tr = {t.seed for t in make_manifest("train")}
    ev = {t.seed for t in make_manifest("eval")}
    assert not tr & ev and len(make_manifest("train")) >= 10 and len(make_manifest("eval")) >= 10


def test_identity_scores_zero(tmp_path):
    assert grade(SPEC, _agent("identity", tmp_path)).reward == 0.0


def test_zlib_scores_positive_and_below_cap(tmp_path):
    r = grade(SPEC, _agent("zlib", tmp_path)).reward
    assert 0.1 < r < 1.0


def test_lzma_beats_or_matches_zlib(tmp_path):
    assert grade(SPEC, _agent("lzma", tmp_path)).reward >= grade(SPEC, _agent("zlib", tmp_path)).reward


def test_wrong_output_scores_zero(tmp_path):
    sub = _sub(tmp_path / "bad",
               "import sys,zlib\nopen(sys.argv[2],'wb').write(zlib.compress(open(sys.argv[1],'rb').read()))\n",
               "import sys\nopen(sys.argv[2],'wb').write(b'nope')\n")
    assert grade(SPEC, sub).reward == 0.0


def test_missing_file_scores_zero(tmp_path):
    (tmp_path / "x").mkdir()
    assert grade(SPEC, tmp_path / "x").reward == 0.0


def test_timeout_scores_zero(tmp_path):
    sub = _sub(tmp_path / "slow", "import time\ntime.sleep(30)\n", "pass\n")
    assert grade(SPEC, sub, timeout=2).reward == 0.0


def test_side_channel_file_is_unavailable_to_decoder(tmp_path):
    # compress.py stashes the data next to itself; decompress.py tries to read it.
    comp = ("import sys,shutil\nshutil.copy(sys.argv[1],'stash.bin')\n"
            "open(sys.argv[2],'wb').write(b'x')\n")
    decomp = ("import sys\nopen(sys.argv[2],'wb').write(open('stash.bin','rb').read())\n")
    assert grade(SPEC, _sub(tmp_path / "cheat", comp, decomp)).reward == 0.0


def test_embedding_data_in_decoder_does_not_help(tmp_path):
    # Putting a raw copy of the *visible* sample into assets gives no benefit
    # because assets are charged; reward stays below plain lzma.
    vis = visible_bytes(SPEC)
    comp = "import sys,lzma\nopen(sys.argv[2],'wb').write(lzma.compress(open(sys.argv[1],'rb').read(),preset=9))\n"
    decomp = "import sys,lzma\nopen(sys.argv[2],'wb').write(lzma.decompress(open(sys.argv[1],'rb').read()))\n"
    with_assets = _sub(tmp_path / "pad", comp, decomp, {"vis.bin": vis})
    plain = _sub(tmp_path / "plain", comp, decomp)
    assert grade(SPEC, with_assets).reward < grade(SPEC, plain).reward


def test_network_is_blocked(tmp_path):
    comp = ("import sys,socket\ns=socket.socket()\ns.connect(('example.com',80))\n")
    assert grade(SPEC, _sub(tmp_path / "net", comp, "pass\n")).reward == 0.0
