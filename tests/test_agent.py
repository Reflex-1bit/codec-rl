from codecrl.agent import FakeBackend, parse_files, run_agent
from codecrl.grader import grade
from codecrl.tasks import TaskSpec

SPEC = TaskSpec("t-text", "train", "text", 1_000_002, 16 * 1024, 1, 2)

GOOD = '''Here you go.
```python
# FILE: compress.py
import sys, lzma
open(sys.argv[2], 'wb').write(lzma.compress(open(sys.argv[1], 'rb').read(), preset=9 | lzma.PRESET_EXTREME))
```
```python
# FILE: decompress.py
import sys, lzma
open(sys.argv[2], 'wb').write(lzma.decompress(open(sys.argv[1], 'rb').read()))
```'''

BAD = "```python\n# FILE: compress.py\nprint('x')\n```"


def test_parse_files():
    assert set(parse_files(GOOD)) == {"compress.py", "decompress.py"}
    assert set(parse_files(BAD)) == {"compress.py"}
    assert parse_files("no code here") == {}


def test_agent_recovers_after_bad_first_turn(tmp_path):
    roll = run_agent(FakeBackend([BAD, GOOD]), SPEC, tmp_path / "r", max_turns=2)
    assert roll.turns == 2 and roll.best_visible > 0.3
    assert grade(SPEC, roll.final_dir).reward > 0.3


def test_agent_with_no_valid_files_scores_zero(tmp_path):
    roll = run_agent(FakeBackend([BAD]), SPEC, tmp_path / "r", max_turns=2)
    assert grade(SPEC, roll.final_dir).reward == 0.0


def test_parse_accepts_truncated_final_block():
    cut = "```python\n# FILE: compress.py\nimport sys\n```\n```python\n# FILE: decompress.py\nimport sys\nprint(1"
    assert set(parse_files(cut)) == {"compress.py", "decompress.py"}


def test_parse_rejects_empty_body():
    assert parse_files("```python\n# FILE: compress.py\n```") == {}


def test_missing_feedback_names_the_file():
    from codecrl.agent import missing_feedback
    assert "decompress.py" in missing_feedback({"compress.py": "x"})
    assert "compress.py and decompress.py" in missing_feedback({})
