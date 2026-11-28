"""
Tests for classify_lookalike_pair.py. A fake client stands in for OpenAI, so nothing is sent and no key is needed.

Run: python -m pytest -q test_classify_lookalike_pair.py
"""

from types import SimpleNamespace

import pytest

from ours import classify_lookalike_pair as clp

CANDIDATES_TSV = (
    "symbol\tneighbour\taction\n"
    "!\t\\mid\tunknown\n"
    "|\t\\vert\tmerge\n"
    "\\phi\t\\varphi\tunknown\n"
)


class FakeClient:
    """Stands in for OpenAI(): each request gets the next reply in `replies`."""

    def __init__(self, *replies, status="completed"):
        self.replies = list(replies)
        self.status = status
        self.calls = []
        self.responses = self                  # so that client.responses.create(...) works

    def create(self, **request):
        self.calls.append(request)
        return SimpleNamespace(status=self.status, output_text=self.replies.pop(0))


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A small candidates file, with the script's CANDIDATES and OUT pointed into tmp_path."""
    candidates = tmp_path / "candidates.tsv"
    candidates.write_text(CANDIDATES_TSV, encoding="utf-8")
    monkeypatch.setattr(clp, "CANDIDATES", candidates)
    monkeypatch.setattr(clp, "OUT", tmp_path / "decisions.tsv")
    return SimpleNamespace(candidates=candidates, out=tmp_path / "decisions.tsv")


def test_prompt_keeps_its_backslashes():
    assert "\\varphi" in clp.PROMPT                     # in the old prompt and the new one
    assert "\x0b" not in clp.PROMPT                     # what "\v" turns into in a normal string


def test_read_candidates(files):
    assert clp.read_candidates(files.candidates) == [
        {"symbol": "!", "neighbour": "\\mid", "action": "unknown"},
        {"symbol": "|", "neighbour": "\\vert", "action": "merge"},
        {"symbol": "\\phi", "neighbour": "\\varphi", "action": "unknown"},
    ]


def test_classify_sends_the_pair_and_reads_the_answer():
    client = FakeClient("Never merge\n")
    assert clp.classify(client, "!", "\\mid") == "never merge"
    request = client.calls[0]
    assert request["model"] == clp.MODEL
    assert request["instructions"] == clp.PROMPT
    assert request["input"] == "!\t\\mid"
    assert "effort" in request["reasoning"]               # the level itself is yours to tune


@pytest.mark.parametrize("reply", ["merge.", "Merge, because they look alike", "maybe", ""])
def test_classify_rejects_any_other_reply(reply):
    with pytest.raises(ValueError):
        clp.classify(FakeClient(reply), "!", "\\mid")


def test_classify_rejects_a_reply_that_stopped_early():
    with pytest.raises(ValueError):
        clp.classify(FakeClient("merge", status="incomplete"), "!", "\\mid")


def test_write_decisions(tmp_path):
    path = tmp_path / "decisions.tsv"
    clp.write_decisions(path, [["!", "\\mid", "never merge"], ["|", "\\vert", "merge"]])
    assert path.read_text(encoding="utf-8") == (
        "symbol\tneighbour\tdecision\n"
        "!\t\\mid\tnever merge\n"
        "|\t\\vert\tmerge\n"
    )


def test_main_sends_only_the_unknown_rows(files, monkeypatch):
    client = FakeClient("never merge", "never merge")
    monkeypatch.setattr(clp, "OpenAI", lambda: client)
    clp.main()
    assert [call["input"] for call in client.calls] == ["!\t\\mid", "\\phi\t\\varphi"]    # the merge row isn't sent
    assert files.out.read_text(encoding="utf-8").splitlines() == [
        "symbol\tneighbour\tdecision",
        "!\t\\mid\tnever merge",
        "|\t\\vert\tmerge",
        "\\phi\t\\varphi\tnever merge",
    ]


def test_main_never_overwrites_the_decisions_file(files, monkeypatch):
    files.out.write_text("hand edits\n", encoding="utf-8")

    def no_client():
        raise AssertionError("main must stop before it creates a client")

    monkeypatch.setattr(clp, "OpenAI", no_client)
    with pytest.raises(SystemExit):
        clp.main()
    assert files.out.read_text(encoding="utf-8") == "hand edits\n"
