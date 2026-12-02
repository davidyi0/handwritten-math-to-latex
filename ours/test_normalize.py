"""
Tests for normalize.py: each step on its own, then the whole pipeline.

Run from the repo root: .venv/bin/python -m pytest -v ours/test_normalize.py
"""

import re

import pytest

from ours.normalize import brace_scripts, drop, normalize, rewrite, sort_scripts, symbolize
from ours.test_splits import read_test_subset

LABELS = [row["label"] for row in read_test_subset()]                   # the 2,000 test labels


def test_symbolize_splits_commands_braces_and_characters():
    assert symbolize(r"\frac{a}{b}") == [r"\frac", "{", "a", "}", "{", "b", "}"]


def test_drop_removes_left_and_right():
    assert drop([r"\left", "(", "x", r"\right", ")"]) == ["(", "x", ")"]


def test_drop_removes_the_dot_after_left():
    assert drop([r"\left", ".", "x", r"\right", ")"]) == ["x", ")"]     # \left. is an invisible bracket


def test_rewrite_merges_look_alikes():
    assert rewrite(["x", r"\geqslant", "1"]) == ["x", r"\geq", "1"]


def test_brace_scripts_braces_a_bare_argument():
    assert brace_scripts("x ^ 2 _ { 1 }".split()) == "x ^ { 2 } _ { 1 }".split()


def test_sort_scripts_puts_the_subscript_first():
    assert sort_scripts("x ^ { 2 } _ { 1 }".split()) == "x _ { 1 } ^ { 2 }".split()


@pytest.mark.parametrize(
    "latex, expected",
    [
        ("x ^ { 2 } _ { 1 }", "x _ { 1 } ^ { 2 }"),                                         # subscript goes first
        (r"x \geqslant 1", r"x \geq 1"),                                                    # look-alike merged
        (r"$\left( x \right)$", "( x )"),                                                   # $ and \left \right dropped
        (r"\[ (a+b) \]", "( a + b )"),                                                      # display math dropped
        (r"\left. x ^ { 2 } \right| _ { 0 } ^ { 1 }", r"x ^ { 2 } \vert _ { 0 } ^ { 1 }"),  # \left. trap, | merged
        (r"1 , \ldots , n", r"1 , \cdots , n"),                                             # \ldots merged
        ("| x |", r"\vert x \vert"),                                                        # bars merged
        ("x ^ { a ^ { 2 } } _ { i _ { 1 } }", "x _ { i _ { 1 } } ^ { a ^ { 2 } }"),         # nested groups move whole
        ("a ^ { 2 } + b _ { 1 }", "a ^ { 2 } + b _ { 1 }"),                                 # different bases: no swap
        ("x^2", "x ^ { 2 }"),                                                               # bare script braced
        ("x^2_1", "x _ { 1 } ^ { 2 }"),                                                     # braced, then subscript first
        (r"e^\alpha", r"e ^ { \alpha }"),                                                   # a command is one symbol
        ("x^10", "x ^ { 1 } 0"),                                                            # without braces, one symbol only
        (r"x^\frac{1}{2}", r"x ^ \frac { 1 } { 2 }"),                                       # command with arguments kept
        ("[ 0 , 1 )", "[ 0 , 1 )"),                                                         # plain brackets kept
        (r"\{ x \}", r"\{ x \}"),                                                           # escaped braces kept
        ("3 . 1 4", "3 . 1 4"),                                                             # a dot not after \left
        ("", ""),                                                                           # empty prediction
    ],
)
def test_normalize(latex, expected):
    assert normalize(latex) == expected


def test_normalizing_twice_changes_nothing():
    bad = [label for label in LABELS if normalize(normalize(label)) != normalize(label)]
    assert bad == []                                                    # pytest lists any label that breaks the rule


def unbrace(label):
    """The label as most people type it: x ^ 2 instead of x ^ { 2 }."""
    return re.sub(r"([\^_]) \{ ([^{}\s]+) \}", r"\1 \2", label)


def test_bare_scripts_match_their_braced_labels():
    pairs = [(unbrace(label), label) for label in LABELS if unbrace(label) != label]
    assert pairs                                                        # 778 of the 2,000 labels have one
    bad = [label for bare, label in pairs if normalize(bare) != normalize(label)]
    assert bad == []                                                    # pytest lists any label that breaks the rule


def test_symbolize_reproduces_every_label():
    bad = [label for label in LABELS if " ".join(symbolize(label)) != label]
    assert bad == []                                                    # the labels are already split into symbols


@pytest.mark.parametrize("latex", ["x ^ { 2", "x ^ { 2 } }"])
def test_unbalanced_braces_do_not_crash(latex):
    assert isinstance(normalize(latex), str)
