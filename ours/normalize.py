"""
Normalize Latex before scoring, need to see gemini's output examples
"""

import re
from itertools import groupby

SYMBOLS = re.compile(r"\\[A-Za-z]+|\\.|\S")

REWRITE = {
    r"\ldots": r"\cdots",
    r"\geqslant": r"\geq",
    "|": r"\vert",
}

DROP = {
    "$",
    r"\[",
    r"\]",
    r"\(",
    r"\)",
    r"\left",
    r"\right",
    r"\displaystyle",
    r"\limits",
    r"\,",
    r"\;",
    r"\:",
    r"\!",
    r"\quad",
    r"\qquad",
    "~",
}


# tokenize the latex expression
def symbolize(latex):
    return SYMBOLS.findall(latex)


# rewrite the symbols that have the same semantic meaning
def rewrite(symbols):
    return [REWRITE.get(symbol, symbol) for symbol in symbols]


# f ' is f ^ { \prime } in TeX, and f ' ' is f ^ { \prime \prime }
def expand_primes(symbols):
    out = []
    for symbol, run in groupby(symbols):
        count = len(list(run))
        if symbol == "'":
            out += ["^", "{", *[r"\prime"] * count, "}"]
        else:
            out += [symbol] * count
    return out


# x ^ 2 is equivalent to x ^ { 2 }: without braces, a script takes one symbol
def brace_scripts(symbols):
    out = []
    for i, symbol in enumerate(symbols):
        bare = (
            i > 0
            and symbols[i - 1] in ("^", "_")
            and symbol not in ("{", "}", "^", "_")
            and not (symbol.startswith("\\") and symbols[i + 1 : i + 2] == ["{"])
        )
        out += ["{", symbol, "}"] if bare else [symbol]
    return out


# x ^ {1} _ {2}  is equivalent to x _ {2} ^ {1}
def sort_scripts(symbols):
    out = list(symbols)

    def group_end(symbols, start):
        depth = 0
        for i in range(start, len(symbols)):
            if symbols[i] == "{":
                depth += 1
            elif symbols[i] == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
        return len(symbols)

    i = 0
    while i < len(out):
        if out[i] == "^" and i + 1 < len(out) and out[i + 1] == "{":
            sup_end = group_end(out, i + 1)
            if (
                sup_end + 1 < len(out)
                and out[sup_end] == "_"
                and out[sup_end + 1] == "{"
            ):
                sub_end = group_end(out, sup_end + 1)
                out[i:sub_end] = out[sup_end:sub_end] + out[i:sup_end]
        i += 1
    return out


# drop semanticless symbol
def drop(symbols):
    out = []
    for i, symbol in enumerate(symbols):
        if symbol in DROP:
            continue
        if symbol == "." and i > 0 and symbols[i - 1] in (r"\left", r"\right"):
            continue
        out.append(symbol)
    return out


def normalize(latex):
    return " ".join(
        sort_scripts(brace_scripts(expand_primes(rewrite(drop(symbolize(latex))))))
    )
