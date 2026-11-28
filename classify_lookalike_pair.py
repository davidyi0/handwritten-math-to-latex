# Use Chatgpt to classify the KNN's pair, classify them into two category, merge and never merge 
from datetime import date
from pathlib import Path
from openai import OpenAI 


PROMPT = r"""You are helping build a LaTeX normalizer that scores a handwritten-math recognizer.
The normalizer only rewrites symbols that express the same semantic meaning.
For example, \cdots and \ldots both mean "and so on", so they merge. On the contrary, \phi and \varphi
are two forms of one letter, but a writer can use both in one expression for different quantities, so they don't.
You get two LaTeX symbols separated by a tab. They come from an image search, so many are unrelated;
don't judge how they look.
Answer merge if they always express the same meaning, otherwise never merge.
Answer with exactly one of: merge, never merge. Output nothing else."""
CANDIDATES = Path("lookalike_candidates.tsv")
OUT = Path("lookalike_decisions.tsv")
MODEL = "gpt-6.2-astra"
DECISIONS = {"merge", "never merge"}

def read_candidates(path=CANDIDATES):
    header, *lines = path.read_text(encoding="utf-8").splitlines()
    columns = header.split("\t")
    return [dict(zip(columns, line.split("\t"))) for line in lines if line ]


def classify(client, symbol, neighbour):
    response = client.responses.create(model=MODEL, instructions = PROMPT, input=f"{symbol}\t{neighbour}", reasoning={"effort":"medium"})
    if response.status != "completed":
        raise ValueError(f"{symbol} / {neighbour}: the reply stopped early ({response.status})")
    decision = response.output_text.strip().lower()
    if decision not in DECISIONS:
        raise ValueError(f"{symbol} / {neighbour}: unexpected reply {response.output_text!r}")
    return decision

COLUMNS = ["symbol", "neighbour", "decision"]

def write_decisions(path, rows):
    lines = ["\t".join(COLUMNS)] + ["\t".join(row) for row in rows]         
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n") 

def main():

    if OUT.exists():                                                  
        raise SystemExit(f"{OUT} already exists; move it away first so your checking isn't overwritten")
    rows = read_candidates(CANDIDATES)                                 
    client = OpenAI()                                                  
    out = []
    for number, row in enumerate(rows, start=1):
        if row["action"] == "merge":                                  
            decision = "merge"
        else:                                                         
            decision = classify(client, row["symbol"], row["neighbour"])
        out.append([row["symbol"], row["neighbour"], decision]) 
        print(f"{number}/{len(rows)}  {row['symbol']}  {row['neighbour']}  {decision}")
    write_decisions(OUT, out)
    print(f"wrote {len(out)} rows to {OUT}")


if __name__ == "__main__":
    main()


