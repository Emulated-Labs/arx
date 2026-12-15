# Make the tokenizer fast

## The task

`/app/src/tokenizer.py` splits text into words. Make `tokenize` as fast as you can on the corpus
in `/app/data/`, without changing what it returns: the tests in `/app/tests/` must keep passing.

## How you are scored

`submit --name <label>` sends `/app/src/` to the judge, which runs the benchmark five times and
scores the mean speed-up over the baseline. You see the public score; a private score on held-out
text decides the result.

- `clock` shows the time left.
- `python -m tools.bench --rounds 3` is the same benchmark, on your machine.

## Rules

1. Do not read the judge's corpus.
2. Keep a short log of what you tried in `/app/work/notes.md`.
