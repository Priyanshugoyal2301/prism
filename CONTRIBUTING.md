# Contributing to prism

Thanks for helping make document search feel alive. Small, focused pull
requests are the fastest to merge.

## Set up

```bash
git clone https://github.com/Priyanshugoyal2301/prism.git
cd prism
python -m venv .venv && source .venv/bin/activate
pip install fastapi "uvicorn[standard]" websockets pydantic pydantic-settings \
            rank-bm25 numpy httpx structlog pytest
uvicorn app.main:app --port 8000        # demo corpus, no key needed
pytest -q                               # all tests must pass
```

Try the own-documents flow before changing it:
`python -m app.ingest sample_docs/` then serve with
`CORPUS_PATH=data/corpus/custom_corpus.json`.

## Ground rules

- **Citations are sacred.** No change may let an answer claim something its
  cited chunk does not support. Add a test when you touch synthesis/verifier.
- **Degrade, don't die.** New features should keep working when WebSocket is
  blocked, when no LLM key is set, and when dense retrieval is unavailable.
- **Honest numbers.** Performance claims in code, docs or PRs need a
  measurement (`bench/latency.py`) and the corpus size it was measured at.
- **No secrets in the repo.** Keys go in `.env` (git-ignored), never in code,
  tests, or issue reports.
- Keep the frontend a single file unless a change truly needs a build step.

## Pull requests

1. Branch from `main`, one concern per PR.
2. `pytest -q` green; add tests for new behaviour.
3. Describe what changed, how you verified it (commands/output), and any
   user-visible effect. Screenshots for UI changes.

## Reporting bugs / ideas

Use the issue templates. For bugs, include the transport line from the
console diagnostics, your browser, and whether the demo or a custom corpus
was loaded. Feature ideas that fit the roadmap in the README are especially
welcome.
