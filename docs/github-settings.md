# GitHub settings — owner click-guide

Two minutes in the GitHub UI. These are repo settings only the owner can
change; nothing here is in code. Do them in this order.

## 1. About (description, website, topics)

Repo home → **About** (right sidebar) → gear icon:

- **Description:**
  `Streaming live RAG: speak or type, documents fetch while you talk, cited answers from your own files. BM25 + BGE/FAISS hybrid, citation verification, no API key needed.`
- **Website:** `https://prism-rag.onrender.com`
- **Topics** (paste one at a time, Enter after each):
  `rag`, `retrieval-augmented-generation`, `voice-search`, `bm25`, `faiss`,
  `fastapi`, `websocket`, `server-sent-events`, `citation-verification`,
  `document-search`, `python`, `open-source`
- Tick **Releases** / **Packages** off if shown empty; leave the rest.

Also: repo home → **Pin** button (top right) pins prism to your profile.

## 2. Dependabot PRs — merge order

Five update PRs are open. Merge smallest-risk first, one at a time, and let
each finish before the next (they touch overlapping pin files, so GitHub may
ask you to update the branch — click **Update branch**, wait for checks):

1. **pydantic 2.14.4** — validation library, patch-level.
2. **uvicorn 0.58.0** — server; the test suite covers the transports.
3. **fastapi 0.168.4** — framework; biggest surface, merge after the two above.
4. **faiss-cpu ≥1.16.1** — dense retrieval only; not in the slim deploy image.
5. **sentence-transformers ≥6.3.0** — embeddings only; same, local/full install.

The pins in `requirements.lock` / `requirements-deploy.txt` already match
these versions and the full test suite (219 tests) passes on them, so these
merges should be uneventful. If a PR conflicts because the pins already
moved, close it with a comment instead of forcing it.

## 3. Branch protection that won't block you

Settings → **Branches** → **Add branch ruleset** (or "Protect this branch"
on the banner), target `main`:

- ✅ **Restrict deletions**
- ✅ **Block force pushes**
- ✅ **Require a pull request before merging** — but set
  **Required approvals: 0**. This keeps history reviewable without
  deadlocking a solo maintainer (you cannot approve your own PR).
- ❌ Do **not** require status checks yet: the CI workflow file cannot be
  pushed by the integration that maintains this repo, so a required check
  that never reports would block every merge. Add it only after you push
  `.github/workflows/ci.yml` yourself from your own machine and see a green
  run on a PR.
- ❌ Leave **Do not allow bypassing** unchecked while you are the only
  maintainer — you keep an escape hatch; revisit when contributors arrive.

Note: direct pushes to `main` by you still work under these settings only
if you leave the PR requirement off. With it on, your own changes go
through a PR too (0 approvals = merge immediately). Pick based on how you
actually work; the force-push/deletion blocks are the important part.

## 4. Security tab

Settings → **Code security and analysis** (or the **Security and quality**
tab), enable:

- ✅ **Private vulnerability reporting** (matches `SECURITY.md`)
- ✅ **Secret scanning** and **Push protection**
- ✅ **Dependabot alerts** and **Dependabot security updates**
  (version updates are already configured in `.github/dependabot.yml`)
- ✅ **Code scanning** (CodeQL default setup) if offered — free for public repos

## 5. Social preview

Settings → **General** → **Social preview** → upload a 1280×640 PNG.
Export `docs/assets/hero.svg` at that size (any SVG-to-PNG tool), or use a
frame from `docs/assets/demo.gif`. This is the image shown when the repo
link is shared.

## 6. Discussions (optional, at launch)

Settings → **General** → Features → ✅ **Discussions** when you post the
launch announcement, so questions have a home that is not Issues.
