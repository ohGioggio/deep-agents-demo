# Changelog, CI, tags and branches: plan (wave 4 of v0.10.2)

**Goal:** every release says what changed, is tested before it reaches `main`, and is published the same way each time.

1. **`changelogs/`**, one file per version since v0.2.0 (`vX.Y.Z.md`, titled `# vX.Y.Z (YYYY-MM-DD)`) and an index, `README.md`, newest first (the user's choice over a single file), from the tag messages and the commits between the tags. Written for the person who uses the app: what they can do now, what was wrong, what they have to do after updating. v0.10.2 opens with "After updating" (things that behave differently), then Fixed, Changed, Documentation.
2. **Version 0.10.2** in `pyproject.toml` and `uv.lock`. A test keeps the version and the changelogs in step.
3. **CI** (`ci.yml`), beside the tests:
   - *Lint:* Ruff, only rules that find mistakes (syntax, undefined and unused names, unused imports), at a fixed version.
   - *Private files:* no tracked file from `data/`, `demo_workspace/`, `.env` or a database, and nothing that has the shape of a real key.
   - *Dependencies:* known vulnerabilities in the locked versions. Weekly and on demand, and not required for a merge: a new advisory is news, not a fault of the change being merged.
4. **Release** (`release.yml`), when a tag `v*` is pushed: the tag must match the version and be on `main`; the tests run; then a GitHub release is made with that version's file as its text.
5. **Rules, in `CONTRIBUTING.md`:** `main` can always be released. Work happens on short `fix/...`, `feat/...` and `docs/...` branches and reaches `main` through a pull request with CI green. Patch number for fixes, minor for features. An annotated tag `vX.Y.Z` after CI is green on `main`, never before (v0.9.2 is why).

Type checks and a faster suite come later (roadmap).
