# AGENTS.md

Instructions for AI agents working in this repository. See [.agents/docs/overview.md](.agents/docs/overview.md) for the design and [README.md](README.md) for usage.

## Project overview

Google Colab notebooks that generate photorealistic images and save them to Google Drive. There is no server, UI or database: `notebooks/gen_common.py` holds the shared code, and each notebook holds its settings and provider-specific code.

```bash
pytest notebooks   # needs pytest, requests and pillow; calls no real API
```

## Constraints that must never be broken

1. **This repository is public. Commit notebooks without outputs**, which would publish prompts and images. The tests check this.
2. **API keys live only in Colab secrets**, read through `gen.get_secret`. Never put a key in a notebook, a form field, a log or a run record.
3. **Generation is two-step: 4 candidates → pick one → final.** The final cell must do nothing until a candidate number is chosen, so "Run all" never triggers a paid final.
4. **Save each result to Drive as soon as it exists**, and never overwrite a final. Runtimes disconnect without warning.
5. **`{kind}/{work name}/` on Drive holds finals only.** Candidates go to `_candidates/`, records to `_log/`.
6. **`IMAGE_SYSTEM_PROMPT` must always include**: output only an English prompt, photorealistic/live-action mandatory, anime/illustration excluded, photographic look reinforced via lens, depth of field and lighting. Audio rules get their own prompt.
7. **Confirm model IDs and API parameters against the official docs right before changing them.**
8. **Keep dependencies minimal.** Use what Colab preinstalls and call cloud APIs over REST. Pin ComfyUI to a release tag, use stock nodes only, and verify downloaded models by SHA-256.
9. **ComfyUI listens on 127.0.0.1 only.** Do not add tunnels: Colab forbids remote proxies and web hosting.

The files on Drive are copies of this repository. After a change is approved, copy the notebooks and `gen_common.py` to `My Drive/Colab Notebooks/generative-studio/`, checking first that the Drive copy has no edits that would be lost.

## Commit message convention

Releases are automated with [Release Please](https://github.com/googleapis/release-please) (`.github/workflows/release.yml`). The version bump is derived from the **Conventional Commits** prefix in each commit message, so always include one.

| prefix | purpose | version bump |
|--------|------|---------------|
| `feat:` | new feature | minor |
| `fix:` | bug fix | patch |
| `feat!:` / `fix!:` | breaking change | major |
| `chore:` / `docs:` / `refactor:` / `test:` | other | none |

- Release PRs merge into `main` (merging elsewhere does not create a tag or GitHub Release).
- Don't cram multiple changes into one commit — split by what a single prefix can describe.

## Code conventions

- **English only, everywhere in this repo** — code comments, docstrings, commit messages, `.env.example` templates, UI copy, `.agents/` docs. The target users are English-speaking, regardless of what language a conversation with an agent happens to be conducted in. Don't leave Japanese (or any other non-English text) in anything that gets committed, even as a byproduct of working in a non-English conversation.
- Comments only to explain "why", kept minimal. Never write comments that explain "what" the code does.
- Don't add abstractions or future-proofing beyond what the task requires (YAGNI).
- Prefer editing existing files; create new files only when necessary.
