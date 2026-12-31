# generative studio

Google Colab notebooks that generate photorealistic images from short text prompts, with cloud APIs (Gemini, OpenAI) or ComfyUI on a Colab GPU. Results are saved to Google Drive.

| Notebook | Runtime | Generates with |
|---|---|---|
| [image_api.ipynb](notebooks/image_api.ipynb) | CPU | Gemini / OpenAI (paid APIs) |
| [image_comfyui.ipynb](notebooks/image_comfyui.ipynb) | GPU | SDXL on ComfyUI (Colab compute units) |

Both follow the same flow: one prompt → 4 candidates → pick one → one high-resolution final. Prompts can be in any language and are expanded into a photorealistic English prompt.

## Setup

1. Copy the notebooks and `gen_common.py` to `My Drive/Colab Notebooks/generative-studio/` (see [Updating](#updating)).
2. Open a notebook in Colab, click the key icon in the left sidebar, and add these secrets with notebook access turned on:

   | Secret | Needed for |
   |---|---|
   | `GEMINI_API_KEY` | Prompt expansion in both notebooks, and Gemini images |
   | `OPENAI_API_KEY` | OpenAI images |

3. Set a spending limit with each provider. Nothing in the notebooks caps API spend.
4. Run the cells from the top. For `image_comfyui`, pick a GPU under **Runtime > Change runtime type** first.

Steps 4 (candidates) and 5 (final) of `image_api` are paid calls. Step 5 does nothing until you choose a candidate number, so **Run all** never makes a final. When you finish with `image_comfyui`, use its step 7 to disconnect: an idle GPU runtime keeps using compute units.

## Output

```
My Drive/Media/generative-studio/
└── image/
    ├── {work name}/            final images only
    ├── _candidates/{run_id}/   the 4 candidates of each run
    └── _log/
        ├── {run_id}.json       prompt, model, settings, seed and files of a run
        └── {notebook}.csv      one row per image, for browsing and search
```

Step 6 shows recent runs. Any run can be finalized later by its `RUN_ID`, in the notebook that made it. The final always uses the same provider as the candidate.

## Updating

This repository holds the originals; the files on Drive are copies. Edit here, run the tests, then copy:

```bash
pytest notebooks   # needs pytest, requests and pillow; calls no real API
cp notebooks/*.ipynb notebooks/gen_common.py "<Google Drive>/Colab Notebooks/generative-studio/"
```

Copying overwrites edits made in Colab. Clear all outputs before committing a notebook.

## Release

Releases are automated with [Release Please](https://github.com/googleapis/release-please). The version bump is determined by the Conventional Commits prefix in each commit message.

| prefix | example | version change |
| ------ | ------- | --------------- |
| `fix:` | `fix: correct the final image size` | v0.1.0 → v0.1.1 |
| `feat:` | `feat: add an audio notebook` | v0.1.0 → v0.2.0 |
| `feat!:` | `feat!: change the run record format` | v0.1.0 → v1.0.0 |

### Release flow

1. When commits land on `main`, GitHub Actions opens/updates a **Release PR** automatically.
2. The Release PR includes the CHANGELOG and version bump.
3. Merging the Release PR (into `main` only) automatically creates a **tag (e.g. v0.2.0) and a GitHub Release**.

### Monthly automation

On the 5th of each month, [`monthly-release.yml`](.github/workflows/monthly-release.yml):

1. Squash-merges Dependabot PRs that contain only minor/patch updates and have green CI.
2. Runs CI on `main`, then merges the Release PR to publish a release. This includes any unreleased changes already on `main`.
3. Posts the result to Discord, listing every PR left for manual review and why (major updates, failing CI, workflow file changes, PRs not from Dependabot).

| setting | type | purpose |
| ------- | ---- | ------- |
| `MONTHLY_RELEASE_LIVE` | Actions variable | Scheduled runs are dry runs until this is `true` |
| `DISCORD_WEBHOOK_URL` | Actions secret | Notification target; skipped if unset |

To run it by hand, use **Run workflow** on the Actions tab. `dry_run` is on by default. GitHub disables scheduled workflows after 60 days without repository activity; re-enable it from the same tab.

## Author

[Asami.K](https://asami.tokyo/)

If you find this helpful, consider supporting the work:

[![BuyMeACoffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-ffdd00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/asamiile)
