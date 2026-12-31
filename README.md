# generative studio

Google Colab notebooks that generate photorealistic images from short text prompts, and ambient sound for looping landscape videos, with cloud APIs or ComfyUI on a Colab GPU. Results are saved to Google Drive.

| Notebook | Runtime | Generates with |
|---|---|---|
| [image_api.ipynb](notebooks/image_api.ipynb) | CPU | Gemini / OpenAI (paid APIs) |
| [image_comfyui.ipynb](notebooks/image_comfyui.ipynb) | GPU | SDXL on ComfyUI (Colab compute units) |
| [audio_ambient_api.ipynb](notebooks/audio_ambient_api.ipynb) | CPU | Stable Audio 3.0 (paid API) |
| [audio_ambient_comfyui.ipynb](notebooks/audio_ambient_comfyui.ipynb) | GPU | Stable Audio 3 Medium on ComfyUI (Colab compute units) |

**Images**: one prompt → 4 candidates → pick one → one high-resolution final. Prompts can be in any language and are expanded into a photorealistic English prompt.

**Sound**: a silent loop video → 4 candidates of about 6 minutes, compared with the picture → pick one or more and adjust volume and tone → a seamless sound, alone or with a 60-minute video. Gemini watches the video and writes the prompt. If the video is not ready yet, start from an image such as a screenshot and add the video in step 5. The loop can be anywhere in your Drive; 1 to 5 minutes is recommended, 10 is the maximum.

## Setup

1. Copy the notebooks and `gen_common.py` to `My Drive/Colab Notebooks/generative-studio/` (see [Updating](#updating)).
2. Open a notebook in Colab, click the key icon in the left sidebar, and add these secrets with notebook access turned on:

   | Secret | Needed for |
   |---|---|
   | `GEMINI_API_KEY` | Prompts in every notebook, and Gemini images |
   | `OPENAI_API_KEY` | OpenAI images |
   | `STABILITY_API_KEY` | `audio_ambient_api` |

3. Set a spending limit with each provider. Nothing in the notebooks caps API spend.
4. Run the cells from the top. For the `_comfyui` notebooks, pick a GPU under **Runtime > Change runtime type** first.

Steps 4 (candidates) and 5 (final) of `image_api` and step 4 of `audio_ambient_api` are paid calls. Finals are only made after you choose a candidate, so **Run all** never makes one. When you finish with a GPU notebook, use its last step to disconnect: an idle runtime keeps using compute units.

## Output

```
My Drive/Media/generative-studio/
├── image/, audio/
│   ├── {work name}/            finals only
│   ├── _candidates/{run_id}/   the 4 candidates of each run
│   └── _log/
│       ├── {run_id}.json       prompt, model, settings, seed and files of a run
│       └── {notebook}.csv      one row per file, for browsing and search
└── video/{work name}/          60-minute videos with sound
```

The History step shows recent runs. Any run can be finalized later by its `RUN_ID`: images in the notebook that made them, with the same provider as the candidate; sounds in either audio notebook.

## Updating

This repository holds the originals; the files on Drive are copies. Edit here, run the tests, then copy:

```bash
pytest notebooks   # needs pytest, requests, pillow, numpy and ffmpeg; calls no real API
cp notebooks/*.ipynb notebooks/gen_common.py "<Google Drive>/Colab Notebooks/generative-studio/"
```

Copying overwrites edits made in Colab. Clear all outputs before committing a notebook.

## Author

[Asami.K](https://asami.tokyo/)

If you find this helpful, consider supporting the work:

[![BuyMeACoffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-ffdd00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/asamiile)
