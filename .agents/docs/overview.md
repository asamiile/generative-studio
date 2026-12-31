# Overview

Colab notebooks that generate photorealistic images, and ambient sound for landscape videos, and save them to Google Drive. They replaced a local web app (Next.js, FastAPI, SQLite, Docker) to remove its UI and the upkeep of its dependencies, and to run ComfyUI on a GPU. The app's last release is v0.3.1.

## Structure

```
notebooks/
├── gen_common.py                secrets, retries, run records, display, prompt expansion, sound and video, ComfyUI
├── image_api.ipynb              CPU runtime: Gemini / OpenAI
├── image_comfyui.ipynb          GPU runtime: SDXL on headless ComfyUI
├── audio_ambient_api.ipynb      CPU runtime: Stability AI
├── audio_ambient_comfyui.ipynb  GPU runtime: Stable Audio 3 on headless ComfyUI
└── tests/                       runs the notebooks' cells against fake Colab and HTTP
```

Notebooks are split by runtime, not by provider: an API-only notebook on a GPU runtime would waste compute units. Values that change often (model names, sizes, sampling) sit in each notebook's form fields.

## Drive

- Notebooks: `My Drive/Colab Notebooks/generative-studio/`
- Output: `My Drive/Media/generative-studio/{image,audio,video}/`

`{kind}/{work name}/` holds finals only, because its folder names are used as titles when images are submitted to Adobe Stock. Candidates and logs stay in `_candidates/` and `_log/`.

`_log/{run_id}.json` is the source of truth for a run. The CSV files are for browsing and are never read back; there is one per notebook because Drive does not merge concurrent appends.

## Image generation

| Provider | Candidates | Final |
|---|---|---|
| Gemini | `gemini-nano-banana-2.1`, 1K | same model or `gemini-3-pro-image`, 4K, 16:9 |
| OpenAI | `gpt-image-2`, 1024x1024 | same model through the edits endpoint, 2048x1152 |
| ComfyUI | Juggernaut XL Ragnarok, 1024x1024 | img2img at 2560x1440, center-cropped, denoise 0.35 |

Gemini costs about $0.25 for 4 candidates and one 4K final with Nano Banana 2.1 ($0.0336 per 1K image, $0.113 per 4K image, checked 2026-12-31), plus prompt expansion.

Stability AI is not offered: it [retired every image API](https://docs.stability.ai/release-notes) on 2026-12-10 and now serves audio only (used by `audio_ambient_api`).

Gemini is called through `generateContent`. Google calls that API legacy but supported; the Interactions API is its successor.

ComfyUI is pinned to a release tag and keeps Colab's preinstalled torch, which matches the runtime's CUDA driver. The checkpoint is downloaded into each new runtime from a pinned revision and verified by SHA-256.

### Verification status (2026-12-31)

- Workflows were accepted by a real ComfyUI v0.50.0, and upload, image scaling, output download and error reporting worked against it.
- On Colab, `image_api` produced Gemini candidates, a Gemini final and OpenAI candidates. `image_comfyui` produced candidates and a final on an L4. An OpenAI final has not been run there yet.

## Ambient sound for videos

Adds sound to silent landscape loops rendered in Unreal Engine and builds the 60-minute version in the same pass.

```
Unreal Engine -> loop video (175 s, silent) -> audio_* -> seamless sound (WAV) + 60-minute video (MP4)
```

| Notebook | Runtime | Candidates | Cost |
|---|---|---|---|
| `audio_ambient_comfyui` | GPU | Stable Audio 3 Medium on ComfyUI | compute units |
| `audio_ambient_api` | CPU | Stable Audio 3.0 API | $0.08 per candidate whatever its length, $0.32 for 4 (checked 2026-12-31) |

| Step | What it does | Go back here to |
|---|---|---|
| 3. Video or image, and prompt | Gemini looks at a small copy of the loop, or at a still image, and writes the prompt | use another video or image |
| 4. Candidates | 4 sounds of up to 380 s, switched under the playing video or the image | change what is heard (`CHANGES` edits the current prompt) |
| 5. Adjust | Joins the chosen ones into a seamless cycle; volume, tone, quiet moments and joins, played with the picture. `VIDEO` gives a run made from an image its finished loop | change how it sounds, for free |
| 6. Export | Saves the WAV alone, or the WAV and the long video. `nothing` is the default, so that "Run all" exports nothing | - |

`VIDEO_OR_IMAGE` (step 3) and `VIDEO` (step 5) are any path in Drive, or a folder name in `My Drive/Media/UE/VideoEnvironment/`. The work name is the file name, or the folder name for `loop*` files, which are all called alike. A run stores the path, so either notebook can finish it from its `RUN_ID`.

### Decisions

- **An image can stand in for a video that is not finished**, so sound and picture can be made in parallel. It is an input of the same notebooks because only step 3 and the player differ. The video is attached in step 5, not at export, so that it is heard with the sound before 10-20 GB are written; the run then takes the work name of the video.
- **Sounds are judged with the picture before the export**, because exporting 10-20 GB to check a sound is slow. The preview is the first 60 s at 480p H.264: browsers may not play 4K HEVC, and everything is embedded in the cell output because Colab does not allow serving files.
- **Step 5 stores settings, not files.** They rebuild the same sound at export, so trying values does not fill the finals folder.
- **Quiet moments are made by volume, not by the prompt.** The prompt asks for a steady sound so that candidates can be joined, and the model does not keep to timings. Intervals vary by up to 40% with a fixed seed, so the export matches the preview, and each cycle begins and ends at full level so that it still wraps.
- **The input is the short loop, never the 60-minute file.** The long version is the loop repeated without re-encoding, so Colab reads 0.5-1 GB instead of 10-20 GB. Lengths round up to whole loops: 60 minutes of a 175 s loop becomes 61:15. Loops of 1-5 minutes are recommended; 2, 3, 4 or 5 give exactly 60.
- **The sound has its own cycle, independent of the picture.** One candidate repeats about every 6 minutes, two about every 12. Natural sound is not synchronized with the waves on screen anyway.
- **Chosen candidates are joined, never regenerated**, because a new generation would sound different. This differs from the image notebooks.
- **Equal-power crossfades**, including from the end back to the start. The web app instead ended the clip on the end of the faded-in head, so playback jumped when it wrapped. A few seconds are trimmed first because the model tends to fade its edges.
- **One constant gain per clip**, all to the same loudness and lowered together if a peak would clip. Measured with `ebur128`, which gives the same values as `loudnorm` about six times faster. Dynamic normalization would pump and expose the joins.
- **The WAV is repeated and encoded to AAC once.** Looping AAC files leaves a gap at each join.
- **The long video is built on the runtime's disk, then copied to Drive.** The copy only reaches Drive in the background, so the last step waits for it. If Drive is no longer mounted it refuses to disconnect: Colab's `flush_and_unmount()` then reports success without uploading, which lost a 20 GB video after an earlier wait had apparently been stopped.
- **The Gemini copy decodes keyframes only**, 640 px wide at 1 fps. Gemini samples 1 fps, and decoding all of a 4K loop is slow.
- **At CFG 1 negative prompts do nothing**, so the nature prompt has to keep music out by itself, through `TrackType: SFX` and by not mentioning music. Nature and music have separate system prompts because a single one turned "flowing river" into a piano-and-strings piece.
- **CFG below 1 reverses the negative prompt**: the sampler then mixes in the sounds it names. With `CFG` 0.5 and birds as the negative prompt, `forest01` kept its birds.
- **Unwanted sounds are left out of the prompt, not negated.** Asking for fewer birds used to put "sparse, faint distant bird chirps" into a prompt that had none, and the model adds what is named.
- **The ComfyUI workflow** follows the official template: `KSampler` with 8 steps, CFG 1, `lcm`, `simple`. The model comes from `Comfy-Org/stable-audio-3`, which needs no Hugging Face login.

If music still leaks in, raise CFG in `audio_ambient_comfyui` and set this negative prompt (for music mode, start from `vocals`):

```text
music, melody, instruments, synthesizer, drum, bass, piano, orchestral, vocals, singing, speech, spoken word, lyrics, rap, choir, low quality, distortion, clipping, harsh noise, hiss, abrupt cut
```

Commercial use of the open weights requires registering with [Stability AI](https://stability.ai/community-license), free below US$1M annual revenue.

### Verification status (2026-12-31)

- On Colab, before the preview was added: `audio_ambient_comfyui` generated 380 s candidates on a T4 in about 70 s each, `audio_ambient_api` generated candidates, and both exported a 61-minute 4K video to Drive (10 GB for `beach01`, 20 GB for `forest01`).
- On a Mac, with the real `forest01` loop and its generated candidates: the preview, switching candidates, joining and adjusting, played in a browser.
- Image input: only the automated tests, with a fake Gemini. How well a prompt written from a still image fits has not been judged yet.
- Not checked yet: the preview and step 5 on Colab, including how long the preview takes to make on its slower CPU.
