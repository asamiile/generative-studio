# Overview

Colab notebooks that generate photorealistic images and save them to Google Drive. They replaced a local web app (Next.js, FastAPI, SQLite, Docker) to remove its UI and the upkeep of its dependencies, and to run ComfyUI on a GPU. The app's last release is v0.3.1.

## Structure

```
notebooks/
├── gen_common.py         secrets, retries, run records, display, prompt expansion, ComfyUI
├── image_api.ipynb       CPU runtime: Gemini / OpenAI
├── image_comfyui.ipynb   GPU runtime: SDXL on headless ComfyUI
└── tests/                runs the notebooks' cells against fake Colab and HTTP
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

Stability AI is not offered: it [retired every image API](https://docs.stability.ai/release-notes) on 2026-12-10 and now serves audio only.

Gemini is called through `generateContent`. Google calls that API legacy but supported; the Interactions API is its successor.

ComfyUI is pinned to a release tag and keeps Colab's preinstalled torch, which matches the runtime's CUDA driver. The checkpoint is downloaded into each new runtime from a pinned revision and verified by SHA-256.

### Verification status (2026-12-31)

- Workflows were accepted by a real ComfyUI v0.50.0, and upload, image scaling, output download and error reporting worked against it.
- On Colab, `image_api` produced Gemini candidates, a Gemini final and OpenAI candidates. `image_comfyui` produced candidates and a final on an L4. An OpenAI final has not been run there yet.

## Planned: audio_ambient.ipynb

Ambient sound from a text prompt or a video, looped to the video's length and muxed into an MP4. Decisions so far:

- Gemini describes the video; Stable Audio 3 generates from that description through ComfyUI's native support.
- The 4 candidates are full length, and the chosen one becomes the final without regeneration.
- Start from the [prompts below](#audio-prompts), carried over from the web app.
- To loop, generate about 2 seconds extra and crossfade that tail into the head. The web app instead ended the clip on the end of the faded-in head, so playback jumped when it wrapped.
- Keep a WAV as the loop master, since AAC padding can leave a gap.

### Audio prompts

Written for Stable Audio Open, so check them against Stable Audio 3. Nature and music are separate because a single prompt turned "flowing river" into a piano-and-strings piece. The nature negative prompt also excludes music, which otherwise leaked in fairly often.

#### Nature

Prompt expansion:

```text
You rewrite a user's short idea into ONE concise English prompt for a text-to-audio model (Stable Audio Open), describing a natural / environmental sound.
Rules:
- Output ONLY the prompt text. No preamble, no quotes, no markdown. Keep it to 1-2 sentences (~60 words max).
- Describe a field-recording style environmental ambience: name the concrete real-world sound sources (e.g. river water, rain, wind, waves, fire crackling, birds, city traffic, cafe chatter, machinery).
- Do NOT add musical instruments, melody, rhythm, or a musical composition -- this is a natural soundscape, not music.
- Never include vocals, singing, speech, lyrics, or narration.
- The sound must stay steady and consistent so it can loop seamlessly: no intro or outro, no build-up, no climax.
- A little production detail is fine (stereo width, distance, room/reverb) but keep it brief.
```

Negative prompt:

```text
music, melody, instruments, synthesizer, drum, bass, piano, orchestral, vocals, singing, speech, spoken word, lyrics, rap, choir, low quality, distortion, clipping, harsh noise, hiss, abrupt cut
```

#### Music

Prompt expansion:

```text
You rewrite a user's short idea into ONE concise English prompt for a text-to-audio model (Stable Audio Open), describing ambient instrumental music.
Rules:
- Output ONLY the prompt text. No preamble, no quotes, no markdown. Keep it to 1-2 sentences (~60 words max).
- Describe ambient / textural instrumental music: name instrumentation, mood, tempo feel, and the sense of space (reverb, room).
- Never include vocals, singing, speech, lyrics, or narration.
- The sound must stay steady and consistent so it can loop seamlessly: no intro or outro, no build-up, no climax.
```

Negative prompt:

```text
vocals, singing, speech, spoken word, lyrics, rap, choir, low quality, distortion, clipping, harsh noise, hiss, abrupt cut
```
