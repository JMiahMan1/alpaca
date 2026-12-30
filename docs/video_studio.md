# Video Studio

This document covers the Video Studio feature and its integration with the Alpaca stack.
See [AGENTS.md](../AGENTS.md) for the quick reference.

## Video Studio Overview

Video Studio adds AI-powered video generation to Alpaca, supporting:

- **Text-to-video**: Generate motion from a text prompt
- **Reference-image motion**: Animate a subject's body, pose, and facial expression using 1+ reference images
- **AI motion stitching**: Generate consecutive motion clips from ordered keyframes and concatenate them into one continuous video or animated GIF
- **Optional reference audio**: Sync sound with the generated video
- **Output format**: `video` or `gif`

All video generation goes through `sd-server` (`stable-diffusion.cpp`) via the Alpaca proxy's `/v1/videos/*` endpoints.

## API Endpoints

### `GET /v1/videos/models`

Lists available video generation models. Proxies to the Alpaca proxy's model listing or returns installed picture models that support video generation.

### `GET /v1/videos/capabilities`

Reports video generation capabilities supported by the running `sd-server` build. Includes:

- Supported codecs (h264, vp8, vp9, av1)
- Output formats (`video`, `gif`)
- Maximum frames, FPS, and resolution
- Samplers and schedulers
- Guidance support
- Reference image and keyframe stitching support
- Audio VAE, audio encoder, and embeddings-connectors support

### `POST /v1/videos/generations`

Generates video or GIF. Request body (OpenAI-shaped):

| Field | Description |
|---|---|
| `model` | Picture model name |
| `prompt` | Text prompt describing motion/subject |
| `ref_images` | Array of reference image base64 data URLs or file paths |
| `init_image` | Optional first frame / base frame for motion stitching |
| `end_image` | Optional last frame / end frame for motion stitching |
| `keyframes` | Ordered list of keyframe image references (for AI motion stitch) |
| `ref_audios` | Optional array of reference audio base64 data |
| `output_format` | `"video"` or `"gif"` (default: `"video"`) |
| `frames` | Number of frames |
| `fps` | Frames per second |
| `size` | `"WIDTHxHEIGHT"` |
| `seed` | Random seed |
| `temporal_tiling` | Temporal tiling factor |
| `lora` | Optional installed add-on list, `"name:0.8, other"`. See LoRAs below |

**LoRAs** (`image_loras.py`): only installed names are accepted, at most four at once, each with a
strength from -2 to 2. A video request forwards them to the engine as `lora` entries of
`{path, multiplier}` under `/router-models/companions/lora`, and every stitch segment and retry
carries the same list, so the whole clip is drawn with them.

The sidecar JSON decides what a LoRA may do:

- Only a LoRA whose notes declare `"video": true` may be used here. Any other name is refused with
  a 400 before any model is loaded or GPU claimed. Picture-only LoRAs keep working on the image
  routes exactly as before.
- A LoRA that also declares `"beloved_only": true` needs the request to be marked Beloved-origin
  with the trusted header `X-Beloved-Request: 1` (or `true`, case-insensitive). Without it the
  request is refused with a 403; a boolean inside the JSON body is not trusted for this gate.
- Image-only defaults in a video LoRA's notes (steps, `cfg_scale`) are not applied to video
  sampling. Prompt `words` the LoRA brings along are kept.

**Motion stitching flow** (keyframes provided):

1. For each adjacent pair `(keyframes[i], keyframes[i+1])`, generate a motion clip using `init_image -> end_image` (or the keyframe pair themselves), with optional `ref_images` for identity consistency.
2. Concatenate all clips into one continuous video, dropping duplicate boundary frames so there are no slideshow cuts or camera fades.
3. If `output_format` is `"gif"`, encode the concatenated frames as an animated GIF.

**Text-to-video flow** (no keyframes, may have `ref_images`):

1. Generate motion from the prompt with optional `ref_images`.
2. If `init_image`/`end_image` are provided, use them as start/end frames.
3. Optionally combine with `ref_audios` for synchronized audio.
4. Encode per `output_format`.

## Web API Endpoints

### `GET /api/video/models`

Lists available video generation models via the proxy.

### `GET /api/video/capabilities`

Reports video generation capabilities from the proxy.

### `POST /api/video/generate`

Generates video or GIF. The Flask bridge forwards one JSON body to the proxy (`/v1/videos/generations`); it does not accept multipart form data. Image and audio inputs are passed as base64 data-URL strings (the same shape the UI produces from local files).

JSON fields:

- `model` - picture model name
- `prompt` - text prompt
- `output_format` - `"video"` or `"gif"`
- `ref_images` - array of reference image strings (base64 data URLs)
- `init_image` - optional first frame (base64 data URL string)
- `end_image` - optional last frame (base64 data URL string)
- `keyframes` - ordered keyframe image strings (base64 data URLs) for motion stitch
- `ref_audios` - array of reference audio strings (base64 data URLs)
- `frames` - number of frames
- `fps` - frames per second
- `size` - resolution `WIDTHxHEIGHT`
- `seed` - random seed
- `temporal_tiling` - temporal tiling factor

## Profile Configuration (sd-entrypoint.sh)

Video models can include these profile fields in their `.profile.json`:

| Field | Description |
|---|---|
| `audio_vae_path` | Path to audio VAE companion file |
| `audio_encoder` | Audio encoder name (e.g., `"musegen"`) |
| `embeddings_connectors` | Embeddings connectors name (e.g., `"qwen2_vl"`) |
| `threads` | CPU thread count |

These flags are passed to `sd-server` as `--audio-vae`, `--audio-encoder`, and `--embeddings-connectors` respectively.

Keeping both GPUs used together by default is the behavior: never pin AI services to a single GPU.

## UI: Video Studio Tab

The Video Studio tab appears in the dashboard alongside Image Studio, Audio Studio, and Podcast Studio. It includes:

- **Mode selector**: AI Video / Reference Images vs AI Motion Stitch from ordered keyframes
- **Video vs GIF output toggle**
- **Motion/expression prompt input**: Describe the subject's body movement, pose, and facial expression changes
- **Multi-file Reference/Keyframe Images uploader**: With reorder, thumbnail previews, and remove
- **Frames/fps/resolution/seed controls**: Live preview updates
- **Reference audio toggle**: Add reference audio for synchronized sound
- **Live progress state**: Generation progress bar
- **Inline video controls** or GIF preview
- **Download** button
- **Saved clips gallery**

## Design Details

- One clear focus per screen: the main generation controls stand out; preview and options are quieter
- Text lines up, spacing is even, nothing is cut off, overlaps, or shines through
- Dialogs and sheets lie above everything, are opaque enough to read, and scroll inside themselves
- A choice looks like a choice: visible edge, and clear selected, hover, focus, pressed and disabled states
- Touch targets of 44px, text contrast of 4.5:1, full keyboard use with visible focus
- No motion for people who asked for less (reduced-motion preference respected)
- Loading, empty, error and saved states are designed in plain words that say what to do next
- Show people names and words they know, never ids, code words or raw errors

## Example: AI Motion Stitching

1. Upload 3 reference images showing the same subject from slightly different angles
2. Upload 2 keyframes in order (start and end poses)
3. Check "AI motion stitching" mode
4. Describe the motion: "nod head, smile, blink"
5. Select output format: `video` or `gif`
6. Click **Generate Video/GIF**

The system will generate consecutive motion clips for each adjacent keyframe pair and concatenate them into one continuous video or animated GIF, with duplicate boundary frames dropped.

## Example: Text-to-Video with Reference Audio

1. Upload a reference audio file (e.g., a spoken phrase or music sting)
2. Enter a prompt: "person speaking, lip-sync to audio"
3. Enable "Add reference audio"
4. Select output format: `video`
5. Click **Generate Video/GIF**

The system will generate motion from the prompt, sync the reference audio, and produce a video with synchronized sound.
