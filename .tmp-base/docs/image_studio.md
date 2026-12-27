# Image Studio and stable-diffusion.cpp

This document covers the Image Studio and sd-server integration. See [AGENTS.md](../AGENTS.md) for the quick reference.

## Image Studio / stable-diffusion.cpp

- sd-server's OpenAI-compatible routes read only `prompt`, `n`, `size`, `output_format` and `output_compression`. **Every quality control - steps, CFG, seed, sampler, scheduler, negative prompt, denoise strength, diffusion cache, highres fix - reaches the sampler only inside an `<sd_cpp_extra_args>` JSON block embedded in the prompt**, which the server parses and strips before generating. Sent as plain fields they are silently ignored: the request succeeds and the settings do nothing.
- The proxy translates the OpenAI-shaped fields into that block: `extract_sd_native_params()` maps them to the native schema (`sample_params.sample_steps`, `sample_params.guidance.txt_cfg`, `hires.*`, ...) and `apply_sd_native_params()` merges them into the prompt. A block the caller already embedded wins on conflicts. `_flatten_sd_native_params()` is the fallback for an sd-server too old to parse the block, chosen by probing `GET /sdcpp/v1/capabilities` (`get_sd_capabilities()`, cached 60s).
- `GET /v1/images/capabilities` (proxy) / `/api/sd/capabilities` (web) expose the engine's samplers, schedulers, upscalers, LoRAs and defaults. The Image Studio's advanced drawer is filled from it, so it only offers options the running build has.
- The studio rolls a concrete seed when the field is `-1` (the engine never reports which random seed it used), shows it on each result card with **Reuse**, keeps previous renders in the gallery instead of wiping it, and offers **Refine** to send a result straight back into the Photo Editor.

### How pictures are drawn on two cards

- The card with the newest design computes. Its neighbour holds the model's layers, the text encoder and the
  final step. An older card (Pascal) must not compute the picture itself: the result is blank.
- The server always gets `--diffusion-fa` (flash attention). Without it one step of an edit needs almost all
  of an 8 GB card and every edit fails.
- A finished picture model stays loaded for 60 seconds, so the next picture starts at once. After that, waiting
  language requests get the cards back. A picture that arrives while a language model is loading waits for the
  load instead of failing.

### Settings per model

A model's `.profile.json` next to `models.ini` holds its own `extra_args` and `image_defaults`:

| Model | `extra_args` | `image_defaults` |
|---|---|---|
| Qwen-Image-Edit Rapid AIO | `--llm_vision <mmproj>` | 6 steps, cfg 1 |
| Qwen-Image-Edit 2511 | `--llm_vision <mmproj> --model-args qwen_image_zero_cond_t=true` | 20 steps, cfg 2.5 |
| FLUX.3 Image Klein | `--vae-tiling` | 16 steps, cfg 1 |

FLUX.3 Image Klein (`flux3-image-klein:q8_0`) needs `"vae": "flux2-vae.safetensors"` and
`"llm": "Qwen3VL-4B-Instruct-Q8_0.gguf"` in its profile, both in `companions/`. At 1216x832 it draws in about
37 seconds where Qwen-Image 2.1 needs about 100, and with cleaner lettering. Set `DEFAULT_IMAGE_MODEL` to it.

`"reads_photos": <number>` in a profile says that the model reads up to that many photos, so it is offered for
edits; `0` says that it reads none. Without it the name decides (`-edit-`).

`qwen_image_zero_cond_t` belongs to 2511 only. On the Rapid model it draws dark outlines around everything and
instructions about light are ignored.

An edit with the size `auto` keeps the shape and the framing of the photo.

A request that names no model gets `DEFAULT_IMAGE_MODEL` when that is set and installed, otherwise a few-step
model, otherwise any picture model there is; an edit gets one that reads the photo.

### Animations and text

`POST /api/image/animate` takes form files or JSON with `artifact_b64` (one picture or a list).
`POST /api/images/text_compose` writes text into a band of a picture (`band` is `y0:y1` in pixels). The text is
as large as the band allows and is broken into lines when needed; `erase=0` keeps the picture behind it.
- An edit with an instruction model (`-edit-` in its name) starts from an empty picture and
  only reads the photo. The engine itself starts from the photo at strength 0.75, which kept
  the old light and faces whatever was asked. A `strength` in the request is respected and
  suits light retouching; the page sends one only when "Automatic" is switched off.
- Swapping a face (`preset=edit.face`, first the photo to edit, then the photo with the
  face) is drawn anew when a LoRA with `"change": "edit.face"` in its notes and a model it fits
  are installed; that model is then used whichever one is chosen, and the answer names it.
  `face_swap.py` cuts both heads out as the same square, the new face as large as the old one and
  in the same spot, without its hair. The engine draws only inside a mask of the old face's skin
  (with ears and neck), so hair, clothes and background cannot change, and only that square is
  drawn, so a face in a large photo stays sharp. Without a mask the model mixed the two photos up:
  two heads stacked, or the wrong photo kept. In the photo it reads, the new
  face already lies roughly over the old one: with the old face in it the model now and then kept that
  one, and from a blurred one it guessed the same person again. A wish in the prompt is added; words
  about which photo is which are not, because the LoRA has them the other way round.
  A LoRA for this: `bfs_face_v1_qwen_image_edit` from `Alissonerdx/BFS-Best-Face-Swap` on
  Hugging Face, with an 8-step LoRA in its `with`.
- Without such a LoRA the face is pasted: `face_swap.py` turns and sizes the new face so that the
  eyes match, the model blends the edge, and the person's own face goes back inside it. This looks
  pasted when the two faces differ much in light, skin or shape. In both ways the faces must be seen
  from the front, otherwise the answer says which photo has none. The face finder is YuNet (MIT,
  `assets/`, from the OpenCV model zoo).
- Never put a picture into `<sd_cpp_extra_args>`: the engine searches the prompt with a regex and
  crashes on long ones. `/sdapi/v1/img2img` takes the base picture, a mask, more pictures and LoRAs.
- Prompts may say `<image1>`, "image 1" or "photo 1"; the model gets "Picture 1", the name
  it was trained with.
- A picture keeps its turn from the model check to the finished file, so a request for
  another model waits instead of restarting the server under it.
- A QR code goes to an empty corner of the flyer (`qr_position: auto`, the default). When
  every corner holds something the flyer gets a strip underneath in its own colour.

## LoRAs (`image_loras.py`)

A LoRA is a small file that teaches a picture model one more thing. They lie in
`.alpaca-router/companions/lora/` as `<name>.safetensors`; `<name>.json` beside it says what people
and programs need to know: `label`, `about`, `models` (parts of the names of the models it fits),
`strength`, `words` (what the prompt must begin with), `with` (others that come along) and
`image_defaults` (such as `steps`).

- In the Image Studio: "Add-ons (LoRA)" in the create, change-one-thing and edit panels. Only those
  that fit the chosen model are shown. "Add one from Hugging Face" downloads another.
- `GET /v1/images/loras?model=...` lists them, `POST /v1/images/loras` with `link` downloads one
  (web: `/api/sd/loras`). The file is checked before it is kept.
- Requests to `/v1/images/generations` and `/v1/images/edits` take `lora`: `"name:0.8, other"` or
  `[{"name": "...", "strength": 0.8}]`, at most four. `"none"` switches a model's own ones off.
- `image_loras` in a model's profile lists the ones it always draws with.
- The picture engine wants the full path as its container sees it; a bare name is refused.

## Example

A real flyer drawn by the studio, saved as [screenshots/studio-flyer-example.jpg](screenshots/studio-flyer-example.jpg):

![Church garden day flyer example](screenshots/studio-flyer-example.jpg)

The command, run from the job's folder:

```
bash /app/curator/curator-studio.sh picture --size 896x1152 --model "Qwen-Image-2.1-GGUF/qwen_image_2.1-Q4_K" "Flyer poster for a church garden day. At the top of the poster, large bold capital letters spelling exactly 'GARDEN DAY'. Below the title, a smaller line of text spelling exactly 'SATURDAY 9 AM'. Under the text, a rustic wooden table covered with fresh vegetables: orange carrots, red tomatoes, green lettuce heads, yellow corn and bell peppers. No people, no faces, no hands. Bright warm morning light, clean cheerful layout, simple flat illustration style with soft colors." .curator-reports/flyer-raw.png
```

The prompt names both lines of text in exact capitals; reading the result back gives
"GARDEN DAY" and "SATURDAY 9 AM" spelled exactly. The drawing took about 5 minutes
(297 seconds). The saved file was resized to 700x900 and kept below 200 KB.

## Stopping a picture

A picture is made only as long as somebody waits for it. When the caller closes the connection, or the
page's **Stop** button is pressed, or the page is closed, the request leaves the line. A drawing that has
begun is stopped the same way as when somebody speaks to the house: the picture model leaves the cards.
Loading a model is never broken off halfway. The same holds for songs.

A program that closes its connection needs nothing else. One behind another server can send
`X-Stop-Name: <name>` with its request and stop it with `POST /admin/stop/<name>`; the request then answers
with status 499.
