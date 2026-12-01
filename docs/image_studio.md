# Image Studio and stable-diffusion.cpp

This document covers the Image Studio and sd-server integration. See [AGENTS.md](../AGENTS.md) for the quick reference.

## Image Studio / stable-diffusion.cpp

- sd-server's OpenAI-compatible routes read only `prompt`, `n`, `size`, `output_format` and `output_compression`. **Every quality control - steps, CFG, seed, sampler, scheduler, negative prompt, denoise strength, diffusion cache, highres fix - reaches the sampler only inside an `<sd_cpp_extra_args>` JSON block embedded in the prompt**, which the server parses and strips before generating. Sent as plain fields they are silently ignored: the request succeeds and the settings do nothing.
- The proxy translates the OpenAI-shaped fields into that block: `extract_sd_native_params()` maps them to the native schema (`sample_params.sample_steps`, `sample_params.guidance.txt_cfg`, `hires.*`, ...) and `apply_sd_native_params()` merges them into the prompt. A block the caller already embedded wins on conflicts. `_flatten_sd_native_params()` is the fallback for an sd-server too old to parse the block, chosen by probing `GET /sdcpp/v1/capabilities` (`get_sd_capabilities()`, cached 60s).
- `GET /v1/images/capabilities` (proxy) / `/api/sd/capabilities` (web) expose the engine's samplers, schedulers, upscalers, LoRAs and defaults. The Image Studio's advanced drawer is filled from it, so it only offers options the running build has.
- The studio rolls a concrete seed when the field is `-1` (the engine never reports which random seed it used), shows it on each result card with **Reuse**, keeps previous renders in the gallery instead of wiping it, and offers **Refine** to send a result straight back into the Photo Editor.
