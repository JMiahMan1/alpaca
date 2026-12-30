# Audio, Voice, and Podcast Studio

This document covers Audio Studio, Podcast Studio, Piper voices, OpenVoice cloning, speaker identification, and seamless audio loops. See [AGENTS.md](../AGENTS.md) for the quick reference. For Image Studio / stable-diffusion.cpp, see [Image Studio](image_studio.md).

## Audio Studio (`#view-audio` tab, `/api/audio/*` bridge routes in `web/app.py`)

The dashboard's speech and music panel. Each half pairs a lifelike engine with a fast fallback, and the bridge routes forward to the audio-server (and, for the two lifelike engines, to the proxy).

- **Speech: Breeze TTS 2 or Kokoro-82M.** The engine picker defaults to Breeze TTS 2 when the stack can serve it and to Kokoro when it cannot. A Breeze voice is a natural-language `how` description or a saved voice reference (`ref_b64` + `ref_text`, or a `profile_id` resolved against the saved profiles); a line can be directed inline with `(laugh)`, `(sigh)`, `(whisper)`. Kokoro keeps its voice, speed and OpenVoice clone controls, shown only for the Kokoro engine.
  - `POST /api/audio/talk` takes either one `{text, how | ref_b64 + ref_text | profile_id, speaker?}` line or a whole `{speakers, lines}` conversation, and forwards it to the proxy's `/v1/audio/talk`. One line comes back in the player shape (`{audio_b64, mime, meta}`); a conversation comes back as the engine's own `{lines, voices, details}`.
- **Music: ACE-Step 1.5 or MusicGen.** The engine picker defaults to ACE-Step when the song engine is set up (`music.sings`) and to MusicGen when it is not. ACE-Step writes a whole song (up to 240 s) from `caption`, `lyrics` (left out is instrumental, `"auto"` lets the engine write the words), `bpm`, `key` and `seed`; MusicGen stays a clip of 30 s or less that cannot sing.
  - `POST /api/audio/song` forwards a song to the proxy's `/v1/audio/music` and answers `{audio_b64, mime, meta}` with the engine's details (seed, duration, key, bpm, cards) decoded from the `X-Song` header.
  - **Stems** (`{task_type: "separate", source_b64, track}` on the same route) take vocals, drums, bass or instruments (the song without its voice) out of a finished song; the proxy sends that to the audio-server's `/song`, which separates it with demucs on the cards.
- **Both lifelike engines go through the proxy**, which clears both GPU cards of language models first and gives the job the same turn as a picture, so neither engine is pinned to one card and they run alongside whatever is already resident.
- `GET /api/audio/status` passes the audio-server health through (Kokoro `tts`, MusicGen `music`, VRAM) and adds a `breeze` section (`online`, `via`, `max_lines`, `max_chars`); `online` is true only when the health body is real and a proxy is reachable. ACE-Step availability is the audio-server's own `music.sings` flag.
- Sheet music (`POST /api/audio/music/sheets`) and the mixing desk (`POST /api/audio/music/mix`) bridge unchanged; see the Music section below.

## Podcast Studio (`#view-podcast` tab, `web/podcast_mixer.py` + 4 `/api/podcast/*` routes)

**Thesis: stop asking a song generator to do a bed's job.** A podcast bed is a narrow job (sustained harmony, gentle pulse, nothing competing with speech) = textbook procedural synthesis. MusicGen is a *song* generator: a 30 s training window, 32 kHz output, CC-BY-NC, sharing the 8 GB card with llama-server and sd-server. Ten minutes of bed is the one thing it does worst.

1. **Bed = PROCEDURAL SYNTHESIS** at **24000 Hz to match Kokoro**, so nothing resamples. Five presets; three detuned partials per chord tone (+-4 cents = shimmer, not wobble), an optional pitch-swept pulse, a one-pole lowpass, a 0.07 Hz tremolo, deterministic in `seed`.
2. **Theme sting = MusicGen at native <=30 s** (where a generative model earns its keep). Only the ~10 s tail needs a 32k->24k linear resample.
3. **The encode must not peak-normalise.** `audio_server._wav_bytes` does, which would re-boost the quiet bed over the speech - which is why the mixer has its own encoder.

- Routes: `GET /api/podcast/status`, `GET /api/podcast/voices`, `POST /api/podcast/draft` (the proxy writes the script), `POST /api/podcast/render` (the mixer).
- **The mixer lives in `web/`, not `audio_server.py`**, because `web/` is bind-mounted read-only (an idle-safe restart is enough) whereas `audio_server.py` is COPYed into a 2 GB pytorch image. `Dockerfile.web` has no ffmpeg and does not need one: decode/loop/crossfade/duck/resample/sum are all numpy-vectorizable, and `wave` is stdlib.
- `mix_podcast` warns on a **cross-gender clone** - OpenVoice transfers timbre badly across gender, so the roster carries `source_gender` and the panel labels such an option rather than silently offering it.
- **The MusicGen 1500-token clamp is silent.** `max_new_tokens = min(duration_s*50, 1500)`, so a 180 s request returns 200 with 30 s of audio. The only tell is `meta.duration_s < meta.requested_duration_s`; the render route warns when it sees that.

### Breeze TTS 2 voice controls in the Podcast Studio

- Every curated host carries a default `how` description (the natural-language voice preset Breeze TTS 2 turns into a lifelike voice) plus its Kokoro fallback voice, so the pair always has both a described voice and a quick one.
- `GET /api/podcast/voices` returns the roster with each host's Kokoro `voice`, Breeze `how`, optional `breeze_ref`/`breeze_ref_text`, and the saved voice profiles.
- `GET /api/podcast/status` reports `breeze` (online, `via`, `max_lines`, `max_chars`) alongside the audio and proxy state; `online` is true only when the audio-server health body is real and the proxy is reachable, because the talk call goes through the proxy.
- `POST /api/podcast/render` takes `tts_engine`: `"breeze"` (the default when the stack can serve it) sends one order to the proxy `/v1/audio/talk`, with one line per chunk (Breeze caps a line at 900 characters and an order at 200 lines), and then mixes the returned WAVs with the bed/sting; `"kokoro"` keeps one request per turn to the audio server.
- Per-host edits ride along: `voice_hows` (`host_how_<pair>_<slot>` -> a Breeze description), `voice_refs` (`host_ref_<pair>_<slot>` -> `{"ref_b64", "ref_text"}`, or `{"profile_id": ...}` resolved against the saved voice profiles), and `voice_overrides` (`host_voice_<pair>_<slot>` -> a Kokoro voice).
- The panel has an engine selector: Breeze TTS 2 when it is available, Kokoro (fast fallback) otherwise. When Breeze is selected, each host row shows the editable description and the optional saved voice reference; when Kokoro is selected, the Kokoro voice and OpenVoice clone dropdowns stay.

## Piper voices (`POST /api/tts` with `voice: "piper:<name>"`)

- So Jarvis can send every voice it uses here, the audio server also speaks Piper (`piper-tts==1.8.0`, pinned in `Dockerfile.audio`, onnxruntime on the CPU; it never touches the GPU, Kokoro or `_lock`).
- Voice files are `<name>.onnx` + `<name>.onnx.json` in `PIPER_VOICES_DIR` (container `/data/voices/piper`, bind-mounted read-only from `${PIPER_VOICES_HOST_DIR:-./data/piper-voices}`). A `.onnx` without its `.json` is not listed. Each voice loads once and stays cached.
- Same response shape as Kokoro (`meta.engine = "piper"`, `meta.voice = "piper:<name>"`); the WAV is at the voice's own rate (22050 Hz for medium voices), never resampled. `speed` maps to `length_scale`.
- Text goes through `tts_text` like Kokoro (scripture, dates, lexicon replacements); misaki IPA links `[word](/ipa/)` are reduced to the word, since Piper would read them aloud.
- A blend containing a piper voice, or any `clone*` parameter with one, is a 400. An unknown name is a 400 listing the voices that exist. A missing package or directory is a 503; Kokoro is unaffected.
- `/health` lists them under `piper.voices`, not `tts.voices`: that list feeds the podcast mixer, which works at Kokoro's 24 kHz.

## Base-voice pairing (`voice_clone.py` -> `POST /api/tts`, `PATCH /api/voices/{pid}`)

- **The base voice is a pitch decision, and every wrong one is audible.** `correct_pitch` runs a phase vocoder over the *whole* render to slide it onto the profile's `median_f0_hz`. A base voice 2.6 semitones off means the entire narration is sung through a vocoder, which is a worse artefact than the timbre the vocoder was there to fix. So with a clone in play and no `voice` in the request, the server picks the Kokoro voice that needs the least correction (`pair_base_voice`), not a hardcoded default that happens to be wrong for most speakers.
- **"Free" is a hard band, not a ranking preference.** `PAIRING_MAX_SEMITONES = 0.5` - the same quarter-tone `correct_pitch` refuses to act on. Any voice inside it outranks a closer one outside it, because inside means `correct_pitch` does not run at all. Ties break on |semitones|, and the sort is total so registry order can never change the answer.
- **Inside the free band, similarity decides.** A 15 s probe and a real narration disagree by more than the gaps between free candidates: on the enrolled profile `af_bella` probed at -0.03 st and `am_liam` at +0.16, but on narration `af_bella` needed -0.9 st of vocoder and `am_liam` none, and `am_liam` scored 0.930 similarity to `af_bella`'s 0.910. So the probe also records `clone_similarity` of its converted audio (cached with the F0; a cache without it is re-measured once), free voices rank by it, and pitch only orders voices that are not free or could not be compared. A voice outside the band never wins on similarity.
- **Delivery counts, not just timbre.** The converter keeps the base voice's pace and intonation. On the enrolled profile (3.93 words/s, 11.9 st range) `af_nicole` had the best timbre score (0.933) but read at 3.36 words/s with 4.8 st, slow and flat. So probes also store the base voice's `prosody` (words/s over speech only, pYIN 10-90% range in semitones), the speaker's is measured from their takes (`speaker_prosody`, cached as `prosody.json` in the profile), and free candidates rank on `delivery_mismatch`: timbre, pace and intonation, each in a just-noticeable unit, summed.
- **`clone_highband_hz` is a cleanliness/likeness trade, measured.** OpenVoice's decoder smears harmonics above ~2 kHz and leaves steady tones there (heard as a metallic "digital echo"; the 20-500 ms `echo_r` check does not see it). `band_blend` keeps the converted audio below the cutoff and the clean Kokoro source above it (complementary linear-phase FIRs, source aligned by cross-correlation). It removes the artefact, but similarity to the speaker fell from 0.93 to 0.64 (2.5 kHz) / 0.70 (3.5 kHz) against 0.49 for plain Kokoro: much of what the reference encoder hears as the speaker is in the band the decoder smears. Off by default.
- **The WavMark watermark is not the distortion.** Applied alone to clean speech its residual is 53 dB below the signal.
- **`checks: true` on `/api/tts` measures the result** (`narration_checks`): `echo_r` is the peak speech autocorrelation at 20-500 ms lags, and `steadiness_min` / `largest_shift_at_s` is the lowest timbre cosine between neighbouring 3 s windows, which is where a voice change shows.
- **`clone_unit: "paragraph"` converts a paragraph in one pass.** The default (`"chunk"`) converts each synthesized piece separately, which lets timbre move at every seam. Paragraph mode joins the paragraph's Kokoro speech (with its sentence pauses) and converts it once.
- **Gender is not a filter.** `pair_base_voice` measures every voice in the 28-voice registry, af_* and am_* together, and prefers the one that lands nearest the speaker *after* conversion. A wrong guess about gender is no reason to exclude a voice that lands where the speaker is.
- **The ranking is on converted pitch, which is not the same number as base pitch.** `converted_voice_f0` renders a short `_SOURCE_SCRIPT` in the candidate, runs it through `convert` at the request's `tau`, and measures the result - because the converter does not preserve the base voice's register, and by how much depends on the voice in a way that is **not monotonic in that voice's own pitch**. Measured on a real profile, `am_echo` speaks 9.1 Hz *above* its own 106.9 Hz base while `am_liam` speaks 20.6 Hz *below* its 125.5 Hz one, and `af_nicole` 49.5 Hz below its 151.2. Ranking on base pitch therefore picks the voice that then has to be vocoded by two semitones - worse than the hardcoded default the pairing was written to replace. This is the same audio `correct_pitch` measures afterwards, so the measurement is the one the correction is actually applied to.
- **The measurement is cached per voice *and* per profile, so the first pairing is slow.** `converted_voice_f0` stores `{"base_f0_hz", "converted_f0_hz"}` in `VOICES_DIR/_sources/{key}~{pid}.converted.f0` (`key` is the `source_se` scheme; `~pid` because the same voice converts differently for every speaker). Every pairing after the first is a file read. An unreadable cache is re-measured, an unwritable one is a warning, and neither is fatal. `PAIRING_PROBE_S = 15.0` bounds the probe, because a median F0 over fifteen seconds is as stable as one over thirty and pairing converts *every* candidate once.
- **Three overrides, in this order:** an explicit `voice` in the request wins outright (blends like `"af_heart,am_adam"` are still allowed and skip pairing); a profile's `pinned_base_voice` outranks the guess; nothing else does. Omitting `voice` is *not* a request for the default when a clone is in play, so an explicitly empty `voice` still 400s while the absent key does not.
- **The response says which was used.** `meta.clone.base_voice` is the voice actually rendered, `base_voice_source` is `"requested"` or `"paired"`, and `base_voice_pairing` is the full report with every candidate's `semitones_from_target` plus `base_f0_hz`, `converted_f0_hz` and `converter_offset_semitones`. A pairing that cannot be decided returns `base_voice: null` with a `reason` and the request falls back to `DEFAULT_BASE_VOICE` (`af_heart`) - the fallback is visible, never a surprise.
- **Pairing refuses to guess without a target.** No `median_f0_hz` on the profile means no ranking is possible, so `pair_base_voice` returns `base_voice: None` rather than a default.
- **`update_profile` validates every field before writing any of them.** Renaming a profile and pinning a base voice are one atomic `meta.json` swap (tmp + `os.replace`); half of one leaves a profile whose name and base voice disagree about when they were set, which makes a rollback ambiguous. A blend is refused as a pin: it has no pitch of its own.
- **Ranking by pitch deliberately disagrees with `identify`.** `/api/voices/identify` scores post-hoc timbre similarity and has better scores for worse-sounding voices; the pairing is chosen on the cost of fixing the voice instead.

## The converter's latent draw (`voice_clone.convert` -> `POST /api/tts` `clone_seed`)

- **OpenVoice's `PosteriorEncoder.forward` samples its latent, not its mean:** `z = m + torch.randn_like(m) * tau * exp(logs)`. `voice_conversion` is called **once per sentence** (`/api/tts` loops sentences -> `convert`), so with torch's global generator unseeded every sentence of one narration is re-timbred from a **different draw of the same distribution**. That is the sound of a narrator who cannot hold a voice.
- **`convert` forks the generator and seeds it**, so all sentences share one draw. The fork is what makes it safe: `/api/music` (MusicGen) draws from the same global generator in the same process, so seeding without forking would make this endpoint's internals other people's output. `seed=None` forks nothing and draws from the live generator - OpenVoice's own behaviour, kept as the escape hatch.
- **The report says whether it was pinned:** `meta.clone.seed` and `meta.clone.seeded`. A caller who hears instability needs to know whether the endpoint did it or they did.
- **A non-integral `clone_seed` is rejected, not truncated.** `int(1.5)` is 1: a typo answered with a confident wrong answer is worse than no answer.
- **How much this was worth, measured** (`seed_stability.py`, 4 renders of one 7-sentence paragraph, log-mel timbre vectors): mean cosine between sentences of a render **0.953**, the same sentence re-rendered **0.982**, across/within per-band sd ratio **0.43**. So the noise is real and reproducible, but it is roughly **10% of the within-render timbre spread**, not all of it. Fixing it makes narration deterministic and a little steadier. It is not a cure for "this clone sounds bad", and should not be sold as one.
- **Measured alongside, so the next person does not re-chase it** (librosa.yin, `pitch_diag.py`): a clone of this profile lands within **0.1 semitone** of the enrolled `median_f0_hz`, and a waveform autocorrelation over 20-500 ms finds **no reflection** (best lag r = 0.08-0.12, well under the band's own p99, and no better than plain Kokoro with no clone at all). "It sounds like there is an echo" is therefore not an echo in the narration: OpenVoice's decoder is a GAN vocoder and is characteristically a little ringy, and anything else is the music bed.

## Speaker identification (`voice_clone.py` -> `POST /api/voices/identify`, `/calibrate`)

- Built on the artifact the system **already has**: cosine similarity of OpenVoice's 256-d reference encoder against each profile's centroid. Zero new models, zero new VRAM.
- **The threshold is derived, not chosen.** `identity_threshold(spreads) = clamp(1.5 * max(spread), 0.05, 0.95)` - `max` over the **worst** profile, not the average, so a consistent majority cannot talk the floor down and then reject their own re-records.
- `create_profile` stores `takes.pt` alongside `se.pt` and records `intraspeaker_spread` (pairwise over takes, or **within the take's windows** when there is only one). Reporting 0.0 there would claim a certainty we do not have.
- `identify` scores the **best single window**, not the mean (half a minute contains breaths and doors), and returns the ranking **even when nothing matches** - an agent needs to say "closest is X". 404 means "no voices enrolled", 422 means "not enough speech".
- **The `openvoice` package ships no `verifier/` subpackage**, so there is no WavLM verifier available. `identify` is the seam where one would drop in: it takes audio and returns a ranking, and knows nothing about how the scores are made.

## Learning a voice from identified clips (`voice_clone.py` -> `POST /api/voices/learn`)

- Confidently identified interactions can feed a voice-clone profile instead of only a recognition embedding: `POST /api/voices/learn` takes `{consent, profile_id?, name?, clips: [{id?, audio_b64, mime: "audio/wav", transcript, duration_s?, source?}]}` and builds (profile_id omitted) or refreshes (profile_id given) a profile from the clips. At most 20 clips / ~120 s of speech.
- Every clip passes quality gates first (too short, silence, low speech ratio, low SNR, clipping, duplicates); unusable clips are rejected with a clear reason instead of failing the whole request.
- The build writes the same OpenVoice V2 layout as the read-aloud enrolment (`se.pt`, `takes.pt`, `recordings/NN.wav`, `meta.json`), so `/api/tts clone=<id>`, the voice listing and `delete_profile` work unchanged. The first usable clip also becomes the Breeze TTS 2 reference: `ref_b64` plus the exact `ref_text` in `meta.json`.
- An update keeps the existing profile's identity and consent metadata and only overwrites the clip-derived fields; the Breeze reference is re-derived from the new clips. Writes are atomic and a failed build leaves no visible profile behind.
- Not enough usable speech means `ready_for_clone: false` with warnings and no broken profile. Audio, base64 and transcripts are never logged, and nothing is uploaded anywhere.

## Raven / SharedLLM can drive all of it

`../SharedLLM` registers `sharedllm_podcast_render`, `sharedllm_speaker_identify` and `sharedllm_list_voices` (`tool_registry.py`), routed to `EXECUTION_SVC` (`/execute/podcast_render|identify|list_voices`) by `services/execution/handlers/podcast.py`, which calls the dashboard at `ALPACA_WEB_URL` (rendering - the mixer lives there) and the audio server at `ALPACA_AUDIO_URL` (identification - OpenVoice's reference encoder only exists in the container that has torch). `tests/test_sharedllm_contract.py` pins alpaca's copy of the tool vocabulary against SharedLLM's in **both** directions, so a tool added on either side without the other fails the build.

## Music: whole songs, also sung (`music_server.py`, `Dockerfile.music-server`)

- **Way of a request:** page or `POST /api/audio/music[/jobs]` -> `audio-server` (queue) -> proxy `/v1/audio/music` -> `music-server`.
  The proxy takes the same turn as for a picture: language models and the picture model leave the cards, their next
  requests wait instead of running out of memory.
- **Engine:** ACE-Step 1.5 (MIT) through acestep.cpp, pinned to one commit. One model composes (words, tempo, key, notes),
  a second one makes the sound. The composer runs on the card with the most memory, the sound on the next one; with one
  card both use it. The choice is made for every song from the cards that are there, nothing names a card.
- **Nothing stays on the cards:** both engine processes end with the song. An idle CUDA process holds memory that Qwen4 needs.
- **Models** in `MUSIC_MODELS_HOST_DIR` (default `data/music-models`), one of each kind, from
  `Serveurperso/ACE-Step-1.5-GGUF`: `acestep-5Hz-lm-4B-Q8_0`, `acestep-v15-xl-turbo-Q6_K`, `Qwen3-Embedding-0.6B-Q8_0`, `vae-BF16`.
- **Request:** `lyrics` left out is instrumental, `"auto"` lets the engine write the words, anything else is sung as given
  (`[Verse]`, `[Chorus]` lines mark the parts). Also `language`, `bpm`, `key`, `seed`. The engine writes at least 10 s;
  a shorter clip is the start of one with a fade.
- **Changing a song that exists** (`change` and `source_b64` in `POST /api/audio/music/jobs`): `style` (the same song in the
  style of `prompt`, `closeness` 0..1), `section` (`from_s`..`to_s` new, `lyrics` for the whole song), `longer` (`seconds`,
  `at: "start"` for in front), `add` (one more `track` to go with it), `separate` (only that `track`), `accompany` (a band
  around one voice). The last three need the full sound model, `acestep-v15-xl-base-Q6_K` in the same folder; the server
  names the model for every request, because the engine alone would take the first file it finds.
- **Chords and sheet music of any song** (`change: "sheets"` in the same place, `music_sheets.py`): give the `lyrics` as they
  are sung, a `title`, and `bpm` if it is known. The finished job has `files` (base64): `sheet.html` and `chords.html` to print,
  `song.musicxml` for MuseScore and other programs, `song.mid`, `song.chordpro`; `meta.report` holds key, tempo, bars and
  how well the notes fit the recording next to what chance would give. Everything is heard in the recording. The voice is
  taken out on the cards, the rest is one to two minutes of processor. Harmonies and the picking of a guitar are not
  written, and words can only be placed in English songs. Without `lyrics` the tune is written without words.
- **A podcast or a scene** (`talk: {speakers, lines}` in the same place, the shape of `/v1/audio/talk`): every line in its
  person's voice, silence around lines cut, everybody equally loud and a little apart. `meta.lines` says when each line is
  said. More in the same `talk`:
  - `takes` (1 to 5): every line is spoken so often. The best one is chosen by listening (`listening.py`): the most words
    that can be made out, then the voice most like its sample. `words`, `heard`, `missing` and `likeness` stay with the line.
  - Music: a line `{"music": "song.wav", "from_s": 65, "to_s": 92}` plays between two lines; `"under": true` at the beginning or
    the end goes on softly under the words. The sounds come along in `sounds` (`{name: base64}`).
  - Changing one line later: `files["voices.flac"]` of a finished job holds every single line and a sample of every voice,
    and `kept: [from, to]` of a line or voice says where. Send that file as `source_b64` and give the lines and voices that
    stay their `kept`; only the others are spoken, in the same voices.
- **Which words can be heard in a song:** a sung song has `meta.words` with `words`, `heard` and `missing`, so that the best of
  several versions can be chosen. `LISTENER_ADDRESS` (default `whisper:10300`) is the speech recognition it asks; it runs on
  the processor. When it does not answer, the numbers are left out and nothing fails.
- **Changing sheet music** (`POST /api/audio/music/sheets`, `{score, changes}`): `score` is the `song.json` of a finished
  job, `changes` any of `title`, `bpm`, `bars` (`{"3": "Am G"}`), `sections`, `notes` (all of them, in sixteenths from the
  beginning) and `transpose` in half steps. Answers at once with all files set again. It needs no card.
- **Mixing desk** (`POST /api/audio/music/mix`, `audio_edit.py`): `tracks` with `audio_b64` and any of `start_s`, `from_s`,
  `to_s`, `gain_db`, `pan`, `fade_in_s`, `fade_out_s`, `tempo`, `semitones`, `bass_db`, `treble_db`, `room`; `format` wav, flac
  or mp3; `lufs` (default -14, `false` leaves the level alone). ffmpeg on the processor, it never waits for a card.
- **MusicGen stays** for when the song engine is away or `SONG_ENGINE_URL` is empty. It cannot sing, so a song with words
  is then refused with the reason instead of coming back without a voice.

## Seamless loops on whole bars (`audio_loops.py`)

- **A crossfade at an arbitrary length makes a click-free seam but the beat stumbles:** a 23.4 s clip at 122 bpm is 48.8 beats, so each repeat lands ~80 ms off the grid. `loop_to_bars` estimates the tempo (onset-envelope autocorrelation for a coarse lag, then a vectorised grid search of period and phase over the whole clip), starts on the first beat, and cuts to whole 4-beat bars plus the crossfade tail, so after the equal-power fold the loop is exactly N bars.
- **Only a real beat is cut to bars:** autocorrelation peak/mean >= 3.5 AND onset std / clip RMS >= 0.1 (noise and tones scored 2.1-2.4 and 0.03, beat tracks 14-20 and 0.5, a MusicGen bed 5.0 and 0.18). Otherwise it only crossfades. A half- or double-tempo read still cuts on whole beats.
- **Loop exactly once:** store the clip unlooped and loop it when it is used. Looping at creation and again on load folds the tail twice and the loop is no longer whole bars.
- **Level by RMS, not peak** (`normalise_rms`), with a soft knee instead of clipping.
- `POST /api/music` takes `loop: true` (clips only, default off): the response is the bar-aligned loop and `meta` gains `loop`, `bpm`, `bars`, `loop_s` and `beat_confidence` (`bars`/`bpm` are null when there was no beat). `meta.duration_s` is then the loop's length, shorter than `requested_duration_s` by design.
- The podcast mixer's procedural bed needs none of this: it is synthesized to the episode's length (speech + 4 s), so it is never repeated, and its pulse is on an exact grid. Its **sting** path (a MusicGen clip used as the bed) is repeated by `loop_to_length` at an arbitrary length and can stumble the same way; not changed yet.

## Audio/voice gotchas

| Symptom | Cause | Fix |
|---------|-------|-----|
| A podcast bed is 30 s long | MusicGen's positional table is 1500 frames = 30.0 s; `min(duration_s*50, 1500)` clamps silently | Synthesize the bed procedurally; use MusicGen only for a short sting |
| The podcast bed drowns the speech | `_wav_bytes` peak-normalises before encoding | `podcast_mixer.encode_wav` never normalises |
| Voice ID rejects a speaker's own re-record | A hand-picked threshold | `identity_threshold()` derived from the worst profile's intra-speaker spread |
| A cloned voice sounds buzzy, "singing" or like it has an echo | A base voice far from the profile's `median_f0_hz` forces `correct_pitch` to phase-vocoder the whole render | Omit `voice` so the server pairs one within `PAIRING_MAX_SEMITONES`, or pin it on the profile |
| A narration changes voice from sentence to sentence | `voice_conversion` is called per sentence and samples its latent, so each sentence got a different draw | `convert` now seeds and forks the generator; `clone_seed: null` to opt out |
| `clone_seed: 1.5` is accepted and behaves like `1` | `int()` truncates | Reject non-integral values; a seed the caller did not mean is worse than no seed |

## Cloning while the assistant speaks

After a voice is recorded, the server tries every base voice in the background to find the one that needs the
least correction. It lets go of the speech model after each one, so other speech is heard in between. The
delivery of each base voice is measured once per machine and kept, which makes every later clone much faster.

The image is built from fixed versions (`Dockerfile.audio`) and the build stops if the speech libraries do not
load together. The programs themselves are mounted, so a change to them needs a restart, not a build.
