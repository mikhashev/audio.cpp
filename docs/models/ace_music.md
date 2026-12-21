# ACE Music V1 Flash

[ACE Music](https://acemusic.ai) V1 Flash generates songs from a description and
optional lyrics. The native implementation combines a looped language model,
two text encoders, a diffusion transformer and a stereo waveform decoder.

## Quick Start

```bash
build/debug/bin/audiocpp_cli --task gen --family ace_music \
  --model ace-music-v1-flash-q8_0.gguf --backend cuda --threads 8 \
  --text "An instrumental piano trio with upright bass and brushed drums." \
  --request-option duration_sec=30 --seed 42 --out music.wav --log
```

For vocals, supply lyrics with `--request-option 'lyrics=...'`. Section labels
such as `[Verse]` and `[Chorus]` may be included.

## Offline batching

**Native offline batching is experimental.**

Send multiple songs to an offline ACE Music session with `POST /v1/tasks/batch`.
Use the configured server model ID in `model`.

```json
{
  "model": "ace",
  "requests": [
    {"text": "Acoustic folk duet", "options": {"lyrics": "We follow the river home", "duration_sec": 30, "seed": 7}},
    {"text": "Instrumental jazz trio", "options": {"duration_sec": 30, "seed": 42}}
  ]
}
```

Songs with the same `loop_depth` share a music-token generation graph in groups
of up to four. Planning, text encoding and rendering run per song. Group songs
of similar length for best throughput. Each result carries its original request
index. A fixed seed can produce different music at different batch sizes.

## Model

| Field | Value |
|---|---|
| Family | `ace_music` |
| Task | `gen` |
| Modes | `offline`, `streaming` |
| Output | 48 kHz stereo |
| Packages | Self-contained F16, Q8_0 (default) and Q4_0 GGUFs |
| Downloads and demos | [ACE-Music-V1-Flash-GGUF](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF) |

Q4_0 reduces weight memory. Q8_0 remains the recommended package for lyric
coverage; in the matched English sample, ASR recovered six of eight supplied
lines from Q4_0 and all eight from Q8_0.

## Common Options (use directly)

| Option | Values | Default | Meaning |
|---|---|---|---|
| `--text` | text | required | Description of the music. |
| `--seed` | integer, 0–4294967295 | `42` | Sampling seed. |
| `--mode` | `offline`, `streaming` | `offline` | Incremental audio output in streaming mode. |

## Request Options (use with `--request-option`)

| Option | Values | Default | Meaning |
|---|---|---|---|
| `lyrics` | text | empty | Lyrics; empty selects instrumental generation. |
| `duration_sec` | float, 0.08–600 | `30` | Requested duration. Generation can end earlier. |
| `language` | language code, `auto` | `auto` | Lyric language; automatic selection uses the plan and packaged language classifier. |
| `num_inference_steps` | positive integer | `15` | Diffusion solver intervals. |
| `sampler_mode` | `ab3`, `euler` | `ab3` | Diffusion integration method. |
| `loop_depth` | `1`, `2`, `3` | `2` | Visits to the shared language-model core. |
| `stream_chunk_policy` | `fixed`, `grow` | `fixed` | Streaming only. Use `grow` to receive the first audio sooner. |
| `stream_frames_per_event` | integer, 32–768 | `768` | Streaming render window in music frames, including overlap. One frame is 40 ms. |
| `generate_score` | bool | `false` | Generate an ABC score before music tokens. The score comes back as a `score` artifact. |
| `score` | ABC text | empty | Cover: an ABC score the song follows, in place of the one the model would write. See "Cover From a Score". |
| `score_file` | path | empty | Command line only: file holding the ABC score, at most 256 KiB. A request with both `score` and `score_file` is refused. |
| `source_tokens` | JSON array or comma separated list | empty | Continuation: the music codes of a source song. Needs the latents of the source: a `source_latents` request artifact, or `source_latents_file` on a command line. See "Continuing a Song". |
| `source_tokens_file` | path | empty | Command line only: file holding those codes, at most 1 MiB. A request with both `source_tokens` and `source_tokens_file` is refused. |
| `source_latents_file` | path | empty | Continuation, command line only: the latents of the source song, raw float32, 128 per frame, finite, at most 24576 frames. A request with both a `source_latents` artifact and `source_latents_file` is refused. |
| `source_start` | float, seconds, not negative | `0` | Continuation: start of the section of the source that opens the song, rounded down to an even frame. |
| `source_end` | float, seconds, not negative, or `-1` | `-1` (end of the source) | Continuation: end of the section, rounded down to an even frame; a value past the source is its end. Any other negative value and NaN are refused. |
| `export_music_tokens` | bool | `false` | Attach the music codes of the song as a `music_tokens` artifact (JSON array of 0-32767). |
| `export_latents` | bool | `false` | Attach the latents of the song as a `latents` artifact (raw float32, 128 per frame). |

## Session Options (use with `--session-option`)

| Option | Values | Default | Meaning |
|---|---|---|---|
| `llm_weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | `native` | Language-model matrix and embedding storage. |
| `dit_weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | `native` | Diffusion transformer matrix storage. |
| `text_encoder_weight_type` | `native`, `f32`, `f16`, `bf16`, `q8_0` | `native` | Caption and lyric encoder storage, independently of the LLM and DiT. |
| `vae_weight_type` | `native`, `f16`, `f32` | `native` | Waveform decoder matrix and convolution storage. F32 requires `exec_plan.vae.impl=ggml`; cuDNN and ANE require FP16. |
| `mem_saver` | bool | `false` | Shortcut for CPU text encoding and decoder tiles capped at 64 latent frames. |
| `kv_cache_alignment` | integer, 1–24576 | `256` on CUDA, HIP and Vulkan, `64` on Metal, `1` elsewhere | Aligns AR KV capacity in tokens for grouped flash attention. Set `1` to disable padding. Padding can change generated tokens and must fit the context. |
| `perf_mode` | `off`, `cuda_perf` | `off` | **Despite its name, `cuda_perf` can also improve performance on other backends.** It enables packed projections and, for offline generation, pipeline overlap. Explicit session options override either setting. |
| `packed_projections` | bool | `false` | Pack language-model feed-forward and Gated DeltaNet input projections at load time. Can change generated tokens. |
| `pipeline_overlap` | bool | `false` | Generate music tokens while rendering the previous window on a worker thread. Requires offline inference. |
| `vae_implicit_gemm` | bool | `true` | Enables implicit GEMM for the GGML decoder on Vulkan, on CUDA/HIP with FP32 inputs and FP16 weights, and on Metal with FP32 inputs and input channels divisible by 32. Set `false` to use tiled im2col. `vae_direct_output_conv` takes precedence for the final layer. |
| `vae_direct_output_conv` | bool | `false` | Uses direct convolution for the final 7×7 layer only. Requires CUDA and `exec_plan.vae.impl=ggml`. |
| `vae_tile_frames` | integer, 33–128 | `128` | Decoder tile length including its 32-frame overlap. Smaller tiles reduce memory and repeat more context computation. Capped at 64 by `mem_saver`. |
| `exec_plan` | JSON | `{}` | `text_encoder.backend` selects CPU or the model backend; `text_encoder.impl` is `ggml`. `text_embedding.backend` defaults to `cpu` on CUDA/HIP and follows the text encoder elsewhere. `vae.impl` is `ggml`, `cudnn`, or `ane`. |

> [!NOTE]
> **Renamed VAE options** (old → new)
>
> - `decoder_tile_frames` → `vae_tile_frames`
> - `decoder_implicit_gemm` → `vae_implicit_gemm`
> - `decoder_direct_output_conv` → `vae_direct_output_conv`
> - `exec_plan.decoder.impl` → `exec_plan.vae.impl`

Weight controls do not change activation or accumulation precision. Biases, normalization
and other control tensors keep their existing loading rules. Expanding a quantized or
FP16 package to F32 does not restore precision lost during conversion.

For example, keep the LLM and DiT at package precision and use F32 VAE weights:

```bash
--session-option llm_weight_type=native \
--session-option dit_weight_type=native \
--session-option vae_weight_type=f32 \
--session-option 'exec_plan={"vae":{"impl":"ggml"}}'
```

On CUDA and HIP, the GGML decoder uses implicit GEMM for FP16 weights by default. The prompt and lyrics embedding tables default to CPU memory while the encoder layers stay on the GPU. To keep the tables on the GPU as well, use the following option on CUDA or replace `cuda` with `hip` on HIP.

```bash
--session-option 'exec_plan={"text_embedding":{"backend":"cuda"}}'
```

For lower Q8 VRAM usage, add `--session-option mem_saver=true`. Equivalent
independent controls with the standard GGML decoder are:

```bash
--session-option 'exec_plan={"text_encoder":{"backend":"cpu"},"vae":{"impl":"ggml"}}' --session-option vae_tile_frames=64
```

These controls are independent. `--session-option mem_saver=true` is a shortcut
that selects CPU text encoding and caps decoder tiles at 64 frames. No cuDNN is
required.

CUDA selects the cuDNN decoder when built with
`GGML_CUDA_CUDNN_CONV2D=ON`. Other builds use GGML. Explicit cuDNN selection
requires a CUDA backend and a build with cuDNN support.

Leave `vae_direct_output_conv=false` when using implicit GEMM. In a 300-second
Q8_0 song test with lyrics on an RTX 5090, enabling direct output increased mean
session time from 50.83 s to 51.58 s (+1.48%). With `vae_implicit_gemm=false`,
direct output can still speed up the final layer compared with im2col.

On Apple Silicon with ANE support enabled, select the experimental FP16 ANE
decoder explicitly while running the model on Metal:

```bash
--session-option 'exec_plan={"vae":{"impl":"ane"}}'
```

The first decode for a tile shape compiles the ANE programs. Later tiles of
the same shape reuse them. Inverse STFT still runs on CPU.

## LM LoRA

Set `--session-option ace_music.lora=/path/to/hoppouai-flash-lm-lora.safetensors` and optionally
`--session-option ace_music.lora_scale=0.7`. Studio provides the same settings under **LoRA adapter**.
Reload the model to apply changes. Strength defaults to 1 and zero disables the adapter.

The adapter merges into the language model at load time. For the HoppouAI adapter, prefix the music
description with `hoppouai,` to use its published trigger. See the [adapter model card](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA).

## Cover From a Score

`score` gives the language model an ABC score where it would otherwise write its own. The plan is
written as usual, with the key (`K:`), the metre (`M:`) and the tempo (`Q:`) of the score taken into it
(`K:C` is `keyscale: C major`, `M:6/8` is `timesignature: 6`, `Q:1/4=100` is `bpm: 100`); a header
the plan has no spelling for (a church mode, `M:C`) is left to the model. The score is cut after its
last complete bar, and it needs a `K:` header and one complete bar. Then the music codes are written
under the score, as under a score the model wrote, and the rest of the pipeline is unchanged.

```bash
build/debug/bin/audiocpp_cli --task gen --family ace_music \
  --model ace-music-v1-flash-q8_0.gguf --backend cuda \
  --text "A short instrumental piano melody." \
  --request-option duration_sec=30 --request-option score_file=melody.abc \
  --seed 42 --out cover.wav
```

The score of a recording comes from the `sheetsage2` family (audio to ABC), or from any ABC source;
its score, with two voices and comments, is accepted as it is. As a check, a CPU cover of a 13-note
melody at 6 s (4 flow steps, greedy language model) was transcribed back by `sheetsage2` to the same 13
notes in the same order, where the same prompt without the score gave other notes.

## Continuing a Song

A continuation opens a song with a section of a source song, as an audio prompt. The request carries
the music codes of the source (`source_tokens`), its latents (`source_latents_file`) and the section
(`source_start`, `source_end`). The latents of the section are kept as they are and decode to the
first seconds of the output; the language model writes on from the codes of the section; the first
rendered window locks every frame it shares with the section, and the decode of the source up to 10.24 s
past the section fades into the new part. `duration_sec` is the length of the whole song, section
included, and must exceed the section. A continuation runs alone: it is refused in a batch of songs.

A server refuses the three file options of ACE Music, `score_file`, `source_tokens_file` and
`source_latents_file`: it takes `score` and `source_tokens` inline and the latents as a request artifact
with the id `source_latents` (raw float32, `payload` base64). That closes only these options. The server
still reads a file named by the request fields every model shares: an artifact given by `path` in
`artifacts[]` (the `source_latents` artifact included), `audio_path` and a `voice_ref` path. On the command
line the three file options are bounded (256 KiB, 1 MiB, 24576 frames of latents), network and device paths
are refused and only regular files are read. An option given both inline and as a file (`score` and
`score_file`, `source_tokens` and `source_tokens_file`, a `source_latents` artifact and
`source_latents_file`) is refused on both. `source_start` must not be negative; `source_end` must not be
negative either, except -1 for the end of the source.

The codes and the latents of a source come from an earlier run of this model: request
`export_music_tokens=true` and `export_latents=true` and keep the two artifacts (`--out-dir`
writes them as `music_tokens.json` and `latents.vae`). acemusic.cpp's `--tokens`/`--latent` outputs are
the same formats. The recording of a song that did not come from this model needs the VAE encoder and the
audio tokenizer, which this package does not carry (see below).

```bash
build/debug/bin/audiocpp_cli --task gen --family ace_music \
  --model ace-music-v1-flash-q8_0.gguf --backend cuda \
  --text "A short instrumental piano melody." --request-option duration_sec=60 \
  --request-option source_tokens_file=song.csv --request-option source_latents_file=song.vae \
  --request-option source_end=20 --seed 42 --out continued.wav
```

With the package embedded model spec of a build that is not a deployment build, the new options are
unknown: pass `--model-spec-override model_specs/ace_music.json`.

## Port From acemusic.cpp

The cover and the continuation are ported from [acemusic.cpp](https://github.com/ServeurpersoCom/acemusic.cpp)
(MIT, commit dbb04499; notices in `src/models/ace_music/THIRD_PARTY_NOTICES.md`).

| acemusic.cpp | audio.cpp | State |
|---|---|---|
| `prompt.h` `lm_score_complete_prefix`, `lm_score_metas`, `lm_plan_lines`, `lm_plan_force` | `score.cpp` | ported, unit tested |
| `stages.h` plan stage with given values, given score in the layout of a written one | `session.cpp` `plan_song` | ported |
| `stages.h` music stage resumed from forced codes; `pipeline.h` `pipeline_section` | `session.cpp` `plan_song`, `sample_stage` | ported |
| `render.h` `render_source`, locked first window, source decode | `session.cpp` `generate_music` (`decode_window`) | ported |
| `audio-encoder.h`, `neural-codec` (VAE encoder, recording to latents) | none | not ported: package lacks the tensors |
| `audio-tokenizer.h`, `am-tokenize` (latents to music codes) | none | not ported: package lacks the tensors |
| `describe.h`, `am-describe` (codes to plan) | none | not ported; needs only the language model, no extra tensors |
| `sheetsage.h`, `mert.h`, `notation.h`, `am-transcribe` (recording to ABC) | the `sheetsage2` family | already in audio.cpp as a separate family; its ABC artifact is the input of `score` |
| `request.h` `source_tokens`, `source_start`, `source_end`, `score` | request options above | ported |

Tensors the package lacks: the VAE encoder `ACE-Music-V1-Flash-encoder-BF16.gguf` (301 tensors:
`in_conv_*`, `seq_blocks.*`, `stream_4096.*`, `post_4096.*`, `proj_*`), the audio tokenizer
`ACE-Music-V1-Flash-tokenizer-F32.gguf` (309 tensors: a LoRA `lora.N/...` of the language model and the
`projector.*` of the latents). Transcription is not missing: the `sheetsage2` family turns a recording into
an ABC score. The describer reads the language model and the plan prompt only.

Not part of acemusic.cpp's request that this port leaves out: `plan`, `music_tokens`, batches of songs
with a shared prompt, per-stage sampling settings, `lm_seed` apart from `seed`. The seeds follow
audio.cpp: one `seed` for the language model and the flow noise.

Checked on CPU against acemusic.cpp (Q8_0 files, greedy token choice on both sides so that no draw
differs, the same plan, 4 flow steps, 6 s): a continuation of a 2 s section of an acemusic.cpp song
reproduced 147 of 150 codes (the 100 new codes differed at positions 115, 123 and 130 only); the
audio correlated at 0.9999 over the section (the decode of the source) and at 0.98 to 0.996 over the
new part. A cover with the same score agreed on fewer codes (16 of 150, as plain text-to-music does:
12 of 150 under the same conditions), so the two engines pick different codes at near-tied scores and
only the prompt length (333 tokens for a cover continuation, the same on both sides) and the plan
fields could be compared exactly. A cover continuation (the score and a 2 s section) agreed on 111 of
150 codes, the first difference 3 codes after the section.

## Streaming

**The `grow` streaming policy is experimental.** The default is `fixed`.

Streaming renders overlapping latent windows while music tokens are generated.
Audio is emitted once enough context is available; it does not start on the
first music token. The CLI saves the completed result to `--out`. Server
streaming consumers receive audio packets during generation.

By default, the first render waits for 768 music tokens or the end of the song.
Set `--request-option stream_frames_per_event=128` to use a smaller window.
The overlap is half the window rounded down, capped at 256 frames. A render
can emit multiple audio packets.

With `--mode streaming --request-option stream_chunk_policy=grow`, rendering
starts at 32 tokens and holds back 16 for crossfading. The first packet contains
640 ms of audio for a song longer than 32 tokens. The window doubles up to
`stream_frames_per_event`. With the default size, subsequent renders start at
64, 128, 256, 512 and 768 total tokens, then every 512 tokens. The extra
renders increase generation time and can change the sound for the same seed.

The optional upstream speculative drafter is not used.

## License

The weights use the [ACE Music V1 Flash Community License
Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE),
including attribution and commercial/service conditions. It is separate from
the Apache-2.0 source-code license. Products using the model must follow its
[ACE Music](https://acemusic.ai) attribution requirements.
