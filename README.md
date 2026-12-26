# crate-zero

Always-on local generative AI DJ radio station built for AMD Strix Halo (128 GB unified memory).

Instead of streaming one endless raw model continuation (which drifts in timbre and loses song structure), **crate-zero** generates complete, harmonic, BPM-locked tracks with [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) (via [`braid-halo`](https://github.com/robertefreeman/braid-halo)) and mixes them live with a programmatic beatmatching DJ engine.

## Architecture

```mermaid
flowchart LR
    SD[Set Director<br/>Camelot Key · BPM Curve · Energy Arc] -->|Prompt + BPM/Key + 16-bar intro/outro| BH[braid-halo<br/>Hot-Pinned ~8 GiB]
    BH -->|48 kHz WAV| AN[DJ Prep Worker<br/>Beatgrid · Downbeats · Key · LUFS]
    AN -->|Optional 4-Stem Split| ST[HTDemucs / RoFormer<br/>Drums · Bass · Vocals · Other]
    AN --> Q[(Ready Crate<br/>3–5 Analyzed Tracks)]
    ST --> Q
    Q --> DJ[Auto-DJ Mix Engine<br/>pyrubberband Beatmatch +<br/>Phrase-Aligned 3-Band EQ / Stem Swap]
    DJ -->|Continuous PCM| LS[Liquidsoap / FFmpeg<br/>Fallback Crate + Metadata]
    LS --> IC[Icecast2 / HLS via Caddy]
```

## Components

1. **Set Director** — Walks the Camelot wheel (same key or ±1 step), controls the BPM curve and energy arc, and prompts for DJ-friendly 16-bar percussive intros and outros (plus short 16–32 s breakdown/riser tracks for big genre or tempo jumps).
2. **Track Generator (`braid-halo`)** — Runs ACE Music v1 Flash (`u4a16` Max-Speed weights on `gfx1151`) at ~2.3× real-time (~78 s per 3-minute vocal track, ~8 GiB GTT hot-pinned).
3. **DJ Prep Worker** — Measures actual BPM, bar-1 downbeats, Camelot key, loudness (`LUFS`), and vocal regions; optionally splits 30 s intro/outro tails into 4 stems (`drums`, `bass`, `vocals`, `other`) via HTDemucs / BS-RoFormer.
4. **Auto-DJ Mix Engine** — Time-stretches incoming tracks by ±1–3% with `pyrubberband` to lock BPM, aligns phrase downbeats, and executes **3-band EQ bass-swap** (Tier 1) or **stem-aware transitions** (Tier 2) with zero vocal clash.
5. **Stream Output** — Feeds continuous PCM into Liquidsoap → Icecast2 / HLS behind Caddy, with a local fallback crate of favorite past tracks.

## Memory Budget (128 GB Strix Halo, alongside `strixite`)

| Service | Footprint |
| --- | --- |
| `strixite` (`Qwen4-35B-A3B`) | ~35 GiB |
| `braid-halo` (ACE Music v1 Flash, hot-pinned) | ~8 GiB |
| Stem separator (on-demand) | ~2–4 GiB |
| Analysis, DJ DSP, Liquidsoap, Icecast2 | ~1–2 GiB |
| **Total** | **~46–49 GiB / 125 GiB usable** |

## Phase 1 quickstart

Phase 1 ships a Python 3.11+ package with the Set Director, `braid-halo` client, DJ prep analyzer, and the Tier 1 beatmatched 3-band EQ bass-swap mixer. It runs on Linux (including Arch on Strix Halo) next to `braid-halo` and `strixite`.

### System packages

```bash
# Arch
sudo pacman -S python rubberband libsndfile

# Debian / Ubuntu
sudo apt install python3 python3-venv rubberband-cli libsndfile1
```

`rubberband` is preferred for pitch-preserving time-stretch. If the CLI is missing, crate-zero falls back to a librosa phase vocoder.

### Install

```bash
git clone https://github.com/jbhicks/crate-zero.git
cd crate-zero
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Copy `crate-zero.example.yaml` to `crate-zero.yaml` (or `~/.config/crate-zero/config.yaml`) and edit URLs if needed. Environment variables use the `CRATE_ZERO_` prefix, for example `CRATE_ZERO_BRAID_URL` and `CRATE_ZERO_TARGET_LUFS`.

Defaults:

| Setting | Default |
| --- | --- |
| `braid_url` | `http://127.0.0.1:8005` |
| `strixite_url` | `http://127.0.0.1:5300/v1` |
| `target_lufs` | `-14.0` |
| `sample_rate` | `48000` |
| `transition_bars` | `16` |
| starting Camelot key | `8A` |

### CLI

Offline demo: synthesize beat-locked test tracks, run Set Director → Analyzer → Mixer, and write a mixed WAV plus JSON cue sheet.

```bash
crate-zero demo --output output/demo.wav --tracks 3
```

Mix existing WAV files end-to-end:

```bash
crate-zero mix track_a.wav track_b.wav track_c.wav --output output/mix.wav
```

Live rolling crate against `braid-halo` (and optional `strixite` chat completions for themes/lyrics):

```bash
# Requires braid-halo v0.1.0 on :8005 (port 8000 is Tunarr on omarchy)
crate-zero run

# Offline synthetic provider, useful without the GPU stack
crate-zero run --offline --max-tracks 4
```

`crate-zero run` handles `SIGINT` / `SIGTERM`, writes rolling mixes under `output/`, and appends `output/setlog.json`. If `strixite` is disabled or unreachable, the director uses a deterministic offline prompt/lyrics fallback.

### braid-halo API adapter

Verified against live `braid-halo` v0.1.0 on `omarchy` (no auth). Mapping lives in `crate_zero.braid_client.BraidApiAdapter`:

- `GET /health` → `{"status":"ok","engine":"braid-halo"}`
- `POST /v1/music/generations` → HTTP 202 with `id`, `job_id`, `status`, `status_url`, `audio_url`
- Request body: `{"model":"ace","style":"...","lyrics":"[Instrumental]","duration_seconds":180,"seed":42,"generate_score":true}`
- `braid-halo` has **no** `bpm` or `key` JSON fields. Tempo and musical key are embedded in `style` (for example `124 BPM instrumental house groove in A minor, ...`)
- `duration_seconds` is clamped to `(0, 240]`
- Empty `lyrics` or `"[Instrumental]"` produces an instrumental track
- Poll `GET /v1/jobs/{id}` (`queued` / `running` / `succeeded` / `failed` / `cancelled`). On success, `metrics` includes `total_sec`, `audio_duration_sec`, `rtf`
- `GET /v1/jobs/{id}/audio` after `succeeded` returns 48 kHz stereo WAV
- `DELETE /v1/jobs/{id}` cancels only while `queued` (HTTP 409 if `running`)

If a later braid-halo release changes routes or field names, update only that adapter.

### Tests

```bash
pytest
```

The suite covers Camelot math, BPM/downbeat detection, LUFS normalization, time-stretch and phrase alignment, 3-band crossover reconstruction, bass-swap behavior, multi-track mix safety, and the `crate-zero demo` CLI.

## Roadmap

- [x] **Phase 1:** `braid-halo` integration + Set Director (Camelot wheel & BPM planner) + Tier 1 beatmatched 3-band EQ bass-swap mixer
- [ ] **Phase 2:** Continuous PCM pipeline into Liquidsoap + Icecast2/HLS + fallback crate + live track metadata
- [ ] **Phase 3:** Tier 2 stem-aware intro/outro transitions + live mood/genre steering UI
