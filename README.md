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

## Roadmap

- [ ] **Phase 1:** `braid-halo` integration + Set Director (Camelot wheel & BPM planner) + Tier 1 beatmatched 3-band EQ bass-swap mixer
- [ ] **Phase 2:** Continuous PCM pipeline into Liquidsoap + Icecast2/HLS + fallback crate + live track metadata
- [ ] **Phase 3:** Tier 2 stem-aware intro/outro transitions + live mood/genre steering UI