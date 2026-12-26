"""Set Director: Camelot planner, BPM/energy curve, and generation prompts."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import httpx

from crate_zero.camelot import (
    camelot_to_label,
    compatible_keys,
    is_compatible,
    parse_camelot,
)
from crate_zero.config import Settings

logger = logging.getLogger(__name__)

TrackKind = Literal["music", "breakdown"]


@dataclass
class TrackPlan:
    index: int
    kind: TrackKind
    prompt: str
    lyrics: str
    instrumental: bool
    bpm: float
    camelot_key: str
    musical_key: str
    duration_s: float
    genre: str
    mood: str
    energy: float
    intro_bars: int
    outro_bars: int
    seed: int
    title: str
    transition_from_previous: str = "mix"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SetState:
    index: int = 0
    camelot_key: str = "8A"
    bpm: float = 122.0
    energy: float = 0.55
    genre: str = "melodic techno"
    mood: str = "driving night-time groove"
    history: list[TrackPlan] = field(default_factory=list)


class StrixiteClient:
    """Optional OpenAI-compatible chat client for theme/lyric enrichment."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client
        self._owns_client = client is None

    async def __aenter__(self) -> "StrixiteClient":
        if self._client is None:
            headers = {}
            if self.settings.strixite_api_key:
                headers["Authorization"] = f"Bearer {self.settings.strixite_api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.settings.strixite_url.rstrip("/"),
                headers=headers,
                timeout=self.settings.strixite_timeout_s,
            )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def available(self) -> bool:
        if not self.settings.strixite_enabled:
            return False
        assert self._client is not None
        try:
            response = await self._client.get("/models")
            return response.status_code < 500
        except httpx.HTTPError:
            return False

    async def enrich(self, plan: TrackPlan) -> TrackPlan:
        if not self.settings.strixite_enabled:
            return plan
        assert self._client is not None
        system = (
            "You are a radio DJ music director. Reply with compact JSON only: "
            '{"title": str, "theme": str, "lyrics": str, "prompt_extra": str}. '
            "Lyrics must be empty for instrumentals. Keep lyrics short and singable."
        )
        user = json.dumps(
            {
                "genre": plan.genre,
                "mood": plan.mood,
                "bpm": plan.bpm,
                "key": plan.musical_key,
                "camelot": plan.camelot_key,
                "instrumental": plan.instrumental,
                "kind": plan.kind,
                "energy": plan.energy,
            }
        )
        payload = {
            "model": self.settings.strixite_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.7,
            "max_tokens": 400,
        }
        try:
            response = await self._client.post("/chat/completions", json=payload)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            data = _extract_json(content)
        except Exception as exc:  # noqa: BLE001 - enrichment is best-effort
            logger.info("strixite enrichment unavailable (%s); using offline fallback", exc)
            return plan

        title = str(data.get("title") or plan.title)
        theme = str(data.get("theme") or "")
        extra = str(data.get("prompt_extra") or "")
        lyrics = "" if plan.instrumental else str(data.get("lyrics") or plan.lyrics)
        prompt = plan.prompt
        if theme:
            prompt = f"{prompt} Theme: {theme}."
        if extra:
            prompt = f"{prompt} {extra}"
        return TrackPlan(
            **{
                **plan.to_dict(),
                "title": title,
                "prompt": prompt,
                "lyrics": lyrics,
            }
        )


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model response")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("JSON payload is not an object")
    return data


class SetDirector:
    """Plans harmonic, tempo-smooth DJ sets and generation requests."""

    def __init__(self, settings: Settings, seed: int = 7) -> None:
        self.settings = settings
        self.seed = seed
        self.state = SetState(
            camelot_key=settings.starting_camelot_key,
            bpm=settings.start_bpm,
            genre=settings.genre,
            mood=settings.mood,
        )

    def next_key(self, current: str, step: int | None = None) -> str:
        options = compatible_keys(current)
        if step is None:
            # Deterministic walk: hold, +1, relative, -1, repeating.
            cycle = [0, 2, 3, 1]
            choice = cycle[self.state.index % len(cycle)]
            return options[choice % len(options)]
        return options[step % len(options)]

    def next_bpm(self, current: float, target: float | None = None) -> float:
        lo, hi = self.settings.bpm_range.min, self.settings.bpm_range.max
        if target is None:
            # Gentle triangle wave inside the configured range.
            span = max(hi - lo, 1.0)
            phase = (self.state.index % 8) / 8.0
            triangle = 1.0 - abs(2.0 * phase - 1.0)
            target = lo + span * (0.35 + 0.5 * triangle)
        delta = max(-self.settings.bpm_nudge_max, min(self.settings.bpm_nudge_max, target - current))
        nxt = current + delta
        return float(min(hi, max(lo, round(nxt, 2))))

    def next_energy(self) -> float:
        # Rise over 6 tracks, then ease back.
        phase = (self.state.index % 8) / 7.0
        if phase <= 0.7:
            energy = 0.45 + 0.5 * (phase / 0.7)
        else:
            energy = 0.95 - 0.35 * ((phase - 0.7) / 0.3)
        return float(min(1.0, max(0.2, energy)))

    def needs_breakdown(
        self,
        next_bpm: float,
        next_genre: str | None = None,
        requested_jump: float | None = None,
    ) -> bool:
        jump = abs((requested_jump if requested_jump is not None else next_bpm) - self.state.bpm)
        if requested_jump is None:
            jump = abs(next_bpm - self.state.bpm)
        genre_changed = bool(next_genre and next_genre != self.state.genre)
        return jump > self.settings.bpm_jump_threshold or genre_changed

    def plan_breakdown(self, target_bpm: float, target_key: str, target_genre: str) -> TrackPlan:
        duration = float(
            min(32.0, max(16.0, self.settings.breakdown_duration_s))
        )
        key = self.state.camelot_key
        prompt = (
            f"{self.state.bpm:.0f} BPM instrumental {self.state.genre} breakdown bridge "
            f"in {camelot_to_label(key)}, into {target_genre}, ambient pads, filtered percussion, "
            f"rising noise sweep, tempo easing toward {target_bpm:.1f} BPM, "
            f"no lead vocal, {duration:.0f} seconds, seamless loop-friendly intro and outro"
        )
        plan = TrackPlan(
            index=self.state.index,
            kind="breakdown",
            prompt=prompt,
            lyrics="",
            instrumental=True,
            bpm=float(self.state.bpm),
            camelot_key=key,
            musical_key=camelot_to_label(key),
            duration_s=duration,
            genre=self.state.genre,
            mood="tension release",
            energy=max(0.25, self.state.energy - 0.25),
            intro_bars=4,
            outro_bars=4,
            seed=self.seed + self.state.index * 17,
            title=f"Breakdown {self.state.index:03d}",
            transition_from_previous="crossfade",
            notes="Inserted because BPM or genre jump exceeded the configured threshold.",
        )
        self.state.index += 1
        self.state.history.append(plan)
        return plan

    def _offline_lyrics(self, plan_key: str, instrumental: bool) -> str:
        if instrumental:
            return "[Instrumental]"
        label = camelot_to_label(plan_key)
        return (
            f"[verse]\nNight drive in {label}\nLights along the lane\n"
            f"[chorus]\nHold the groove, don't break the chain\n"
        )

    def _music_prompt(self, plan: TrackPlan) -> str:
        # braid-halo v0.1.0 has no bpm/key JSON fields; embed them in style.
        vocal = (
            "instrumental, no vocals"
            if plan.instrumental
            else "clear lead vocal, DJ-friendly phrases, no vocal ad-libs in the intro or outro"
        )
        kind = "instrumental " if plan.instrumental else ""
        return (
            f"{plan.bpm:.0f} BPM {kind}{plan.genre} groove in {plan.musical_key}, "
            f"{plan.mood}, four-on-the-floor, {vocal}. "
            f"DJ mix structure: {plan.intro_bars}-bar percussion intro with kick, hats, and bass only; "
            f"full arrangement in the middle; {plan.outro_bars}-bar percussion outro with drums and bass, "
            f"no vocals in the last {plan.outro_bars} bars. Clean downbeats, club mix, radio-ready."
        )

    def plan_track(
        self,
        *,
        bpm: float | None = None,
        camelot_key: str | None = None,
        genre: str | None = None,
        mood: str | None = None,
        instrumental: bool | None = None,
        duration_s: float | None = None,
    ) -> TrackPlan:
        genre = genre or self.state.genre
        mood = mood or self.state.mood
        instrumental = self.settings.instrumental if instrumental is None else instrumental
        energy = self.next_energy()
        if camelot_key is None:
            camelot_key = (
                self.state.camelot_key
                if not self.state.history
                else self.next_key(self.state.camelot_key)
            )
        parse_camelot(camelot_key)
        if self.state.history and not is_compatible(self.state.camelot_key, camelot_key):
            camelot_key = self.next_key(self.state.camelot_key)

        target_bpm = self.state.bpm if bpm is None else float(bpm)
        planned_bpm = self.state.bpm if not self.state.history else self.next_bpm(self.state.bpm, target_bpm)
        if bpm is not None and not self.state.history:
            planned_bpm = float(bpm)

        plan = TrackPlan(
            index=self.state.index,
            kind="music",
            prompt="",
            lyrics="",
            instrumental=instrumental,
            bpm=planned_bpm,
            camelot_key=camelot_key,
            musical_key=camelot_to_label(camelot_key),
            duration_s=float(duration_s or self.settings.track_duration_s),
            genre=genre,
            mood=mood,
            energy=energy,
            intro_bars=self.settings.intro_bars,
            outro_bars=self.settings.outro_bars,
            seed=self.seed + self.state.index * 31,
            title=f"{genre.title()} {self.state.index:03d}",
            transition_from_previous="mix" if self.state.history else "start",
        )
        plan.lyrics = self._offline_lyrics(plan.camelot_key, plan.instrumental)
        plan.prompt = self._music_prompt(plan)

        self.state.index += 1
        self.state.camelot_key = plan.camelot_key
        self.state.bpm = plan.bpm
        self.state.energy = plan.energy
        self.state.genre = genre
        self.state.mood = mood
        self.state.history.append(plan)
        return plan

    def plan_next(
        self,
        *,
        bpm: float | None = None,
        camelot_key: str | None = None,
        genre: str | None = None,
        mood: str | None = None,
        instrumental: bool | None = None,
        duration_s: float | None = None,
    ) -> list[TrackPlan]:
        """Return one music plan, inserting a breakdown first when needed."""

        plans: list[TrackPlan] = []
        preview_bpm = self.state.bpm if bpm is None else float(bpm)
        if self.state.history:
            preview_bpm = self.next_bpm(self.state.bpm, preview_bpm if bpm is not None else None)
        genre_name = genre or self.state.genre
        if self.state.history and self.needs_breakdown(preview_bpm, genre_name, requested_jump=bpm):
            target_key = camelot_key or self.next_key(self.state.camelot_key)
            plans.append(self.plan_breakdown(preview_bpm if bpm is None else float(bpm), target_key, genre_name))
        plans.append(
            self.plan_track(
                bpm=bpm,
                camelot_key=camelot_key,
                genre=genre,
                mood=mood,
                instrumental=instrumental,
                duration_s=duration_s,
            )
        )
        return plans

    def plan_set(self, count: int, duration_s: float | None = None) -> list[TrackPlan]:
        plans: list[TrackPlan] = []
        for _ in range(count):
            plans.extend(self.plan_next(duration_s=duration_s))
        return plans
