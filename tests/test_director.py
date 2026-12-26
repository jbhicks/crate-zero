from __future__ import annotations

from crate_zero.camelot import (
    ALL_CAMELOT_KEYS,
    camelot_to_label,
    compatible_keys,
    is_compatible,
    key_to_camelot,
    parse_camelot,
    wrap_number,
)
from crate_zero.config import Settings
from crate_zero.director import SetDirector


def test_all_24_keys_parse() -> None:
    assert len(ALL_CAMELOT_KEYS) == 24
    for key in ALL_CAMELOT_KEYS:
        parsed = parse_camelot(key)
        assert parsed.code == key


def test_compatible_moves_include_same_neighbors_and_relative() -> None:
    keys = compatible_keys("8A")
    assert "8A" in keys
    assert "7A" in keys
    assert "9A" in keys
    assert "8B" in keys
    assert is_compatible("8A", "8B")
    assert is_compatible("8A", "9A")
    assert not is_compatible("8A", "3A")
    assert wrap_number(13) == 1
    assert wrap_number(0) == 12
    assert "12A" in compatible_keys("1A")
    assert "1A" in compatible_keys("12A")


def test_pitch_class_roundtrip_camelot() -> None:
    assert key_to_camelot(9, "minor") == "8A"  # A minor
    assert key_to_camelot(0, "major") == "8B"  # C major
    assert camelot_to_label("8A") == "A minor"
    assert camelot_to_label("8B") == "C major"


def test_director_walks_camelot_and_nudges_bpm(settings: Settings) -> None:
    director = SetDirector(settings, seed=1)
    plans = director.plan_set(6)
    music = [p for p in plans if p.kind == "music"]
    assert len(music) == 6
    for prev, curr in zip(music, music[1:], strict=False):
        assert is_compatible(prev.camelot_key, curr.camelot_key)
        assert abs(curr.bpm - prev.bpm) <= settings.bpm_nudge_max + 1e-6
        assert settings.bpm_range.min <= curr.bpm <= settings.bpm_range.max
        assert curr.intro_bars == settings.intro_bars
        assert "BPM" in curr.prompt
        assert curr.musical_key in curr.prompt
        assert "percussion intro" in curr.prompt
        assert curr.camelot_key
        assert curr.duration_s > 0


def test_breakdown_inserted_on_large_bpm_jump(settings: Settings) -> None:
    director = SetDirector(settings, seed=1)
    first = director.plan_next()
    assert first[0].kind == "music"
    jumped = director.plan_next(bpm=first[0].bpm + 10.0)
    assert jumped[0].kind == "breakdown"
    assert 16.0 <= jumped[0].duration_s <= 32.0
    assert jumped[0].instrumental is True
    assert jumped[1].kind == "music"


def test_offline_prompt_contains_structure(settings: Settings) -> None:
    director = SetDirector(settings)
    plan = director.plan_track()
    assert "16-bar" in plan.prompt or f"{settings.intro_bars}-bar" in plan.prompt
    assert plan.musical_key
    assert plan.lyrics
    assert f"{plan.bpm:.0f} BPM" in plan.prompt
    assert plan.musical_key in plan.prompt
