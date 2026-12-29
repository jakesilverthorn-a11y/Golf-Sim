"""AI paths with the network replaced by fakes (no API keys needed)."""

from types import SimpleNamespace

import numpy as np

from djai.ai import chunk_bounds, render_with_ai
from djai.instruments import VOICES
from djai.stylist import GenreSpec, LayerSpec, design_genre

SR = 44100


def test_chunks_cut_on_bar_lines_and_cover_song():
    beats = np.arange(0, 100, 0.5)  # 120 BPM, bars every 2 s
    b = chunk_bounds(95.0, beats)
    assert b[0][0] == 0 and b[-1][1] == 95.0
    assert all(e - s <= 28.0 for s, e in b)
    assert all(e % 2 == 0 for _, e in b[:-1])
    assert all(b[i][1] == b[i + 1][0] for i in range(len(b) - 1))


class FakeMusicGen:
    """Returns the melody it was given, delayed 0.1 s and at 32 kHz, like a real model would vary."""

    def __init__(self):
        self.calls = []

    def generate(self, melody, sr, prompt, seconds):
        self.calls.append((melody.shape[1] / sr, prompt))
        import librosa

        out = np.stack([librosa.resample(ch, orig_sr=sr, target_sr=32000) for ch in melody])
        return np.pad(out, ((0, 0), (3200, 0))), 32000


def test_render_with_ai_keeps_length_and_realigns(song, song_analysis):
    y = np.tile(song, 3)  # ~60 s so it needs several chunks
    fake = FakeMusicGen()
    out = render_with_ai(y, SR, "country", beats=np.arange(0, 80, 0.6), client=fake)
    assert out.shape == y.shape
    assert len(fake.calls) >= 3 and all(p == "country" for _, p in fake.calls)
    # alignment should undo the 0.1 s delay to within a few milliseconds
    a, b = out[0, SR * 5 : SR * 15], y[0, SR * 5 : SR * 15]
    lags = range(-2000, 2001, 20)
    residual = max(lags, key=lambda k: np.dot(np.roll(a, k), b))
    assert abs(residual) / SR < 0.004


def _spec():
    return GenreSpec(
        name="surfrock", description="Surf rock", bpm_min=150, bpm_max=130,  # reversed on purpose
        layers=[
            LayerSpec(sound="kick", pattern="X...X...X...X", notes="R", octave=2, gain_db=-3, pan=0, length=1, follow_energy=True),
            LayerSpec(sound="pluck", pattern="xx?xxxxxxxxxxxxx", notes="AZ", octave=9, gain_db=-12, pan=0.3, length=1, follow_energy=True),
        ],
        swing=0, shuffle=0, humanize=0.5, original_drums=0.3, original_music=1, original_lowcut=100,
        eq_low_db=0, eq_mid_db=1, eq_high_db=2, sidechain=2.0, reverb=0.3, delay=0.1, saturation=0.1,
        lofi=0, lowpass_hz=0, width=1.2, ai_prompt="surf rock, reverb guitar",
    )


class FakeAnthropic:
    def __init__(self):
        self.kwargs = None
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(stop_reason="end_turn", parsed_output=_spec())


def test_design_genre_sanitises_claude_output():
    client = FakeAnthropic()
    g = design_genre("surf rock", client=client)
    assert client.kwargs["model"] == "claude-opus-5-5"
    assert client.kwargs["output_format"] is GenreSpec
    assert "surf rock" in client.kwargs["messages"][0]["content"]
    assert g.bpm_range == (130, 150)
    assert len(g.layers[0].pattern) == 16  # padded to a full bar
    assert g.layers[1].pattern.startswith("xx.x") and g.layers[1].notes == "A" and g.layers[1].octave == 5
    assert g.sidechain <= 0.85
    assert all(layer.sound in VOICES for layer in g.layers)


def _count(node, key):
    if isinstance(node, dict):
        return (key in node) + sum(_count(v, key) for v in node.values())
    return sum(_count(v, key) for v in node) if isinstance(node, list) else 0


def test_requests_fit_claudes_limits_and_errors_are_plain():
    """The real library builds the real request; only the network is replaced."""
    import json

    import anthropic
    import httpx2
    import pytest

    from djai import claude
    from djai.producer import plan_remix

    seen = []

    def client(status, body):
        def reply(request):
            seen.append(json.loads(request.content))
            return httpx2.Response(status, json=body)

        return anthropic.Anthropic(api_key="test", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(reply)))

    def error(status, kind, message):
        return client(status, {"type": "error", "error": {"type": kind, "message": message}})

    for call in (plan_remix, design_genre):
        with pytest.raises(anthropic.AuthenticationError) as e:
            call("sped up dance EDM", client=error(401, "authentication_error", "invalid x-api-key"))
        assert "Settings" in claude.explain(e.value)
        body = seen[-1]
        schema = body["output_config"]["format"]["schema"]
        assert body["output_config"]["effort"] == "low"
        for obj in [schema, *schema.get("$defs", {}).values()]:
            assert set(obj.get("properties", {})) == set(obj.get("required", []))  # nothing optional
        assert _count(schema, "anyOf") <= 16
    with pytest.raises(anthropic.BadRequestError) as e:
        plan_remix("x", client=error(400, "invalid_request_error", "Your credit balance is too low"))
    assert "credit" in claude.explain(e.value)
    answer = {
        "title": "Levels Up", "explanation": "fast", "genre": "edm", "custom_style": "", "drums_from": "none",
        "instruments_from": "none", "mode": "none", "intensity": 1, "bpm": 128, "tempo": None, "pitch": 0, "varispeed": 0,
        "voice": {"preset": "natural", "pitch": 0, "autotune": 0, "harmony": "none", "double": False, "reverb": 0, "colour": "none", "level": 1},
        "stems": {"vocals": None, "drums": None, "bass": None, "other": None}, "add": [], "effects": [],
        "builds": True, "intro_bars": 0, "outro_bars": 0,
    }
    p = plan_remix("sped up dance EDM like avicii", client=client(200, {
        "id": "m", "type": "message", "role": "assistant", "model": claude.MODEL, "stop_reason": "end_turn", "stop_sequence": None,
        "content": [{"type": "text", "text": json.dumps(answer)}], "usage": {"input_tokens": 1, "output_tokens": 1}}))
    assert p["genre"] == "edm" and p["bpm"] == 128


def test_claude_is_given_a_short_time_limit(monkeypatch):
    import anthropic

    from djai import claude

    made = {}
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: made.update(kw) or FakeAnthropic())
    design_genre("surf rock")
    assert made["timeout"] * (made["max_retries"] + 1) <= 200 and made["timeout"] == claude.TIMEOUT


def test_producer_knows_which_style_is_which_artists():
    from djai.producer import SYSTEM

    assert "Avicii style" in SYSTEM and "Kygo style" in SYSTEM
