"""回听 API 与底声提取/淡变的测试。"""

from __future__ import annotations

import base64
import io
import json
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.playback import (FADE_SAMPLES, build_background, fade_envelope,
                          periodic_background_at_samples, render_playback)
from app.solver import interval_revolution_certainty

SR = 16_000


def make_wav(samples: np.ndarray, *, sample_rate: int = SR) -> bytes:
    pcm = np.clip(np.rint(samples * 32768.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def read_wav(data: bytes) -> tuple[int, np.ndarray]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    return rate, np.frombuffer(raw, dtype="<i2")


def fixture_wav_and_pulses() -> tuple[bytes, list[int]]:
    truth = [1, 2, 1, 1, 2, 1]
    lengths = [r * 4000 for r in truth]
    pulses = [0]
    for d in lengths:
        pulses.append(pulses[-1] + d)

    chunks = []
    for i, (r, d) in enumerate(zip(truth, lengths)):
        n = np.arange(d)
        sig = 0.22 * np.sin(2 * np.pi * r * n / d)
        amp = 0.9 if i in (1, 4) else 0.1
        sig += amp * np.sin(2 * np.pi * 3 * r * n / d + 0.7)
        chunks.append(sig * 0.8)
    return make_wav(np.concatenate(chunks)), pulses


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(data_dir=str(tmp_path / "data")))


def create_strict(client: TestClient, wav: bytes, pulses: list[int],
                  *, locks=None) -> str:
    data = {
        "pulse_samples": json.dumps(pulses),
        "total_revolutions": "8",
        "speed_diff_limit_rpm": "30",
        "order": "3",
        "threshold": "0.5",
    }
    if locks is not None:
        data["locks"] = json.dumps(locks)
    r = client.post(
        "/api/v1/assessments",
        files={"audio": ("case.wav", wav, "audio/wav")},
        data=data)
    assert r.status_code == 201, r.text
    return r.json()["assessment_id"]


# ---------- DP 确定性 ----------

def test_certainty_marks_equal_length_total_bound_as_fixed():
    # 4 个等长 4000 点间隔，R=4 是最小总转数，因此全部只能为 1 转。
    result = interval_revolution_certainty(
        lengths=[4000] * 4, total_revolutions=4,
        speed_diff_limit_rpm=0.0, locks={})
    assert result.feasible
    assert result.fixed_revolutions == [1, 1, 1, 1]


def test_certainty_marks_every_interval_ambiguous_when_one_double():
    # R=5、4 个等长间隔：任意一个都可能是唯一的 2 转间隔。
    result = interval_revolution_certainty(
        lengths=[4000] * 4, total_revolutions=5,
        speed_diff_limit_rpm=10_000.0, locks={})
    assert result.feasible
    assert result.fixed_revolutions == [None] * 4
    assert all(values == {1, 2}
               for values in result.possible_revolutions)


def test_certainty_uses_locks_and_total():
    result = interval_revolution_certainty(
        lengths=[4000] * 4, total_revolutions=5,
        speed_diff_limit_rpm=10_000.0, locks={0: 2})
    assert result.feasible
    # 间隔 0 被锁 2；其余三个必须都是 1。
    assert result.fixed_revolutions == [2, 1, 1, 1]


# ---------- 底声与淡变纯函数 ----------

def test_background_averages_each_revolution_same_angle():
    # 两个完全相同的 128 点/转间隔；64 点角度网格恰好取偶数样本。
    one_rev = 0.3 * np.sin(2 * np.pi * 4 * np.arange(128) / 128)
    samples = np.concatenate([one_rev, one_rev])
    pulses = [0, 128, 256]
    bg, total = build_background(
        samples, pulses, [1, 1], [0, 1])
    assert total == 2
    assert bg.shape == (64,)
    np.testing.assert_allclose(bg, one_rev[::2], atol=1e-12)


def test_background_folds_two_revolution_interval():
    turn = 0.25 * np.cos(2 * np.pi * np.arange(128) / 128)
    two_revs = np.concatenate([turn, turn])
    samples = two_revs
    pulses = [0, 256]
    bg, total = build_background(samples, pulses, [2], [0])
    assert total == 2
    np.testing.assert_allclose(bg, turn[::2], atol=1e-12)


def test_periodic_interpolation_wraps_and_tracks_phase():
    bg = np.array([0.0, 1.0, 0.0, -1.0] * 16, dtype=float)
    model = periodic_background_at_samples(bg, 128, 1)
    assert model.shape == (128,)
    assert model[0] == pytest.approx(bg[0])
    # 第 8 个原采样点对应相位 64*8/128=4，恰好是 bg[4]=0。
    assert model[8] == pytest.approx(bg[4])


def test_fade_envelope_5ms_and_short_equal_split():
    env = fade_envelope(160)
    assert FADE_SAMPLES == 80
    assert env[0] == 0.0
    assert env[79] == 1.0
    assert env[80] == 1.0
    assert env[-80] == 1.0
    assert env[-1] == 0.0

    short = fade_envelope(10)
    np.testing.assert_allclose(
        short, [0, 0.25, 0.5, 0.75, 1, 1, 0.75, 0.5, 0.25, 0])

    assert fade_envelope(3)[0] == 0.0
    assert fade_envelope(3)[-1] == 0.0
    assert fade_envelope(1)[0] == 0.0


def test_render_groups_only_consecutive_fixed_intervals():
    # 三个长度 8 的间隔；中间间隔转数不明，因此形成两个独立消声区。
    samples = np.ones(24, dtype=np.float64) * 0.3
    pulses = [0, 8, 16, 24]
    bg = np.zeros(64, dtype=np.float64)  # 零底声时输出不应改变
    out, denoised, regions = render_playback(
        samples, pulses, [1, None, 1], bg)
    assert denoised == [0, 2]
    assert [(r["first_interval"], r["last_interval"]) for r in regions] == [
        (0, 0), (2, 2)]
    np.testing.assert_allclose(out, samples)


def test_encode_clips_overrange_to_pcm16():
    wav = make_wav(np.array([2.0, -2.0, 0.5]))
    _, pcm = read_wav(wav)
    assert pcm[0] == 32767
    assert pcm[1] == -32768
    assert pcm[2] == pytest.approx(16384, abs=1)


# ---------- HTTP API ----------

def test_playback_multipart_returns_same_format_and_fades(client):
    wav, pulses = fixture_wav_and_pulses()
    # 显式把两个漏脉冲间隔锁为 2 转；总转数=8 使其余间隔必为 1 转。
    aid = create_strict(client, wav, pulses, locks=[
        {"interval": 1, "missed_pulse": True},
        {"interval": 4, "revolutions": 2},
    ])

    r = client.post(
        f"/api/v1/assessments/{aid}/playback",
        files={"audio": ("case.wav", wav, "audio/wav")},
        data={"revision": "1", "quiet_intervals": "[0,2]"})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["x-revision"] == "1"
    assert r.headers["x-quiet-revolutions"] == "2"
    assert r.headers["x-fixed-intervals"] == "0:1,1:2,2:1,3:1,4:2,5:1"

    rate, out = read_wav(r.content)
    _, original = read_wav(wav)
    assert rate == SR
    assert out.shape == original.shape
    # 整个音频是一个连续确定区；淡变端点扣除量为 0，故首尾样本保持原值。
    assert out[0] == original[0]
    assert out[-1] == original[-1]
    # 安静间隔中部的周期底声应被显著压低。
    a, b = pulses[0] + FADE_SAMPLES + 5, pulses[1] - FADE_SAMPLES - 5
    assert np.sqrt(np.mean(out[a:b].astype(float) ** 2)) < \
        0.25 * np.sqrt(np.mean(original[a:b].astype(float) ** 2))


def test_playback_json_base64_and_root_alias(client):
    wav, pulses = fixture_wav_and_pulses()
    aid = create_strict(client, wav, pulses)
    payload = {
        "assessment_id": aid,
        "version": 1,
        "quiet_interval_ids": [0, 2, 3, 5],
        "audio_wav_base64": base64.b64encode(wav).decode(),
    }
    for path in ("/api/v1/playback/json", "/playback"):
        r = client.post(path, json=payload)
        assert r.status_code == 200, r.text
        assert r.content[:4] == b"RIFF"


def test_raw_wav_body_with_query_parameters(client):
    wav, pulses = fixture_wav_and_pulses()
    aid = create_strict(client, wav, pulses)
    r = client.post(
        f"/api/v1/playback?assessment_id={aid}&version=1"
        "&quiet_intervals=0&quiet_intervals=2",
        content=wav, headers={"content-type": "audio/wav"})
    assert r.status_code == 200, r.text
    assert read_wav(r.content)[1].size == 32000


def test_samples_outside_pulse_range_are_bit_exact(client):
    pulses = [100, 4100, 8100]
    samples = 0.1 * np.sin(2 * np.pi * np.arange(10000) / 4000)
    wav = make_wav(samples)
    r = client.post("/api/v1/assessments",
                    files={"audio": ("x.wav", wav)},
                    data={"pulse_samples": json.dumps(pulses),
                          "total_revolutions": "2",
                          "speed_diff_limit_rpm": "0",
                          "order": "1", "threshold": "0.1"})
    assert r.status_code == 201, r.text
    aid = r.json()["assessment_id"]

    pr = client.post(f"/api/v1/assessments/{aid}/playback",
                     files={"audio": ("x.wav", wav)},
                     data={"revision": "1", "quiet_intervals": "[0,1]"})
    assert pr.status_code == 200, pr.text
    _, original = read_wav(wav)
    _, out = read_wav(pr.content)
    np.testing.assert_array_equal(out[:100], original[:100])
    np.testing.assert_array_equal(out[8100:], original[8100:])
    # 连续区首尾样本也因零扣除淡变而保持原值。
    assert out[100] == original[100]
    assert out[8099] == original[8099]


def test_old_revision_remains_playable_after_lock_change(client):
    wav, pulses = fixture_wav_and_pulses()
    aid = create_strict(client, wav, pulses)
    first = client.post(
        f"/api/v1/assessments/{aid}/playback",
        files={"audio": ("case.wav", wav)},
        data={"revision": "1", "quiet_intervals": "[0,2]"})
    assert first.status_code == 200

    changed = client.put(
        f"/api/v1/assessments/{aid}/locks",
        json={"locks": {"0": 1}})
    assert changed.status_code == 200
    assert changed.json()["revision"] == 2

    old = client.post(
        f"/api/v1/assessments/{aid}/revisions/1/playback",
        files={"audio": ("case.wav", wav)},
        data={"quiet_intervals": "[0,2]"})
    assert old.status_code == 200, old.text
    assert old.headers["x-revision"] == "1"
    assert old.content == first.content

    new = client.post(
        f"/api/v1/assessments/{aid}/playback",
        files={"audio": ("case.wav", wav)},
        data={"revision": "2", "quiet_intervals": "[0,2]"})
    assert new.status_code == 200
    assert new.headers["x-revision"] == "2"


def test_sample_count_mismatch_returns_422(client):
    wav, pulses = fixture_wav_and_pulses()
    aid = create_strict(client, wav, pulses)
    short_wav = make_wav(np.zeros(16000))
    r = client.post(f"/api/v1/assessments/{aid}/playback",
                    files={"audio": ("short.wav", short_wav)},
                    data={"revision": "1", "quiet_intervals": "[0]"})
    assert r.status_code == 422
    body = r.json()
    assert body["code"] == "audio_sample_count_mismatch"
    assert body["detail"]["expected_sample_count"] == 32000
    assert body["detail"]["actual_sample_count"] == 16000


def test_bad_wav_format_on_playback(client):
    wav, pulses = fixture_wav_and_pulses()
    aid = create_strict(client, wav, pulses)
    stereo = io.BytesIO()
    with wave.open(stereo, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(np.zeros(1000, dtype="<i2").tobytes())
    r = client.post(f"/api/v1/assessments/{aid}/playback",
                    files={"audio": ("stereo.wav", stereo.getvalue())},
                    data={"revision": "1", "quiet_intervals": "[0]"})
    assert r.status_code == 422
    assert r.json()["code"] == "wav_not_mono"


def test_ambiguous_quiet_interval_rejected(client):
    wav = make_wav(np.zeros(16000))
    pulses = [0, 4000, 8000, 12000, 16000]
    r = client.post("/api/v1/assessments",
                    files={"audio": ("z.wav", wav)},
                    data={"pulse_samples": json.dumps(pulses),
                          "total_revolutions": "5",
                          "speed_diff_limit_rpm": "10000",
                          "order": "1", "threshold": "0.1"})
    assert r.status_code == 201, r.text
    aid = r.json()["assessment_id"]
    pr = client.post(f"/api/v1/assessments/{aid}/playback",
                     files={"audio": ("z.wav", wav)},
                     data={"revision": "1", "quiet_intervals": "[0]"})
    assert pr.status_code == 422
    assert pr.json()["code"] == "quiet_interval_revolution_ambiguous"


def test_less_than_two_quiet_revolutions_rejected(client):
    wav, pulses = fixture_wav_and_pulses()
    aid = create_strict(client, wav, pulses)
    r = client.post(f"/api/v1/assessments/{aid}/playback",
                    files={"audio": ("case.wav", wav)},
                    data={"revision": "1", "quiet_intervals": "[0]"})
    assert r.status_code == 422
    assert r.json()["code"] == "not_enough_quiet_revolutions"
    assert r.json()["detail"]["quiet_revolutions"] == 1

    empty = client.post(f"/api/v1/assessments/{aid}/playback",
                        files={"audio": ("case.wav", wav)},
                        data={"revision": "1"})
    assert empty.status_code == 422
    assert empty.json()["code"] == "not_enough_quiet_revolutions"
    assert empty.json()["detail"]["quiet_revolutions"] == 0


def test_404_for_missing_report_or_revision(client):
    wav, _ = fixture_wav_and_pulses()
    r = client.post("/api/v1/playback",
                    files={"audio": ("a.wav", wav)},
                    data={"assessment_id": "asn_missing",
                          "revision": "1", "quiet_intervals": "[0,2]"})
    assert r.status_code == 404
    assert r.json()["code"] == "assessment_not_found"
