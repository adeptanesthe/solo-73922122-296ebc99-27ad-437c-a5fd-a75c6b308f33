"""回听底声提取与周期底声扣除。

核心口径
--------
* 只有在前/后向可达 DP 中被证明“所有可行转法都取同一 r”的间隔，才参与
  底声提取或消声；转数不明的间隔原样保留。
* 对用户标为安静的确定间隔，按 r 转把每一转分别线性插值到 64 个等角度点，
  再把所有转在同一角度上取平均，得到长度 64 的一圈底声。
* 原采样点相位为 ``phi = 64 * r * n / d mod 64``；对 64 点底声做循环线性
  插值得到扣除量。
* 相邻确定间隔合并为连续消声区；区首/区尾分别对“扣除量”做 5 ms 线性淡变。
  区域不足 10 ms（160 点）时，两端各取 ``floor(N/2)`` 点均分。
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field

import numpy as np

from .audio import POINTS_PER_REVOLUTION, SAMPLE_RATE

FADE_DURATION_SECONDS = 0.005
FADE_SAMPLES = int(round(SAMPLE_RATE * FADE_DURATION_SECONDS))  # 80
MIN_TOTAL_QUIET_REVOLUTIONS = 2


@dataclass
class PlaybackResult:
    samples: np.ndarray
    wav_bytes: bytes
    background: np.ndarray
    quiet_revolutions: int
    fixed_revolutions: list[int | None]
    possible_revolutions: list[list[int]]
    denoised_intervals: list[int]
    regions: list[dict] = field(default_factory=list)
    quiet_intervals: list[int] = field(default_factory=list)


def interpolate_interval_to_angles(segment: np.ndarray,
                                   revolutions: int) -> np.ndarray:
    """把 r 转间隔插值为 ``(r, 64)`` 的每转等角度采样。

    目标位置采用与核定 FFT 相同的半开区间口径：
    ``k * d / (64*r), k=0..64*r-1``。
    """
    d = int(segment.shape[0])
    if d <= 0:
        raise ValueError("间隔长度必须为正数")
    n_points = POINTS_PER_REVOLUTION * revolutions
    source_pos = np.arange(d, dtype=np.float64)
    target_pos = np.arange(n_points, dtype=np.float64) * (d / n_points)
    resampled = np.interp(target_pos, source_pos,
                          np.asarray(segment, dtype=np.float64))
    return resampled.reshape(revolutions, POINTS_PER_REVOLUTION)


def build_background(samples: np.ndarray,
                     pulses: list[int],
                     fixed_revolutions: list[int | None],
                     quiet_intervals: list[int]
                     ) -> tuple[np.ndarray, int]:
    """从安静且转数确定的间隔提取一圈 64 点平均底声。"""
    accumulator = np.zeros(POINTS_PER_REVOLUTION, dtype=np.float64)
    total_revolutions = 0

    for interval in quiet_intervals:
        r = fixed_revolutions[interval]
        if r is None:
            # 调用方应先校验；保留防御性分支。
            raise ValueError(f"间隔 {interval} 的转数不确定，不能提取底声")
        start, end = pulses[interval], pulses[interval + 1]
        turns = interpolate_interval_to_angles(samples[start:end], r)
        # r 行分别代表 r 圈；同一角度直接求和，最后按总圈数平均。
        accumulator += turns.sum(axis=0)
        total_revolutions += r

    if total_revolutions <= 0:
        raise ValueError("没有可用于提取底声的安静转数")
    background = accumulator / total_revolutions
    return background, total_revolutions


def periodic_background_at_samples(background: np.ndarray,
                                  length_samples: int,
                                  revolutions: int) -> np.ndarray:
    """按原采样点相位，对一圈底声做循环线性插值。"""
    if length_samples <= 0:
        return np.zeros(0, dtype=np.float64)

    d = int(length_samples)
    # 以“64 点底声的点序号”为相位单位；一整圈对应 64。
    phase = (np.arange(d, dtype=np.float64)
             * (POINTS_PER_REVOLUTION * revolutions / d))
    phase = np.mod(phase, POINTS_PER_REVOLUTION)

    left_index = np.floor(phase).astype(np.intp)
    fraction = phase - left_index
    left_index = np.mod(left_index, POINTS_PER_REVOLUTION)
    right_index = np.mod(left_index + 1, POINTS_PER_REVOLUTION)

    left = background[left_index]
    right = background[right_index]
    return (1.0 - fraction) * left + fraction * right


def fade_envelope(length_samples: int,
                  fade_samples: int = FADE_SAMPLES) -> np.ndarray:
    """生成连续消声区的扣除量淡变包络。

    正常区域两端各 80 点（5 ms）线性淡变；长度不足 160 点（10 ms）时，
    两端各取 ``floor(N/2)`` 点。奇数长度中心保留一个满额点。
    首点包络为 0、末点包络为 0，确保与区外原值衔接。
    """
    n = int(length_samples)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)

    envelope = np.ones(n, dtype=np.float64)
    side = min(int(fade_samples), n // 2)
    if n == 1:
        # 一个样本同时位于两个边界，无法容纳两段淡变；放弃该点扣除以避免爆音。
        envelope[0] = 0.0
        return envelope
    if side <= 0:
        return envelope

    if side == 1:
        # linspace(1, 0, 1) 按 NumPy 口径只有起点 1；端部淡变仍需保证末点为 0。
        envelope[0] = 0.0
        envelope[n - 1] = 0.0
        return envelope

    envelope[:side] = np.linspace(0.0, 1.0, side, dtype=np.float64)
    envelope[n - side:] = np.linspace(1.0, 0.0, side, dtype=np.float64)
    return envelope


def _consecutive_runs(indices: list[int]) -> list[tuple[int, int]]:
    if not indices:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = indices[0]
    for value in indices[1:]:
        if value == previous + 1:
            previous = value
            continue
        runs.append((start, previous))
        start = previous = value
    runs.append((start, previous))
    return runs


def render_playback(samples: np.ndarray,
                    pulses: list[int],
                    fixed_revolutions: list[int | None],
                    background: np.ndarray,
                    *,
                    fade_samples: int = FADE_SAMPLES
                    ) -> tuple[np.ndarray, list[int], list[dict]]:
    """在所有转数确定的间隔上扣除周期底声并加端部淡变。"""
    output = np.array(samples, dtype=np.float64, copy=True)
    denoised = [i for i, r in enumerate(fixed_revolutions) if r is not None]
    regions: list[dict] = []

    for first_interval, last_interval in _consecutive_runs(denoised):
        start_sample = int(pulses[first_interval])
        end_sample = int(pulses[last_interval + 1])
        region_length = end_sample - start_sample

        correction = np.empty(region_length, dtype=np.float64)
        cursor = 0
        for i in range(first_interval, last_interval + 1):
            r = fixed_revolutions[i]
            if r is None:  # 连续 run 中不会出现，防御性检查
                continue
            d = int(pulses[i + 1] - pulses[i])
            correction[cursor:cursor + d] = periodic_background_at_samples(
                background, d, r)
            cursor += d

        envelope = fade_envelope(region_length, fade_samples)
        output[start_sample:end_sample] -= correction * envelope

        side = min(int(fade_samples), region_length // 2)
        regions.append({
            "first_interval": first_interval,
            "last_interval": last_interval,
            "start_sample": start_sample,
            "end_sample_exclusive": end_sample,
            "length_samples": region_length,
            "fade_in_samples": side,
            "fade_out_samples": side,
            "fade_duration_ms_each_end": (
                1000.0 * side / SAMPLE_RATE),
        })

    return output, denoised, regions


def encode_pcm16_wav(samples: np.ndarray,
                     sample_rate: int = SAMPLE_RATE) -> bytes:
    """限幅并编码为单声道 PCM16 WAV。

    解码时刻意使用 /32768，因此这里乘回 32768 可让未处理样本逐样本还原；
    正满幅 1.0 超出 PCM16 最大正值 32767，限幅到 32767。
    """
    clipped = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    pcm = np.rint(clipped * 32768.0)
    pcm = np.clip(pcm, -32768, 32767).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buffer.getvalue()
