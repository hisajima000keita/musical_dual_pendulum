"""
Spring Double Pendulum Music Generator

This script simulates a spring double pendulum and converts its motion into
music.

Mapping:
- Relative pendulum angle -> Pitch (Circle of Fifths)
- Spring length -> Note duration

Outputs:
- WAV audio
- MIDI file
- GIF animation
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp
from scipy.io.wavfile import write
import random

# ==========================================================
# Configuration
# ==========================================================

FRAME_DIR = FRAME_DIR

OUTPUT_WAV = OUTPUT_WAV
OUTPUT_MIDI = OUTPUT_MIDI
OUTPUT_GIF = OUTPUT_GIF

RANDOM_SEED = None

if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED)


# =========================================
# 保存フォルダ
# =========================================

# Create output directory for captured frames
os.makedirs(FRAME_DIR, exist_ok=True)

# =========================================
# スケール
# =========================================

MAJOR_SCALE = [
    "C", "Db", "D", "Eb", "E", "F",
    "Gb", "G", "Ab", "A", "Bb", "B"
]

# =========================================
# Cメジャーダイアトニック
# =========================================

C_MAJOR_NOTES = {
    "C", "D", "E", "F", "G", "A", "B"
}

# =========================================
# ノート → MIDI
# =========================================

NOTE_TO_MIDI = {
    "C": 60,
    "Db": 61,
    "D": 62,
    "Eb": 63,
    "E": 64,
    "F": 65,
    "Gb": 66,
    "G": 67,
    "Ab": 68,
    "A": 69,
    "Bb": 70,
    "B": 71,
}

# =========================================
# MIDI → 周波数
# =========================================

def midi_to_freq(midi):
    return 440.0 * (2 ** ((midi - 69) / 12))

# =========================================
# 単音
# =========================================

def major_chord(root_midi):
    return [root_midi]

# =========================================
# 波形生成
# =========================================

def generate_tone(freqs, duration=1.0, sr=44100):

    t = np.linspace(
        0,
        duration,
        int(sr * duration),
        False
    )

    # 休符
    if len(freqs) == 0:
        return np.zeros_like(t)

    wave = np.zeros_like(t)

    for f in freqs:
        wave += np.sin(2 * np.pi * f * t)

    wave /= len(freqs)

    fade = int(sr * 0.01)

    wave[:fade] *= np.linspace(0, 1, fade)
    wave[-fade:] *= np.linspace(1, 0, fade)

    return wave * 0.2

# =========================================
# 五度圏変換
# =========================================

def angle_to_chord(delta_deg):

    theta = (delta_deg + 180.0) % 360

    sector = int(theta // 30)

    angle = int(((-sector * 7) + 6) % 12)

    root_note = MAJOR_SCALE[angle]

    # ノンダイアトニックは休符
    if root_note not in C_MAJOR_NOTES:
        return "REST", []

    root_midi = NOTE_TO_MIDI[root_note]

    chord_midis = major_chord(root_midi)

    freqs = [
        midi_to_freq(m)
        for m in chord_midis
    ]

    return root_note, freqs

# =========================================
# パラメータ
# =========================================

g = 9.81

m1 = 1.0
m2 = 1.0

L1 = 1.0

# =========================================
# ばね
# =========================================

k = 20.0           # ばね定数
r0 = 1.0           # 自然長

# =========================================
# 空気抵抗
# =========================================

damping = 0.05

# =========================================
# 初期条件
# =========================================

# 上の振り子
theta1_0 = 0.0
omega1_0 = 4.0 + random.random()

# 下の振り子
theta2_0 = 0.0
omega2_0 = 1.0 + random.random()

# ばね長
r_0 = 1.5
vr_0 = 0.0

# 状態ベクトル
# [theta1, omega1, theta2, omega2, r, vr]

y0 = [
    theta1_0,
    omega1_0,
    theta2_0,
    omega2_0,
    r_0,
    vr_0
]

# =========================================
# サンプリング間隔
# =========================================

sample_interval = 0.5

# =========================================
# 運動方程式
# =========================================

def derivatives(t, y):

    theta1, omega1, theta2, omega2, r, vr = y

    # -------------------------------------
    # 上の振り子
    # -------------------------------------

    domega1 = (
        -g / L1 * np.sin(theta1)
        - damping * omega1
    )

    # -------------------------------------
    # 下の振り子角度
    # -------------------------------------

    domega2 = (
        -g / r * np.sin(theta2)
        - 2 * vr * omega2 / r
        - damping * omega2
    )

    # -------------------------------------
    # ばね伸縮
    # -------------------------------------

    dvr = (
        r * omega2**2
        - k / m2 * (r - r0)
        + g * np.cos(theta2)
        - damping * vr
    )

    return [
        omega1,
        domega1,
        omega2,
        domega2,
        vr,
        dvr
    ]

# =========================================
# シミュレーション
# =========================================

t_max = 30

dt = 0.02

t_eval = np.arange(0, t_max, dt)

sol = solve_ivp(
    derivatives,
    [0, t_max],
    y0,
    t_eval=t_eval,
    rtol=1e-10,
    atol=1e-10
)

# =========================================
# 解取得
# =========================================

theta1 = sol.y[0]
theta2 = sol.y[2]

r = sol.y[4]

# =========================================
# 座標変換
# =========================================

x1 = L1 * np.sin(theta1)
y1 = -L1 * np.cos(theta1)

x2 = x1 + r * np.sin(theta2)
y2 = y1 - r * np.cos(theta2)

# =========================================
# MIDI出力追加
# =========================================

from mido import Message, MidiFile, MidiTrack

# =========================================
# MIDI作成
# =========================================

mid = MidiFile()

track = MidiTrack()

mid.tracks.append(track)

# =========================================
# テンポ設定
# =========================================

ticks_per_beat = mid.ticks_per_beat

BPM = 120

# 1秒 -> tick 変換
ticks_per_second = (
    ticks_per_beat * BPM / 60
)

# =========================================
# 音生成ループ
# =========================================

sr = 44100

full_audio = np.array([], dtype=np.float32)

sample_times = np.arange(
    0,
    t_max,
    sample_interval
)

MIN_DURATION = 0.1
MAX_DURATION = 2.0

r_min = np.min(r)
r_max = np.max(r)

print("===== chord generation =====")

for i, t in enumerate(sample_times):

    idx = int(t / dt)

    # -------------------------------------
    # delta角
    # -------------------------------------

    delta = theta2[idx] - theta1[idx]

    delta_deg = np.degrees(delta)

    # -------------------------------------
    # 音高
    # -------------------------------------

    chord_name, freqs = angle_to_chord(delta_deg)

    # -------------------------------------
    # ばね長
    # -------------------------------------

    r_now = r[idx]

    # -------------------------------------
    # 正規化
    # -------------------------------------

    if abs(r_max - r_min) < 1e-8:
        r_norm = 0.5
    else:
        r_norm = (
            (r_now - r_min)
            / (r_max - r_min)
        )

    # -------------------------------------
    # 音長
    # -------------------------------------

    duration = (
        MIN_DURATION
        + (MAX_DURATION - MIN_DURATION)
        * r_norm
    )

    print(
        f"time={t:.2f}s | "
        f"note={chord_name} | "
        f"spring={r_now:.3f} | "
        f"duration={duration:.3f}s"
    )

    # =====================================
    # WAV生成
    # =====================================

    wave = generate_tone(
        freqs,
        duration,
        sr
    )

    full_audio = np.concatenate([
        full_audio,
        wave
    ])

    # =====================================
    # MIDI生成
    # =====================================

    if chord_name != "REST":

        midi_note = NOTE_TO_MIDI[chord_name]

        duration_ticks = int(
            duration * ticks_per_second
        )

        velocity = 80

        # note on
        track.append(
            Message(
                'note_on',
                note=midi_note,
                velocity=velocity,
                time=0
            )
        )

        # note off
        track.append(
            Message(
                'note_off',
                note=midi_note,
                velocity=0,
                time=duration_ticks
            )
        )

# =========================================
# WAV保存
# =========================================

full_audio_int16 = np.int16(
    full_audio * 32767
)

write(
    OUTPUT_WAV,
    sr,
    full_audio_int16
)

print("saved: output_penduram_v2.wav")

# =========================================
# MIDI保存
# =========================================

mid.save(OUTPUT_MIDI)

print("saved: output_penduram_v2.mid")

# =========================================
# アニメーション
# =========================================

fig, ax = plt.subplots(figsize=(6, 6))

ax.set_xlim(-4, 4)
ax.set_ylim(-4, 2)

ax.set_aspect('equal')

line1, = ax.plot([], [], 'o-', lw=3)
line2, = ax.plot([], [], lw=2)

trail, = ax.plot([], [], lw=1)

trail_x = []
trail_y = []

def update(frame):

    trail_x.append(x2[frame])
    trail_y.append(y2[frame])

    line1.set_data(
        [0, x1[frame]],
        [0, y1[frame]]
    )

    line2.set_data(
        [x1[frame], x2[frame]],
        [y1[frame], y2[frame]]
    )

    trail.set_data(
        trail_x,
        trail_y
    )

    return line1, line2, trail

ani = FuncAnimation(
    fig,
    update,
    frames=len(t_eval),
    interval=20,
    blit=True
)

ani.save(
    OUTPUT_GIF,
    writer="pillow",
    fps=30
)

print("saved: spring_double_pendulum.gif")