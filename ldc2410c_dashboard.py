
import serial
import threading
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.signal import butter, sosfiltfilt

# ============================================================
# SETTINGS
# ============================================================

COM_PORT = "COM4"
BAUD_RATE = 921600

# Select which signal to analyze in the bottom three plots
SELECT_CHANNEL = "stationary"  # "stationary" or "moving"
SELECT_GATE = 2                # Gates 0 through 8

BREATH_LOW = 0.1
BREATH_HIGH = 0.5

HISTORY_SECONDS = 120
FFT_SECONDS = 60

# Signal quality thresholds
MIN_SIGNAL_STD = 0.5
MIN_SIGNAL_RANGE = 2.0
MAX_SATURATED_FRACTION = 0.80

HEADER = bytes([0xF4, 0xF3, 0xF2, 0xF1])
FOOTER = bytes([0xF8, 0xF7, 0xF6, 0xF5])

data_history = deque(maxlen=10000)
data_lock = threading.Lock()

connection_status = "Connecting..."
frames_received = 0


# ============================================================
# RADAR FRAME PARSER
# ============================================================

class LD2410Parser:

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, incoming):

        self.buffer.extend(incoming)
        results = []

        while True:

            start = self.buffer.find(HEADER)

            if start < 0:
                self.buffer = self.buffer[-3:]
                break

            if start > 0:
                del self.buffer[:start]

            if len(self.buffer) < 6:
                break

            payload_length = (
                self.buffer[4] |
                (self.buffer[5] << 8)
            )

            total_length = 6 + payload_length + 4

            if len(self.buffer) < total_length:
                break

            footer_start = 6 + payload_length

            if self.buffer[footer_start:footer_start + 4] != FOOTER:
                del self.buffer[0]
                continue

            payload = bytes(self.buffer[6:footer_start])
            del self.buffer[:total_length]

            frame = self.decode(payload)

            if frame is not None:
                results.append(frame)

        return results

    @staticmethod
    def decode(p):

        if len(p) < 35:
            return None

        if p[0] != 0x01 or p[1] != 0xAA:
            return None

        if p[33] != 0x55 or p[34] != 0x00:
            return None

        return {
            "time": time.monotonic(),

            "state": p[2],

            "moving_distance": p[3] | (p[4] << 8),
            "moving_energy": p[5],

            "stationary_distance": p[6] | (p[7] << 8),
            "stationary_energy": p[8],

            "detection_distance": p[9] | (p[10] << 8),

            "max_moving_gate": p[11],
            "max_stationary_gate": p[12],

            "moving_gates": list(p[13:22]),
            "stationary_gates": list(p[22:31])
        }


# ============================================================
# SERIAL THREAD
# ============================================================

def serial_reader():

    global connection_status, frames_received

    parser = LD2410Parser()

    try:

        radar = serial.Serial(
            COM_PORT,
            BAUD_RATE,
            timeout=0.1
        )

        connection_status = f"Connected: {COM_PORT}"
        print(connection_status)

        while True:

            incoming = radar.read(512)

            if not incoming:
                continue

            frames = parser.feed(incoming)

            for frame in frames:

                with data_lock:
                    data_history.append(frame)

                frames_received += 1

    except Exception as e:
        connection_status = f"Serial error: {e}"
        print(connection_status)


threading.Thread(
    target=serial_reader,
    daemon=True
).start()


# ============================================================
# FIGURE LAYOUT
# ============================================================

plt.style.use("dark_background")

fig, axes = plt.subplots(
    3, 2,
    figsize=(16, 11)
)

fig.canvas.manager.set_window_title(
    "LD2410C Breathing Monitor"
)

fig.suptitle(
    "LD2410C — Engineering Mode Analysis",
    fontsize=18,
    fontweight="bold"
)

ax_bars = axes[0, 0]
ax_moving = axes[0, 1]
ax_stationary = axes[1, 0]
ax_raw = axes[1, 1]
ax_filtered = axes[2, 0]
ax_fft = axes[2, 1]


# ============================================================
# 1. LIVE ENERGY BARS
# ============================================================

gates = np.arange(9)

moving_bars = ax_bars.bar(
    gates - 0.2,
    np.zeros(9),
    width=0.4,
    label="Moving"
)

stationary_bars = ax_bars.bar(
    gates + 0.2,
    np.zeros(9),
    width=0.4,
    label="Stationary"
)

ax_bars.set_title("Live Distance Gate Energy")
ax_bars.set_xlabel("Distance Gate")
ax_bars.set_ylabel("Energy (0–100)")
ax_bars.set_xticks(gates)
ax_bars.set_ylim(0, 110)
ax_bars.legend()
ax_bars.grid(alpha=0.2)


# ============================================================
# 2. ALL MOVING GATE HISTORIES
# ============================================================

moving_lines = []

for i in range(9):

    line, = ax_moving.plot(
        [],
        [],
        label=f"Gate {i}"
    )

    moving_lines.append(line)

ax_moving.set_title("Moving Energy — All Nine Gates")
ax_moving.set_xlabel("Time (seconds)")
ax_moving.set_ylabel("Energy")
ax_moving.set_xlim(-HISTORY_SECONDS, 0)
ax_moving.set_ylim(-5, 105)
ax_moving.legend(ncol=3, fontsize=8)
ax_moving.grid(alpha=0.2)


# ============================================================
# 3. ALL STATIONARY GATE HISTORIES
# ============================================================

stationary_lines = []

for i in range(9):

    line, = ax_stationary.plot(
        [],
        [],
        label=f"Gate {i}"
    )

    stationary_lines.append(line)

ax_stationary.set_title("Stationary Energy — All Nine Gates")
ax_stationary.set_xlabel("Time (seconds)")
ax_stationary.set_ylabel("Energy")
ax_stationary.set_xlim(-HISTORY_SECONDS, 0)
ax_stationary.set_ylim(-5, 105)
ax_stationary.legend(ncol=3, fontsize=8)
ax_stationary.grid(alpha=0.2)


# ============================================================
# 4. SELECTED RAW SIGNAL
# ============================================================

raw_line, = ax_raw.plot([], [])

ax_raw.set_title(
    f"Raw Signal: {SELECT_CHANNEL.title()} Gate {SELECT_GATE}"
)
ax_raw.set_xlabel("Time (seconds)")
ax_raw.set_ylabel("Energy")
ax_raw.set_xlim(-HISTORY_SECONDS, 0)
ax_raw.set_ylim(-5, 105)
ax_raw.grid(alpha=0.2)


# ============================================================
# 5. FILTERED SIGNAL
# ============================================================

filtered_line, = ax_filtered.plot([], [])

ax_filtered.set_title(
    f"Breathing Band: {BREATH_LOW}–{BREATH_HIGH} Hz"
)
ax_filtered.set_xlabel("Time (seconds)")
ax_filtered.set_ylabel("Filtered energy")
ax_filtered.grid(alpha=0.2)


# ============================================================
# 6. FFT
# ============================================================

fft_line, = ax_fft.plot([], [])

ax_fft.set_title("Breathing Frequency Spectrum")
ax_fft.set_xlabel("Frequency (Hz)")
ax_fft.set_ylabel("Magnitude")
ax_fft.set_xlim(0, 0.6)
ax_fft.grid(alpha=0.2)


status_text = fig.text(
    0.5,
    0.012,
    "Waiting for radar data...",
    ha="center",
    fontsize=9
)


# ============================================================
# DASHBOARD UPDATE
# ============================================================

def update_dashboard(_):

    with data_lock:
        samples = list(data_history)

    if len(samples) < 2:

        status_text.set_text(
            f"{connection_status} | Waiting for radar data..."
        )

        return

    latest = samples[-1]
    now = latest["time"]

    # --------------------------------------------------------
    # LIVE ENERGY BARS
    # --------------------------------------------------------

    for i in range(9):

        moving_bars[i].set_height(
            latest["moving_gates"][i]
        )

        stationary_bars[i].set_height(
            latest["stationary_gates"][i]
        )

    # --------------------------------------------------------
    # BUILD HISTORY
    # --------------------------------------------------------

    recent = [
        s for s in samples
        if now - s["time"] <= HISTORY_SECONDS
    ]

    timestamps = np.array([
        s["time"] for s in recent
    ])

    relative_time = timestamps - now

    # --------------------------------------------------------
    # PLOT ALL 18 GATE HISTORIES
    # --------------------------------------------------------

    for i in range(9):

        moving_values = [
            s["moving_gates"][i]
            for s in recent
        ]

        stationary_values = [
            s["stationary_gates"][i]
            for s in recent
        ]

        moving_lines[i].set_data(
            relative_time,
            moving_values
        )

        stationary_lines[i].set_data(
            relative_time,
            stationary_values
        )

    # --------------------------------------------------------
    # SELECT CHANNEL AND GATE
    # --------------------------------------------------------

    if SELECT_CHANNEL.lower() == "moving":

        energies = np.array([
            s["moving_gates"][SELECT_GATE]
            for s in recent
        ], dtype=float)

    else:

        energies = np.array([
            s["stationary_gates"][SELECT_GATE]
            for s in recent
        ], dtype=float)

    raw_line.set_data(
        relative_time,
        energies
    )

    # --------------------------------------------------------
    # CHECK TARGET PRESENCE
    # --------------------------------------------------------

    state_names = {
        0: "No target",
        1: "Moving",
        2: "Stationary",
        3: "Moving + stationary"
    }

    state = latest["state"]

    target_present = state in (1, 2, 3)

    # --------------------------------------------------------
    # CHECK SAMPLE RATE
    # --------------------------------------------------------

    if len(timestamps) < 50:

        status_text.set_text(
            f"{connection_status} | Collecting data..."
        )

        return

    dt = np.diff(timestamps)
    valid_dt = dt[dt > 0]

    if len(valid_dt) == 0:
        return

    sample_rate = 1.0 / np.median(valid_dt)

    if sample_rate <= 2 * BREATH_HIGH:

        status_text.set_text(
            f"Sampling rate too low: {sample_rate:.2f} Hz"
        )

        return

    # --------------------------------------------------------
    # UNIFORM RESAMPLING
    # --------------------------------------------------------

    uniform_time = np.arange(
        timestamps[0],
        timestamps[-1],
        1.0 / sample_rate
    )

    if len(uniform_time) < 50:
        return

    uniform_energy = np.interp(
        uniform_time,
        timestamps,
        energies
    )

    # --------------------------------------------------------
    # SELECT FFT WINDOW
    # --------------------------------------------------------

    fft_samples = int(FFT_SECONDS * sample_rate)

    if len(uniform_energy) < fft_samples:

        status_text.set_text(
            f"{connection_status} | "
            f"Collecting FFT window: "
            f"{len(uniform_energy) / sample_rate:.1f}/"
            f"{FFT_SECONDS} s"
        )

        return

    signal = uniform_energy[-fft_samples:]

    signal_time = (
        uniform_time[-fft_samples:] - now
    )

    raw_line.set_data(
        signal_time,
        signal
    )

    # --------------------------------------------------------
    # SIGNAL QUALITY CHECK
    # --------------------------------------------------------

    signal_std = np.std(signal)
    signal_range = np.ptp(signal)

    saturated_fraction = np.mean(
        (signal >= 98) | (signal <= 2)
    )

    usable_signal = (
        target_present
        and signal_std >= MIN_SIGNAL_STD
        and signal_range >= MIN_SIGNAL_RANGE
        and saturated_fraction < MAX_SATURATED_FRACTION
    )

    if not usable_signal:

        filtered_line.set_data([], [])
        fft_line.set_data([], [])

        ax_filtered.set_title(
            "Breathing Band — No usable breathing signal"
        )

        ax_fft.set_title(
            "FFT — No usable breathing signal"
        )

        reasons = []

        if not target_present:
            reasons.append("No target")

        if signal_std < MIN_SIGNAL_STD:
            reasons.append("Low variation")

        if signal_range < MIN_SIGNAL_RANGE:
            reasons.append("Nearly constant")

        if saturated_fraction >= MAX_SATURATED_FRACTION:
            reasons.append("Saturated")

        status_text.set_text(
            f"{connection_status} | "
            f"State: {state_names.get(state, 'Unknown')} | "
            f"Gate {SELECT_GATE} std={signal_std:.2f} | "
            f"Quality: {', '.join(reasons)}"
        )

        return

    # --------------------------------------------------------
    # BREATHING BANDPASS FILTER
    # --------------------------------------------------------

    try:

        sos = butter(
            3,
            [BREATH_LOW, BREATH_HIGH],
            btype="bandpass",
            fs=sample_rate,
            output="sos"
        )

        filtered = sosfiltfilt(
            sos,
            signal
        )

    except ValueError:
        return

    filtered_line.set_data(
        signal_time,
        filtered
    )

    filtered_amplitude = max(
        np.max(np.abs(filtered)),
        0.01
    )

    ax_filtered.set_xlim(
        -FFT_SECONDS,
        0
    )

    ax_filtered.set_ylim(
        -1.2 * filtered_amplitude,
        1.2 * filtered_amplitude
    )

    ax_filtered.set_title(
        "Filtered Signal — 0.1–0.5 Hz"
    )

    # --------------------------------------------------------
    # FFT
    # --------------------------------------------------------

    signal_demeaned = filtered - np.mean(filtered)

    window = np.hanning(len(signal_demeaned))

    spectrum = np.abs(
        np.fft.rfft(signal_demeaned * window)
    )

    frequencies = np.fft.rfftfreq(
        len(signal_demeaned),
        d=1.0 / sample_rate
    )

    mask = (
        (frequencies >= BREATH_LOW)
        & (frequencies <= BREATH_HIGH)
    )

    if not np.any(mask):
        return

    breath_freq = frequencies[mask]
    breath_spectrum = spectrum[mask]

    fft_line.set_data(
        breath_freq,
        breath_spectrum
    )

    ax_fft.set_xlim(0, 0.6)
    ax_fft.set_ylim(
        0,
        max(np.max(breath_spectrum) * 1.2, 0.01)
    )

    peak_index = np.argmax(breath_spectrum)

    peak_frequency = breath_freq[peak_index]
    breaths_per_minute = peak_frequency * 60

    ax_fft.set_title(
        f"Candidate Peak: {peak_frequency:.3f} Hz "
        f"({breaths_per_minute:.1f} breaths/min)"
    )

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    status_text.set_text(
        f"{connection_status} | "
        f"Frames: {frames_received} | "
        f"State: {state_names.get(state, 'Unknown')} | "
        f"Moving: {latest['moving_distance']} cm | "
        f"Stationary: {latest['stationary_distance']} cm | "
        f"Sample rate: {sample_rate:.1f} Hz | "
        f"Gate std: {signal_std:.2f} | "
        f"Candidate: {breaths_per_minute:.1f} breaths/min"
    )


# ============================================================
# RUN DASHBOARD
# ============================================================

animation = FuncAnimation(
    fig,
    update_dashboard,
    interval=200,
    cache_frame_data=False
)

plt.tight_layout(rect=[0, 0.04, 1, 0.96])

plt.show()
