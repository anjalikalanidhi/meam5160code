import serial
import numpy as np
import matplotlib.pyplot as plt
import struct
import time
from collections import deque

# ==========================================
# CONFIGURATION
# ==========================================

PORT = "COM5"          # Change to your ESP32 COM port
BAUD_RATE = 921600

FFT_N = 512
FFT_BINS = FFT_N // 2

MAG_SCALE = 10000.0

# 10 GHz radar
WAVELENGTH = 0.03

# Fixed FFT axes
FFT_X_MIN = 0
FFT_X_MAX = 1

FFT_Y_MIN = 0
FFT_Y_MAX = 0.02

# Spectrogram configuration
SPEC_DURATION = 120         # Seconds shown on the time axis
SPEC_FRAMES = 190           # Number of FFT frames kept in history
SPEC_FREQ_MIN = 0
SPEC_FREQ_MAX = 0.6

SPEC_DB_MIN = -90
SPEC_DB_MAX = -30

# Breathing detection
MAX_FREQ = 1.5
BREATH_BAND = (0.15, 1)     # Hz (~9-36 breaths/min)
NOISE_BAND = (1.1, 1.5)       # Hz, reference floor (no breathing energy)
ANALYSIS_SECONDS = 40         # window averaged and tested
BASELINE_SECONDS = 300        # how far back the comparison period reaches
MIN_BASELINE_SECONDS = 60     # baseline needed before judging
Z_DETECT = 4.0                # deviations above baseline to declare
Z_CLEAR = 2.0                 # drop below this to clear (hysteresis)
# ==========================================
# SERIAL CONFIGURATION
# ==========================================

ser = serial.Serial(
    PORT,
    BAUD_RATE,
    timeout=1
)

time.sleep(2)

ser.reset_input_buffer()

print(f"Connected to ESP32 on {PORT}")
print("Waiting for radar data...")

# ==========================================
# BREATHING DETECTOR
# ==========================================

class BreathingDetector:
    def __init__(self):
        self.recent = deque()    # (time, ratio, band_spectrum), analysis window
        self.base = deque()      # (time, ratio), comparison period
        self.grid = np.linspace(BREATH_BAND[0], BREATH_BAND[1], 40)
        self.detected = False
        self.rate_hz = None

    def update(self, freqs, mag, now):
        b = (freqs >= BREATH_BAND[0]) & (freqs <= BREATH_BAND[1])
        n = (freqs >= NOISE_BAND[0]) & (freqs <= NOISE_BAND[1])

        # Band power relative to the same frame's noise floor
        ratio = np.mean(mag[b] ** 2) / (np.mean(mag[n] ** 2) + 1e-12)
        spec = np.interp(self.grid, freqs, mag)
        self.recent.append((now, ratio, spec))

        # Frames leaving the analysis window become baseline,
        # but only if nothing was detected (keeps a person out of it)
        while now - self.recent[0][0] > ANALYSIS_SECONDS:
            t, r, _ = self.recent.popleft()
            if not self.detected:
                self.base.append((t, r))
        while self.base and now - self.base[0][0] > BASELINE_SECONDS:
            self.base.popleft()

        window_full = now - self.recent[0][0] >= 0.9 * ANALYSIS_SECONDS
        base_ready = (
            len(self.base) > 1
            and self.base[-1][0] - self.base[0][0] >= MIN_BASELINE_SECONDS
        )
        if not (window_full and base_ready):
            return "ANALYZING", 0.0

        cur = np.mean([r[1] for r in self.recent])
        base = np.array([r[1] for r in self.base])
        med = np.median(base)
        mad = 1.4826 * np.median(np.abs(base - med)) + 1e-9
        z = (cur - med) / mad

        self.detected = z > (Z_CLEAR if self.detected else Z_DETECT)

        if self.detected:
            avg_spec = np.mean([r[2] for r in self.recent], axis=0)
            self.rate_hz = self.grid[np.argmax(avg_spec)]
        else:
            self.rate_hz = None

        return ("DETECTED" if self.detected else "NONE"), z


detector = BreathingDetector()

# ==========================================
# MATPLOTLIB CONFIGURATION
# ==========================================

plt.ion()

fig, (ax_fft, ax_spec) = plt.subplots(
    2, 1,
    figsize=(12, 8)
)

fig.suptitle(
    "Live 10 GHz Doppler Radar Analyzer",
    fontsize=15
)

# ------------------------------------------
# PLOT 1: LIVE FFT
# ------------------------------------------

frequencies = np.zeros(FFT_BINS)
magnitudes = np.zeros(FFT_BINS)

fft_line, = ax_fft.plot(
    frequencies,
    magnitudes
)

ax_fft.set_title("Live Doppler FFT")
ax_fft.set_xlabel("Frequency (Hz)")
ax_fft.set_ylabel("Magnitude (V)")

ax_fft.set_xlim(FFT_X_MIN, FFT_X_MAX)
ax_fft.set_ylim(FFT_Y_MIN, FFT_Y_MAX)

ax_fft.grid(True)

fft_info = ax_fft.text(
    0.02,
    0.95,
    "",
    transform=ax_fft.transAxes,
    verticalalignment="top",
    fontsize=10
)

status_box = ax_fft.text(
    0.98, 0.95, "",
    transform=ax_fft.transAxes,
    ha="right", va="top",
    fontsize=16, fontweight="bold",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.9)
)
last_state = None

# ------------------------------------------
# PLOT 2: LIVE SPECTROGRAM
# ------------------------------------------

spec_freqs = np.linspace(
    SPEC_FREQ_MIN,
    SPEC_FREQ_MAX,
    FFT_BINS
)

# Rows = frequency bins
# Columns = successive FFT frames

spec_history = np.full(
    (FFT_BINS, SPEC_FRAMES),
    SPEC_DB_MIN
)

spec_image = ax_spec.imshow(
    spec_history,
    origin="lower",
    aspect="auto",
    extent=[
        -SPEC_DURATION,
        0,
        SPEC_FREQ_MIN,
        SPEC_FREQ_MAX
    ],
    vmin=SPEC_DB_MIN,
    vmax=SPEC_DB_MAX,
    cmap="inferno",
    interpolation="nearest"
)

ax_spec.set_title("Live Doppler Spectrogram")
ax_spec.set_xlabel("Time (seconds ago)")
ax_spec.set_ylabel("Frequency (Hz)")

ax_spec.set_xlim(-SPEC_DURATION, 0)
ax_spec.set_ylim(SPEC_FREQ_MIN, SPEC_FREQ_MAX)

colorbar = fig.colorbar(
    spec_image,
    ax=ax_spec
)

colorbar.set_label("Magnitude (dBV)")

plt.tight_layout()

# ==========================================
# SERIAL BYTE READING
# ==========================================

def read_exact(num_bytes):

    data = bytearray()

    while len(data) < num_bytes:

        chunk = ser.read(num_bytes - len(data))

        if not chunk:
            return None

        data.extend(chunk)

    return data


# ==========================================
# RECEIVE ONE COMPLETE FFT PACKET
# ==========================================

def receive_packet():

    # Find synchronization marker AA 55
    previous = None

    while True:

        current = ser.read(1)

        if not current:
            return None

        current = current[0]

        if previous == 0xAA and current == 0x55:
            break

        previous = current

    # Read sampling frequency
    fs_data = read_exact(4)

    if fs_data is None:
        return None

    sample_freq = struct.unpack("<f", fs_data)[0]

    if not np.isfinite(sample_freq) or sample_freq <= 0:
        return None

    # Read 512 raw voltage samples (discarded, but must be consumed
    # to keep the stream in sync)
    raw_data = read_exact(FFT_N * 4)

    if raw_data is None:
        return None

    # Read 256 FFT magnitudes
    magnitude_data = read_exact(FFT_BINS * 2)

    if magnitude_data is None:
        return None

    raw_magnitudes = np.frombuffer(
        magnitude_data,
        dtype="<u2"
    )

    magnitude = (
        raw_magnitudes.astype(float) / MAG_SCALE
    )

    return sample_freq, magnitude


# ==========================================
# UPDATE PLOTS
# ==========================================

def update_plots(sample_freq, magnitude):

    global spec_history, last_state

    # --------------------------------------
    # 1. FFT
    # --------------------------------------

    frequencies = (
        np.arange(FFT_BINS) * sample_freq / FFT_N
    )

    keep = frequencies <= MAX_FREQ
    frequencies = frequencies[keep]
    magnitude = magnitude[keep]

    fft_line.set_data(
        frequencies,
        magnitude
    )

    # Find dominant frequency within the breathing band
    idx = np.where(
        (frequencies >= BREATH_BAND[0]) & (frequencies <= BREATH_BAND[1])
    )[0]
    peak_index = idx[np.argmax(magnitude[idx])]
    peak_freq = frequencies[peak_index]
    peak_mag = magnitude[peak_index]

    # Calculate radial velocity
    velocity = peak_freq * WAVELENGTH / 2

    fft_info.set_text(
        f"Sampling rate: {sample_freq:.1f} Hz\n"
        f"Peak frequency: {peak_freq:.2f} Hz\n"
        f"Peak magnitude: {peak_mag:.5f} V\n"
        f"Radial velocity: {velocity:.4f} m/s"
    )

    # --------------------------------------
    # 2. BREATHING DETECTION
    # --------------------------------------

    state, z = detector.update(frequencies, magnitude, time.time())

    if state == "ANALYZING":
        status_box.set_text("ANALYZING...")
        status_box.set_color("gray")
    elif state == "DETECTED":
        status_box.set_text(
            f"BREATHING DETECTED\n"
            f"{detector.rate_hz * 60:.0f} breaths/min\nz = {z:.1f}"
        )
        status_box.set_color("red")
    else:
        status_box.set_text(f"No breathing signal\nz = {z:.1f}")
        status_box.set_color("green")

    if state != "ANALYZING" and state != last_state:
        print("Breathing detected" if state == "DETECTED" else "No breathing signal")
        last_state = state

    # --------------------------------------
    # 3. SPECTROGRAM
    # --------------------------------------

    # Interpolate spectrum onto fixed frequency axis
    interpolated = np.interp(
        spec_freqs,
        frequencies,
        magnitude,
        left=0,
        right=0
    )

    # Convert voltage magnitude to dBV
    magnitude_db = 20 * np.log10(
        np.maximum(interpolated, 1e-8)
    )

    # Shift history left by one frame
    spec_history[:, :-1] = spec_history[:, 1:]

    # Add newest FFT at the right side
    spec_history[:, -1] = magnitude_db

    # Update spectrogram image
    spec_image.set_data(spec_history)

    # --------------------------------------
    # REFRESH DISPLAY
    # --------------------------------------

    fig.canvas.draw_idle()
    fig.canvas.flush_events()


# ==========================================
# MAIN LIVE LOOP
# ==========================================

packet_count = 0

try:

    while plt.fignum_exists(fig.number):

        packet = receive_packet()

        if packet is None:
            plt.pause(0.001)
            continue

        sample_freq, magnitude = packet

        update_plots(
            sample_freq,
            magnitude
        )

        packet_count += 1

        if packet_count % 25 == 0:
            print(
                f"Received {packet_count} FFT frames | "
                f"Sample rate: {sample_freq:.1f} Hz"
            )

        plt.pause(0.001)

except KeyboardInterrupt:

    print("\nStopping radar visualization...")

finally:

    ser.close()
    plt.close("all")
