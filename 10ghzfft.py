import serial
import numpy as np
import matplotlib.pyplot as plt
import struct
import time

# ==========================================
# CONFIGURATION
# ==========================================

PORT = "COM14"          # Change to your ESP32 COM port
BAUD_RATE = 921600

FFT_N = 512
FFT_BINS = FFT_N // 2

# Must match the Arduino sketch
MAG_SCALE = 100000.0
HOP_SIZE = 16                      # new FFT frame every HOP_SIZE output samples
SAMPLE_INTERVAL_US = 1250          # ADC poll period
DECIM = 20                         # polls averaged per output sample

# Nominal output rate: 1e6 / (1250 * 20) = 40 Hz
NOMINAL_FS = 1e6 / (SAMPLE_INTERVAL_US * DECIM)

# 10 GHz radar
WAVELENGTH = 0.03

# Fixed FFT axes (magnitudes are now correctly scaled, 10x smaller than before)
FFT_X_MIN = 0
FFT_X_MAX = 2

FFT_Y_MIN = 0
FFT_Y_MAX = 0.0075

# Spectrogram configuration
SPEC_DURATION = 120                # seconds of history shown
SPEC_FRAMES = int(round(SPEC_DURATION * NOMINAL_FS / HOP_SIZE))   # 300 frames
SPEC_FREQ_MIN = 0
SPEC_FREQ_MAX = 1

# Shifted down 20 dB to match the corrected magnitude scale
SPEC_DB_MIN = -110
SPEC_DB_MAX = -50

CHANNEL_LABELS = {
    0: "HB100 Channel 0",
    1: "HB100 Channel 1",
}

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
# MATPLOTLIB CONFIGURATION
# ==========================================

plt.ion()


def build_dashboard(title):
    """Creates one figure with the waveform/FFT/spectrogram stack and
    returns a dict holding everything that needs updating per packet,
    so each channel gets its own independent set of artists."""

    fig, (ax_wave, ax_fft, ax_spec) = plt.subplots(
        3, 1,
        figsize=(12, 10)
    )

    fig.suptitle(
        f"Live 10 GHz Doppler Radar Analyzer - {title}",
        fontsize=15
    )

    # ------------------------------------------
    # PLOT 1: RAW VOLTAGE WAVEFORM
    # ------------------------------------------

    nominal_window = (FFT_N - 1) / NOMINAL_FS

    wave_time = np.linspace(-nominal_window, 0, FFT_N)

    wave_line, = ax_wave.plot(
        wave_time,
        np.zeros(FFT_N)
    )

    ax_wave.set_title("Raw ADS1115 Voltage vs Time")
    ax_wave.set_xlabel("Time (seconds)")
    ax_wave.set_ylabel("Voltage (V)")

    ax_wave.set_xlim(-nominal_window, 0)

    ax_wave.grid(True)

    # ------------------------------------------
    # PLOT 2: LIVE FFT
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

    # ------------------------------------------
    # PLOT 3: LIVE SPECTROGRAM
    # ------------------------------------------

    spec_freqs = np.linspace(
        SPEC_FREQ_MIN,
        SPEC_FREQ_MAX,
        FFT_BINS
    )

    spec_history = np.full(
        (FFT_BINS, SPEC_FRAMES),
        SPEC_DB_MIN,
        dtype=float
    )

    nominal_span = SPEC_FRAMES * HOP_SIZE / NOMINAL_FS

    spec_image = ax_spec.imshow(
        spec_history,
        origin="lower",
        aspect="auto",
        extent=[
            -nominal_span,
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

    ax_spec.set_xlim(-nominal_span, 0)
    ax_spec.set_ylim(SPEC_FREQ_MIN, SPEC_FREQ_MAX)

    colorbar = fig.colorbar(
        spec_image,
        ax=ax_spec
    )

    colorbar.set_label("Magnitude (dBV)")

    plt.tight_layout()

    return {
        "fig": fig,
        "wave_line": wave_line,
        "fft_line": fft_line,
        "fft_info": fft_info,
        "ax_wave": ax_wave,
        "ax_fft": ax_fft,
        "ax_spec": ax_spec,
        "spec_image": spec_image,
        "spec_freqs": spec_freqs,
        "spec_history": spec_history,
    }


# One independent dashboard per HB100 channel
dashboards = {
    0: build_dashboard(CHANNEL_LABELS[0]),
    1: build_dashboard(CHANNEL_LABELS[1]),
}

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

    # Read channel id (0 or 1)
    channel_data = read_exact(1)

    if channel_data is None:
        return None

    channel_id = channel_data[0]

    if channel_id not in dashboards:
        # Unknown channel id - drop this packet rather than crash,
        # likely means we resynced mid-stream.
        return None

    # Read sampling frequency
    fs_data = read_exact(4)

    if fs_data is None:
        return None

    sample_freq = struct.unpack("<f", fs_data)[0]

    if not np.isfinite(sample_freq) or sample_freq <= 0:
        return None

    # Read 512 raw voltage samples
    raw_data = read_exact(FFT_N * 4)

    if raw_data is None:
        return None

    raw_voltage = np.frombuffer(
        raw_data,
        dtype="<f4"
    ).copy()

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

    return channel_id, sample_freq, raw_voltage, magnitude


# ==========================================
# UPDATE PLOTS FOR ONE CHANNEL
# ==========================================

def update_plots(state, sample_freq, raw_voltage, magnitude):

    # --------------------------------------
    # 1. RAW VOLTAGE WAVEFORM
    # --------------------------------------

    duration = (FFT_N - 1) / sample_freq

    wave_time = np.linspace(
        -duration,
        0,
        FFT_N
    )

    state["wave_line"].set_data(
        wave_time,
        raw_voltage
    )

    state["ax_wave"].set_xlim(-duration, 0)

    lo, hi = raw_voltage.min(), raw_voltage.max()
    pad = max(0.05 * (hi - lo), 1e-3)
    state["ax_wave"].set_ylim(lo - pad, hi + pad)

    # --------------------------------------
    # 2. FFT
    # --------------------------------------

    frequencies = (
        np.arange(FFT_BINS) * sample_freq / FFT_N
    )

    state["fft_line"].set_data(
        frequencies,
        magnitude
    )

    # Find dominant frequency, excluding DC
    idx = np.where((frequencies >= 0.1) & (frequencies <= 0.8))[0]

    if len(idx) > 0:
        peak_index = idx[np.argmax(magnitude[idx])]
        peak_freq = frequencies[peak_index]
        peak_mag = magnitude[peak_index]

        # Calculate radial velocity
        velocity = peak_freq * WAVELENGTH / 2

        state["fft_info"].set_text(
            f"Sampling rate: {sample_freq:.1f} Hz\n"
            f"Peak frequency: {peak_freq:.2f} Hz\n"
            f"Peak magnitude: {peak_mag:.5f} V\n"
            f"Radial velocity: {velocity:.4f} m/s"
        )

    # --------------------------------------
    # 3. SPECTROGRAM
    # --------------------------------------

    # Interpolate spectrum onto fixed frequency axis
    interpolated = np.interp(
        state["spec_freqs"],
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
    state["spec_history"][:, :-1] = state["spec_history"][:, 1:]

    # Add newest FFT at the right side
    state["spec_history"][:, -1] = magnitude_db

    # Update spectrogram image
    state["spec_image"].set_data(state["spec_history"])

    # Time axis from the measured rate and hop size
    frame_period = HOP_SIZE / sample_freq      # seconds between frames
    span = SPEC_FRAMES * frame_period

    state["spec_image"].set_extent([
        -span,
        0,
        SPEC_FREQ_MIN,
        SPEC_FREQ_MAX
    ])

    state["ax_spec"].set_xlim(-span, 0)

    # --------------------------------------
    # REFRESH DISPLAY
    # --------------------------------------

    state["fig"].canvas.draw_idle()
    state["fig"].canvas.flush_events()


# ==========================================
# MAIN LIVE LOOP
# ==========================================

packet_counts = {0: 0, 1: 0}


def any_window_open():
    return any(
        plt.fignum_exists(state["fig"].number)
        for state in dashboards.values()
    )


try:

    while any_window_open():

        packet = receive_packet()

        if packet is None:
            plt.pause(0.001)
            continue

        channel_id, sample_freq, raw_voltage, magnitude = packet

        update_plots(
            dashboards[channel_id],
            sample_freq,
            raw_voltage,
            magnitude
        )

        packet_counts[channel_id] += 1

        if packet_counts[channel_id] % 25 == 0:
            print(
                f"[{CHANNEL_LABELS[channel_id]}] "
                f"Received {packet_counts[channel_id]} FFT frames | "
                f"Sample rate: {sample_freq:.1f} Hz"
            )

        plt.pause(0.001)

except KeyboardInterrupt:

    print("\nStopping radar visualization...")

finally:

    ser.close()
    plt.close("all")
