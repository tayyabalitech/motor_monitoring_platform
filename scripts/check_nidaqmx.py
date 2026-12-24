"""Bench-check script for NI cDAQ-9174 + NI 9234 via nidaqmx.

Checks:
1. NI-DAQmx driver version and connected (or simulated) devices.
2. Presence of cDAQ1Mod1/ai0, cDAQ1Mod1/ai1, and cDAQ1Mod1/ai2.
3. Short 2.0 s capture at 25,600 Hz (51,200 samples/channel), checking shape, NaNs, and basic stats.
"""

import sys
import numpy as np
import nidaqmx
from nidaqmx.constants import AcquisitionType, Coupling, ExcitationSource

DEVICE_MODULE = "cDAQ1Mod1"
CHANNELS = [f"{DEVICE_MODULE}/ai0", f"{DEVICE_MODULE}/ai1", f"{DEVICE_MODULE}/ai2"]
SAMPLE_RATE_HZ = 25_600.0
DURATION_S = 2.0
SAMPLES_PER_CH = int(SAMPLE_RATE_HZ * DURATION_S)


def main() -> int:
    local = nidaqmx.system.System.local()
    print(f"NI-DAQmx driver version: {local.driver_version}")

    devices = list(local.devices)
    if not devices:
        print("Detected devices: []")
        print("No physical or simulated NI-DAQmx device found.")
        print("Connect NI cDAQ-9174 + NI 9234 via USB, or create a simulated cDAQ1/cDAQ1Mod1 in NI MAX.")
        return 1

    print("Detected devices:")
    all_ai = []
    for dev in devices:
        ai_names = [ch.name for ch in dev.ai_physical_chans]
        all_ai.extend(ai_names)
        print(f"  - {dev.name} ({dev.product_type}, simulated={dev.is_simulated})")

    missing = [ch for ch in CHANNELS if ch not in all_ai]
    for ch in CHANNELS:
        status = "FOUND" if ch in all_ai else "NOT FOUND"
        print(f"  Channel {ch}: {status}")

    if missing:
        print(f"Missing required channels: {missing}")
        return 1

    print(f"\nRunning {DURATION_S:.1f}s capture at {SAMPLE_RATE_HZ:,.0f} Hz ({SAMPLES_PER_CH:,} samples/ch)...")
    with nidaqmx.Task() as task:
        # ai0, ai1: IEPE accelerometers (100 mV/g, AC coupling, internal excitation)
        for ch_name in CHANNELS[:2]:
            chan = task.ai_channels.add_ai_voltage_chan(ch_name, min_val=-5.0, max_val=5.0)
            chan.ai_coupling = Coupling.AC
            chan.ai_excit_src = ExcitationSource.INTERNAL
            chan.ai_excit_val = 0.002  # 2 mA IEPE excitation

        # ai2: Fluke i200s AC current clamp (100 mV/A, 20 A range -> raw volts)
        ai2 = task.ai_channels.add_ai_voltage_chan(CHANNELS[2], min_val=-5.0, max_val=5.0)
        ai2.ai_coupling = Coupling.AC

        task.timing.cfg_samp_clk_timing(
            rate=SAMPLE_RATE_HZ,
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=SAMPLES_PER_CH,
        )

        data = np.asarray(task.read(number_of_samples_per_channel=SAMPLES_PER_CH, timeout=10.0), dtype=np.float64)

    print(f"Capture complete! Array shape: {data.shape}")
    if data.shape != (3, SAMPLES_PER_CH):
        print(f"ERROR: Expected shape (3, {SAMPLES_PER_CH}), got {data.shape}")
        return 1
    if np.isnan(data).any() or np.isinf(data).any():
        print("ERROR: Captured data contains NaN or Inf values!")
        return 1

    labels = [
        ("Vib_Vertical (ai0, V -> g @ 100 mV/g)", 10.0),
        ("Vib_Horizontal (ai1, V -> g @ 100 mV/g)", 10.0),
        ("Current_Ia (ai2, V -> A @ 100 mV/A)", 10.0),
    ]
    for idx, (label, scale) in enumerate(labels):
        scaled = data[idx] * scale
        rms = float(np.sqrt(np.mean(scaled ** 2)))
        peak = float(np.max(np.abs(scaled)))
        print(f"  {label}: RMS={rms:.4f}, Peak={peak:.4f}")

    print("\nPASS: nidaqmx bench-check succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
