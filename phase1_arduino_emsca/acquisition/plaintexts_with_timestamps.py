import serial
import os
import time
import numpy as np

PORT = '/dev/ttyACM0'
BAUD = 1000000
NUM_TRACES = 15000
PT_FILE = 'run_folder/plaintexts_run.txt'
TS_FILE = 'run_folder/timestamps_run.npy'

ser = serial.Serial(PORT, BAUD, timeout=2)
time.sleep(2)

print("Get ready to start GNURadio flowgraph...")
input("==> Press ENTER when flowgraph is running and stable...")

capture_start = time.time()
timestamps = []

with open(PT_FILE, 'w') as f:
    for i in range(NUM_TRACES):
        pt = os.urandom(16)
        ser.write(pt)

        ack = ser.read(1)
        if ack != b'K':
            print(f"Error at trace {i}, got {ack}")
            break

        time.sleep(0.001)  # <-- IMPORTANT

        t = time.time() - capture_start
        timestamps.append(t)

        f.write(pt.hex() + '\n')

        if (i+1) % 100 == 0:
            print(f"  {i+1}/{NUM_TRACES} traces at t={t:.1f}s")
            np.save(TS_FILE, np.array(timestamps))

ser.close()

# Final save
np.save(TS_FILE, np.array(timestamps))
total = time.time() - capture_start
print(f"\nDone! {len(timestamps)} traces in {total:.1f}s")
print(f"Avg per trace: {total/max(len(timestamps),1)*1000:.1f}ms")
print(f"Saved: {PT_FILE}, {TS_FILE}")
