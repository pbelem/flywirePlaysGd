import msgpack
import numpy as np

filename = "data/raw/Back On Track.gdr"

with open(filename, "rb") as f:
    # raw=False decodes byte keys into normal Python strings
    data = msgpack.unpack(f, raw=False)

print(f"Bot: {data.get('bot', {}).get('name')}")
print(f"Framerate: {data.get('framerate')}")
print(f"Total input events: {len(data.get('inputs', []))}")

# Gets the last recorded frame to determine the size of the time series
inputs = data.get("inputs", [])
if not inputs:
    raise ValueError("No input found in the file.")

max_frame = max(event["frame"] for event in inputs)
total_frames = max_frame + 1

# Continuous vector of 0 (released) and 1 (pressed)
labels = np.zeros(total_frames, dtype=np.float32)

current_state = 0.0
last_frame = 0

for event in inputs:
    frame = event["frame"]
    labels[last_frame:frame] = current_state
    current_state = 1.0 if event["down"] else 0.0
    last_frame = frame

labels[last_frame:] = current_state

# Saves the processed array to feed the network
np.save("data/processed/back_on_track_labels.npy", labels)

print(f"Array generated successfully! Shape: {labels.shape}")
print(f"Total frames: {total_frames} (~{total_frames / data.get('framerate', 240):.2f}s)")
