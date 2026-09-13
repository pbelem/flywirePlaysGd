from pathlib import Path
import json
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
processed_dir = REPO_ROOT / "data" / "processed"

input_file = processed_dir / "flywire_predicted_actions.npy"
output_file = processed_dir / "flywire_replay.json"

predictions = np.load(input_file)

events = []
current_state = 0.0

for frame, state in enumerate(predictions):
    if state != current_state:
        # Formato universal xBot/MegaHack 2.2
        events.append({
            "frame": int(frame),
            "holding": bool(state == 1.0),
            "down": bool(state == 1.0),
            "button": 1,  # 1 = Pular
            "player": 1,  # 1 = Player 1
            "p2": False
        })
        current_state = state

payload = {
    "version": 1.0,
    "gameVersion": 2.2,
    "fps": 240.0,
    "author": "Flywire",
    "description": "Connectome Playback",
    "inputs": events
}

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print(f"JSON gerado com sucesso em: {output_file}")
