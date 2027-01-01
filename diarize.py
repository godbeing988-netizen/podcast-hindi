"""Speaker diarization with pyannote, then one wav per speaker turn.

Usage: python3 diarize.py audio.wav
Needs: HF token with accepted terms on pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0.
"""
import json
import os
import pathlib
import subprocess
import sys

for line in pathlib.Path(__file__).with_name(".env").read_text().splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip()

token = os.environ.get("HUGGINGFACE_TOKEN")
if not token:
    sys.exit("HUGGINGFACE_TOKEN is not set")
os.environ["HF_TOKEN"] = token

from pyannote.audio import Pipeline  # noqa: E402  (needs HF_TOKEN set first)

audio = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../animvault_note.wav")
out = pathlib.Path("out")
out.mkdir(exist_ok=True)

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
diarization = pipeline(str(audio))

turns = []
for turn, _, speaker in diarization.itertracks(yield_label=True):
    turns.append({"speaker": speaker, "start": round(turn.start, 2), "end": round(turn.end, 2)})
    clip = out / f"turn_{len(turns):03d}_{speaker}.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(turn.start), "-to", str(turn.end),
                    "-i", str(audio), "-ar", "16000", "-ac", "1", str(clip)], check=False)

(out / "turns.json").write_text(json.dumps(turns, indent=2))
print(f"speakers: {sorted({t['speaker'] for t in turns})} | turns: {len(turns)}")
for t in turns[:8]:
    print(f"  [{t['start']:6.1f}-{t['end']:6.1f}] {t['speaker']}")
