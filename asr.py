"""Transcribe an audio file with Groq Whisper (free tier).

Usage: python3 asr.py path/to/audio.mp3 [language]
Key: GROQ_API_KEY from .env or the environment. Never printed.
"""
import json
import os
import pathlib
import sys
import urllib.request

URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MODEL = "whisper-large-v3-turbo"

for line in pathlib.Path(__file__).with_name(".env").read_text().splitlines() if pathlib.Path(__file__).with_name(".env").exists() else []:
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

key = os.environ.get("GROQ_API_KEY")
if not key:
    sys.exit("GROQ_API_KEY is not set")

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../animvault_note.wav")
lang = sys.argv[2] if len(sys.argv) > 2 else "en"

boundary = "----podcasthindi"
body = b""
for name, value in [("model", MODEL), ("response_format", "verbose_json"), ("language", lang)]:
    body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").encode()
body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
         "Content-Type: application/octet-stream\r\n\r\n").encode()
body += path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()

req = urllib.request.Request(URL, data=body, headers={
    "Authorization": "Bearer " + key,
    "Content-Type": f"multipart/form-data; boundary={boundary}",
})
with urllib.request.urlopen(req, timeout=180) as r:
    data = json.load(r)

print("language:", data.get("language"), "| duration:", round(data.get("duration", 0), 1), "s")
for seg in data.get("segments", []):
    print(f"[{seg['start']:6.2f} -> {seg['end']:6.2f}] {seg['text'].strip()}")
if not data.get("segments"):
    print(data.get("text", "")[:500])
