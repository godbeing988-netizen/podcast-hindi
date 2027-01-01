"""English podcast -> Hindi in each speaker's own cloned voice.

1. diarize (pyannote)  2. split one clean wav per speaker  3. clone each speaker in Sarvam
4. translate (RapidRouter)  5. TTS with the cloned voice  6. stitch on the original timeline

Usage: python3 dub.py audio.wav
"""
import base64
import json
import os
import pathlib
import subprocess
import sys
import urllib.request

HERE = pathlib.Path(__file__).parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
for line in (HERE / ".env").read_text().splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip()

HF = os.environ["HUGGINGFACE_TOKEN"]
os.environ["HF_TOKEN"] = HF
SARVAM = os.environ["SARVAM_API_KEY"]
RR = os.environ["RAPIDROUTER_API_KEY"]

from pyannote.audio import Pipeline  # noqa: E402
from sarvamai import SarvamAI  # noqa: E402

audio = pathlib.Path(sys.argv[1])
stem = audio.stem


def dur(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                          "format=duration", "-of", "csv=p=0", str(p)]))


# 1. diarize
turns_file = OUT / f"{stem}_turns.json"
if turns_file.exists():
    turns = json.loads(turns_file.read_text())
else:
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
    dia = pipe(str(audio))
    turns = [{"speaker": s, "start": round(t.start, 2), "end": round(t.end, 2)}
             for t, _, s in dia.itertracks(yield_label=True)]
    turns_file.write_text(json.dumps(turns, indent=2))
speakers = sorted({t["speaker"] for t in turns})
print("speakers:", speakers)

# 2. one wav per speaker: only their turns, silence elsewhere, same timeline
spk_wav = {}
for i, sp in enumerate(speakers, 1):
    f = OUT / f"speaker{i}_{sp}.wav"
    parts, filt, labels = [], [], []
    for n, t in enumerate([x for x in turns if x["speaker"] == sp]):
        seg = OUT / f"_tmp_{sp}_{n}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t["start"]), "-to", str(t["end"]),
                        "-i", str(audio), "-ar", "16000", "-ac", "1", str(seg)], check=True)
        parts.append(seg)
    # concatenate that speaker's clean turns into one reference file
    lst = OUT / f"_list_{sp}.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-ar", "16000", "-ac", "1", str(f)], check=True)
    spk_wav[sp] = f
    print(f"  speaker{i} ({sp}) reference: {dur(f):.1f}s -> {f.name}")

# 3. clone each speaker in Sarvam (needs ~3s+ of clean speech)
client = SarvamAI(api_subscription_key=SARVAM)
voices = {}
for i, sp in enumerate(speakers, 1):
    f = spk_wav[sp]
    if dur(f) < 3:
        print(f"  speaker{i} skipped for cloning: only {dur(f):.1f}s of speech")
        continue
    try:
        r = client.voice_cloning.create_voice(file=(f.name, f.read_bytes(), "audio/wav"),
                                              name=f"podcast-speaker-{i}", language="en-IN")
        voices[sp] = r.data.voice_id
        print(f"  speaker{i} cloned -> {voices[sp]}")
    except Exception as e:
        print(f"  speaker{i} clone failed: {str(e)[:160]}")
(OUT / f"{stem}_voices.json").write_text(json.dumps(voices, indent=2))

# 4. transcribe (Groq) + assign speakers, then translate
asr_file = OUT / f"{stem}_asr.json"
if not asr_file.exists():
    key = os.environ["GROQ_API_KEY"]
    b = "----x"
    body = b""
    for n, v in [("model", "whisper-large-v3"), ("response_format", "verbose_json"), ("language", "en")]:
        body += (f"--{b}\r\nContent-Disposition: form-data; name=\"{n}\"\r\n\r\n{v}\r\n").encode()
    body += (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
             "Content-Type: audio/wav\r\n\r\n").encode() + audio.read_bytes() + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request("https://api.groq.com/openai/v1/audio/transcriptions", data=body,
                                 headers={"Authorization": "Bearer " + key,
                                          "Content-Type": f"multipart/form-data; boundary={b}",
                                          "User-Agent": "podcast-hindi/1.0"})
    asr = json.load(urllib.request.urlopen(req, timeout=180)).get("segments", [])
    asr_file.write_text(json.dumps(asr))
else:
    asr = json.loads(asr_file.read_text())


def speaker_of(a, b):
    best, ov = speakers[0], -1
    for t in turns:
        o = max(0, min(b, t["end"]) - max(a, t["start"]))
        if o > ov:
            best, ov = t["speaker"], o
    return best


def ask(prompt, model="anthropic/claude-haiku-5-5", max_tokens=600):
    body = {"model": model, "temperature": 0.2, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": "You translate English podcast speech into natural spoken Hindi. Output only the Hindi sentence."},
                         {"role": "user", "content": prompt}]}
    req = urllib.request.Request("https://rapidrouter.ai/api/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + RR, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


segs = []
for s in asr:
    sp = speaker_of(s["start"], s["end"])
    hi = ask(f"Translate into natural spoken Hindi, keep names as they are:\n{s['text'].strip()}")
    segs.append({"speaker": sp, "start": s["start"], "end": s["end"],
                 "en": s["text"].strip(), "hi": hi})
    print(f"  [{sp}] {s['start']:.1f}-{s['end']:.1f} {hi[:60]}")
(OUT / f"{stem}_segs.json").write_text(json.dumps(segs, ensure_ascii=False, indent=2))

# 5. TTS per segment in that speaker's cloned voice
for i, s in enumerate(segs):
    f = OUT / f"{stem}_hi_{i}.wav"
    if s["speaker"] in voices:
        r = client.voice_cloning.convert(text=s["hi"], voice_id=voices[s["speaker"]], language_code="hi-IN").model_dump()
        f.write_bytes(base64.b64decode(r["audio_b64"]))
    else:
        r = client.text_to_speech.convert(text=s["hi"], language_code="hi-IN", speaker="priya")
        f.write_bytes(base64.b64decode(r.audios[0]))
    s["file"], s["dur"] = str(f), dur(f)

# 6. stitch on the original timeline
inputs, filt, labels, cursor = [], [], [], 0.0
total = dur(audio)
for i, s in enumerate(segs):
    nxt = segs[i + 1]["start"] if i + 1 < len(segs) else total
    room = max(0.8, nxt - s["start"] - 0.05)
    tempo = min(1.5, max(1.0, s["dur"] / room))
    start = max(s["start"], cursor)
    end = start + s["dur"] / tempo
    cursor = end + 0.05
    inputs += ["-i", s["file"]]
    filt.append(f"[{i}:a]atempo={tempo:.3f},adelay={int(start*1000)}|{int(start*1000)}[a{i}]")
    labels.append(f"[a{i}]")
    print(f"  seg{i} {s['speaker']} {start:.1f}->{end:.1f}s (original {s['start']:.1f}-{s['end']:.1f}) tempo {tempo:.2f}")
fc = ";".join(filt) + ";" + "".join(labels) + f"amix=inputs={len(segs)}:normalize=0[m]"
final = OUT / f"{stem}_hindi.wav"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", fc,
                "-map", "[m]", "-ar", "24000", "-ac", "1", str(final)], check=True)
print(f"done: {final} {dur(final):.2f}s (original {total:.2f}s)")
