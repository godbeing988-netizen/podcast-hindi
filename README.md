# podcast-hindi

English podcast audio in, Hindi audio out, in each speaker's own voice.

## Pipeline

1. **Diarize** (`diarize.py`): pyannote speaker-diarization-3.1 finds who speaks when, and writes one wav per turn.
2. **Split per speaker** (`dub.py`): each speaker's turns are cut and concatenated into one clean reference file.
3. **Clone** (`dub.py`): Sarvam voice cloning creates a voice per speaker from that reference (needs 3s+ of speech, 15s+ is better).
4. **Transcribe** (`asr.py`): Groq Whisper large-v3 with word timestamps.
5. **Translate** (`pipeline.py`): English to Hindi per segment with surrounding context, technical terms kept as they are.
6. **Council** (`pipeline.py`): back-translation similarity check, retries a failed segment once.
7. **Speak** (`dub.py`): Sarvam TTS or the cloned voice per segment, then stitched on the original timeline with tempo fit.

Background music and room tone can be kept: `python -m demucs --two-stems=vocals` splits the original into vocals and no_vocals, and the no_vocals stem is mixed under the Hindi speech.

## Files

- `dub.py` runs steps 1 to 7 end to end: `python dub.py audio.wav`
- `diarize.py` speaker turns only
- `asr.py` transcription only
- `pipeline.py` translation plus council on a transcript JSON

## Keys

`.env` (never committed): `SARVAM_API_KEY`, `GROQ_API_KEY`, `RAPIDROUTER_API_KEY`, `HUGGINGFACE_TOKEN`.

## Notes

- Diarization needs a Hugging Face token with the pyannote terms accepted.
- Cloning quality is bounded by reference length: under 3 seconds it is skipped and a stock Hindi voice is used for that speaker.
