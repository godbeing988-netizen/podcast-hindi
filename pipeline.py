"""English -> Hindi podcast translation with a self-checking council.

Input : transcript JSON  [{"speaker","start","end","text"}]
Output: out/hindi.json, out/subs.srt, out/report.json
LLM   : RapidRouter (OpenAI-compatible). Key read from .env, never printed.
"""
import difflib
import json
import os
import pathlib
import re
import sys
import urllib.request

BASE = "https://rapidrouter.ai/api/v1/chat/completions"
MODEL = os.environ.get("RR_MODEL", "anthropic/claude-haiku-5-5")
FALLBACK = "anthropic/claude-haiku-5-5"
GLOSSARY = {
    "JSON": "JSON",
    "S.H.E.R.P.A.": "S.H.E.R.P.A.",
    "ESP32": "ESP32",
    "EEG": "EEG",
}

env = pathlib.Path(__file__).with_name(".env")
if env.exists():
    for line in env.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

KEY = os.environ.get("RAPIDROUTER_API_KEY")
if not KEY:
    sys.exit("RAPIDROUTER_API_KEY is not set")


def ask(prompt, model=MODEL, temperature=0.2, max_tokens=1200):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a careful English to Hindi translator for a podcast. Output only the translation, no notes."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.load(r)
    except Exception as exc:
        if model != FALLBACK:
            return ask(prompt, model=FALLBACK, temperature=temperature, max_tokens=max_tokens)
        raise exc
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    if not text and model != FALLBACK:
        return ask(prompt, model=FALLBACK, temperature=temperature, max_tokens=max_tokens)
    return text


def keep_terms(english, hindi):
    missing = [t for t in GLOSSARY if t in english and GLOSSARY[t] not in hindi]
    return missing


def translate(seg, context_before, context_after):
    prompt = (
        "Translate the segment into natural spoken Hindi for an Indian audience.\n"
        "Rules: keep technical terms and product names as they are; do not add or remove meaning; "
        "no transliteration of English technical words.\n\n"
        f"Context before: {context_before or '(start of episode)'}\n"
        f"Context after: {context_after or '(end of episode)'}\n"
        f"Segment: {seg['text']}"
    )
    return ask(prompt)


def back_translate(hindi):
    return ask("Translate this Hindi back into English, word for word in meaning, nothing added:\n\n" + hindi)


def council(seg, hindi):
    english_again = back_translate(hindi)
    score = difflib.SequenceMatcher(None, seg["text"].lower(), english_again.lower()).ratio()
    missing = keep_terms(seg["text"], hindi)
    return {
        "back_translation": english_again,
        "similarity": round(score, 3),
        "missing_terms": missing,
        "passed": score >= 0.55 and not missing,
    }


def srt_time(sec):
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s - int(s)) * 1000):03d}"


def main():
    src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "sample_transcript.json")
    segs = json.loads(src.read_text())
    out = pathlib.Path("out")
    out.mkdir(exist_ok=True)
    results, report = [], []

    for i, seg in enumerate(segs):
        before = segs[i - 1]["text"] if i else ""
        after = segs[i + 1]["text"] if i + 1 < len(segs) else ""
        hindi = translate(seg, before, after)
        check = council(seg, hindi)
        if not check["passed"]:
            hindi = translate(seg, before, after)  # one stricter retry
            check = council(seg, hindi)
        results.append({**seg, "hindi": hindi})
        report.append({"speaker": seg["speaker"], "similarity": check["similarity"],
                       "missing_terms": check["missing_terms"], "passed": check["passed"],
                       "back_translation": check["back_translation"]})
        print(f"[{i+1}/{len(segs)}] {seg['speaker']} similarity={check['similarity']} passed={check['passed']}")
        print("   EN:", seg["text"])
        print("   HI:", hindi)

    (out / "hindi.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    srt = []
    for n, r in enumerate(results, 1):
        srt.append(f"{n}\n{srt_time(r['start'])} --> {srt_time(r['end'])}\n[{r['speaker']}] {r['hindi']}\n")
    (out / "subs.srt").write_text("\n".join(srt))

    passed = sum(1 for r in report if r["passed"])
    print(f"\ncouncil: {passed}/{len(report)} passed | files: out/hindi.json, out/subs.srt, out/report.json")


if __name__ == "__main__":
    main()
