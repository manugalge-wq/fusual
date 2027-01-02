"""Spricht die Dialoge eines Films mit Gemini und legt sie in state/filme/<NAME>/stimme ab.
Die Video-KI bewegt danach die Lippen genau zu diesen Aufnahmen.

python -m bot.stimmen ["3,7"]    genannte Szenen neu, sonst alle noch fehlenden
"""
import base64
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import requests

from .bilder import FILM, VORLAGEN
from .schnitt import sprecher

API = "https://generativelanguage.googleapis.com/v1beta/models"
ORDNER = VORLAGEN / "stimme"
VOR, NACH = 0.25, 0.4      # Stille vor und nach dem Satz, auch in der Tonspur für die Video-KI


def modelle():
    """Sprachmodelle, die dieser Schlüssel nutzen darf, sparsame zuerst."""
    r = requests.get(API, params={"pageSize": 1000}, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=60)
    r.raise_for_status()
    namen = [m["name"].split("/")[1] for m in r.json()["models"] if "tts" in m["name"]]
    return sorted(namen, key=lambda n: ("flash" not in n, [-float(x) for x in re.findall(r"\d+\.\d+", n)]))


def sprich(modell, text, person, spiel):
    anweisung = (f"Perform this single line of dialogue in natural, native German, like a professional actor in an animated feature film. "
                 f"Character: {person['rolle']}. Acting: {spiel}. Speak only the line itself:\n{text}")
    r = requests.post(f"{API}/{modell}:generateContent", headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=180, json={
        "contents": [{"parts": [{"text": anweisung}]}],
        "generationConfig": {"responseModalities": ["AUDIO"],
                             "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": person["stimme"]}}}}})
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} " + " ".join(r.text.split())[:500])
    d = r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]
    roh, art = base64.b64decode(d["data"]), d["mimeType"]
    if "l16" in art.lower() or "pcm" in art.lower():
        rate = re.search(r"rate=(\d+)", art)
        return np.frombuffer(roh, "<i2").astype(np.float32) / 32768, int(rate[1]) if rate else 24000
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ac", "1", "-ar", "24000", "-"], input=roh, capture_output=True)
    if p.returncode:
        raise RuntimeError(f"Tonformat {art}: {p.stderr.decode()[-200:]}")
    return np.frombuffer(p.stdout, "<f4"), 24000


def speichern(ton, sr, ziel):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", str(ziel)],
                   input=np.asarray(ton, "<f4").tobytes(), check=True)


def main(auswahl=""):
    film = json.loads(FILM.read_text("utf-8"))
    nummern = [int(x) for x in re.findall(r"\d+", auswahl)]
    ORDNER.mkdir(parents=True, exist_ok=True)
    liste = ORDNER / "zeiten.json"
    zeiten = json.loads(liste.read_text("utf-8")) if liste.exists() else {}
    offen = [s for s in film["szenen"] if s["text"] and (s["nr"] in nummern if nummern else str(s["nr"]) not in zeiten)]
    wege, ohr = modelle(), sprecher._ohr()
    print("Stimmen-Modelle:", ", ".join(wege))
    for s in offen:
        beste = None
        for versuch in range(3):
            if not wege:
                break
            try:
                ton, sr = sprich(wege[0], s["text"], film["stimmen"][s["sprecher"]], s["spiel"])
            except Exception as e:
                text = str(e)
                print(f"  Szene {s['nr']} {wege[0]}: {text[:330]}")
                if "PerMinute" in text:
                    time.sleep(61)
                elif re.match("(400|403|404|429) ", text):      # Tageskontingent leer oder Modell nicht frei
                    wege.pop(0)
                continue
            ton = sprecher._beschneide(ton, sr)
            gehoert = [(t, max(0.0, z - .2)) for t, z in ohr(np.pad(ton, int(sr * .2)), sr)] if ohr else []
            note = sprecher._aehnlich(s["text"], gehoert) if gehoert else 0.0
            # eine mitgesprochene Anweisung verrät sich durch die Länge
            if len(ton) / sr > 2.5 + .13 * len(s["text"]):
                print(f"  Szene {s['nr']} {wege[0]}: zu lang, {len(ton) / sr:.1f} s: {''.join(t for t, _ in gehoert)[:200]!r}")
                wege.append(wege.pop(0))      # nicht dreimal dasselbe Modell verbrauchen
            elif beste is None or note > beste[0]:
                beste = (note, ton, sr, gehoert, wege[0])
            if beste and (beste[0] >= .85 or len(s["text"]) < 12):
                break
        if beste is None:
            print(f"::warning::Szene {s['nr']}: keine Aufnahme")
            continue
        note, ton, sr, gehoert, modell = beste
        # wie erzaehle(): Wortzeiten je Satz wären genauer, für ein bis zwei kurze Sätze reicht ein Durchgang
        wz = sprecher._wortzeiten(sprecher._woerter(s["text"]), ton, sr, gehoert)
        fertig = sprecher.veredle(ton, sr, dict(waerme=1, klarheit=1, raum=.05, pegel=0))
        speichern(fertig, sprecher.SR, ORDNER / f"{s['nr']:02}.flac")
        zeiten[str(s["nr"])] = dict(text=s["text"], sekunden=round(len(fertig) / sprecher.SR, 3), modell=modell, note=round(note, 2),
                                    worte=[(w, round(float(a), 3), round(float(b), 3)) for w, a, b in wz])
        liste.write_text(json.dumps(zeiten, ensure_ascii=False, indent=1), "utf-8")
        print(f"Szene {s['nr']}: {len(ton) / sr:.1f} s, verständlich {note:.2f}, {modell}")
    fehlt = [s["nr"] for s in film["szenen"] if s["text"] and str(s["nr"]) not in zeiten]
    print("Szenen ohne Stimme:", fehlt)


if __name__ == "__main__":
    try:
        from .__main__ import schluessel_saeubern
        schluessel_saeubern()
        main(*sys.argv[1:2])
    except Exception as e:
        print("::error::" + " ".join(f"{type(e).__name__}: {e}".split())[:600])
        sys.exit(1)
