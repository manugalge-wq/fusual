"""Stimme, Musik, Untertitel und Videoschnitt."""
import subprocess
import tarfile
import urllib.request
import wave
from pathlib import Path

import numpy as np

STIMME = "vits-piper-de_DE-thorsten-medium"
STIMME_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{STIMME}.tar.bz2"
MODELLE = Path(__file__).resolve().parent.parent / "modelle"
FPS, PAUSE = 30, 0.3
_tts = None


def _stimme():
    global _tts
    if _tts is None:
        import sherpa_onnx as so
        ordner = MODELLE / STIMME
        if not (ordner / "tokens.txt").exists():
            MODELLE.mkdir(exist_ok=True)
            archiv = MODELLE / "stimme.tar.bz2"
            urllib.request.urlretrieve(STIMME_URL, archiv)
            with tarfile.open(archiv) as t:
                t.extractall(MODELLE, filter="data")
            archiv.unlink()
        _tts = so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(
            vits=so.OfflineTtsVitsModelConfig(model=str(next(ordner.glob("*.onnx"))),
                                              tokens=str(ordner / "tokens.txt"),
                                              data_dir=str(ordner / "espeak-ng-data")),
            num_threads=2)))
    return _tts


def sprich(text):
    a = _stimme().generate(text, sid=0, speed=1.05)
    ton = np.asarray(a.samples, dtype=np.float32)
    if len(ton) < a.sample_rate * 0.3:
        raise RuntimeError("Sprachausgabe ist leer.")
    return ton, a.sample_rate


def musik(sekunden, sr):
    """Leiser, selbst erzeugter Klangteppich: keine fremden Rechte im Spiel."""
    akkorde = [(220, 261.6, 329.6), (174.6, 220, 261.6), (261.6, 329.6, 392), (196, 246.9, 293.7)]
    dauer, aus = 4.0, np.zeros(int(sekunden * sr) + 1, dtype=np.float32)
    t = np.arange(int(dauer * sr)) / sr
    huelle = np.sin(np.pi * t / dauer) ** 0.7
    for i in range(int(sekunden / dauer) + 1):
        ton = sum(np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) for f in akkorde[i % 4]) * huelle
        a = int(i * dauer * sr)
        stueck = ton[:len(aus) - a]
        aus[a:a + len(stueck)] += stueck.astype(np.float32)
    return aus / 4 * 0.05


def _zeit(s):
    cs = round(s * 100)
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def untertitel(abschnitte):
    """abschnitte: [(start, sprechdauer, text)] -> ASS-Datei mit kurzen Häppchen."""
    kopf = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: U,DejaVu Sans,72,&H00FFFFFF,&H00000000,&H80000000,-1,1,6,2,2,110,110,560

[Events]
Format: Layer, Start, End, Style, Text
"""
    zeilen = []
    for start, dauer, text in abschnitte:
        teile, akt = [], []
        for w in text.replace("{", "").replace("}", "").replace("\\", "").split():
            akt.append(w)
            if len(akt) == 3 or w[-1] in ".!?,:;" or sum(map(len, akt)) > 17:
                teile.append(" ".join(akt))
                akt = []
        if akt:
            teile.append(" ".join(akt))
        gesamt, t = sum(len(x) + 1 for x in teile), start
        for x in teile:
            ende = t + dauer * (len(x) + 1) / gesamt
            zeilen.append(f"Dialogue: 0,{_zeit(t)},{_zeit(ende)},U,{x}")
            t = ende
    return kopf + "\n".join(zeilen) + "\n"


def _ffmpeg(*args, cwd):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("ffmpeg: " + r.stderr[-600:])


def baue(ordner, texte, bilder, ziel):
    """Ein Bild und ein gesprochener Text pro Szene -> fertiges Hochkant-Video. Gibt die Länge zurück."""
    toene, abschnitte, clips, bildzahl = [], [], [], 0
    for i, (text, bild) in enumerate(zip(texte, bilder, strict=True)):
        ton, sr = sprich(text)
        sprechdauer = len(ton) / sr
        bilder_n = round((sprechdauer + PAUSE) * FPS)
        dauer = bilder_n / FPS
        abschnitte.append((bildzahl / FPS, sprechdauer, text))
        # Ton exakt auf Bildlänge bringen, damit nichts auseinanderläuft
        anfang, ende = round(bildzahl * sr / FPS), round((bildzahl + bilder_n) * sr / FPS)
        toene.append(np.pad(ton, (0, max(0, ende - anfang - len(ton))))[:ende - anfang])
        bildzahl += bilder_n
        # quadratisches Bild: langsame Kamerafahrt, abwechselnd nach rechts und links
        p = f"t/{dauer:.3f}" if i % 2 == 0 else f"(1-t/{dauer:.3f})"
        _ffmpeg("-loop", 1, "-framerate", FPS, "-i", Path(bild).resolve(), "-frames:v", bilder_n, "-vf",
                "scale=2080:2080:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop=1080:1920:x='(iw-ow)*(0.32+0.36*{p})':y='(ih-oh)*{p}',setsar=1,format=yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", 17, f"clip{i}.mp4", cwd=ordner)
        clips.append(f"file 'clip{i}.mp4'")
    (ordner / "clips.txt").write_text("\n".join(clips))
    (ordner / "text.ass").write_text(untertitel(abschnitte), encoding="utf-8")
    stimme = np.concatenate(toene)
    stimme = stimme / max(0.01, float(np.abs(stimme).max())) * 0.85
    mix = np.clip(stimme + musik(len(stimme) / sr, sr)[:len(stimme)], -1, 1)
    with wave.open(str(ordner / "ton.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((mix * 32767).astype("<i2").tobytes())
    _ffmpeg("-f", "concat", "-i", "clips.txt", "-i", "ton.wav", "-vf", "ass=text.ass",
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", 48000, "-ac", 2,
            "-c:v", "libx264", "-preset", "medium", "-crf", 21, "-maxrate", "8M", "-bufsize", "16M",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
            "-shortest", Path(ziel).resolve(), cwd=ordner)
    return bildzahl / FPS
