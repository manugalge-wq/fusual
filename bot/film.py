"""Stimme, Musik, Untertitel und Videoschnitt."""
import subprocess
import tarfile
import urllib.request
import wave
from pathlib import Path

import numpy as np

from .bild3d import B, H, Szene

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
Style: U,DejaVu Sans,84,&H00FFFFFF,&H00000000,&H80000000,-1,1,8,3,2,90,90,520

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
            zeilen.append(f"Dialogue: 0,{_zeit(t)},{_zeit(ende)},U,"
                          rf"{{\fscx70\fscy70\t(0,90,\fscx108\fscy108)\t(90,160,\fscx100\fscy100)}}{x}")
            t = ende
    return kopf + "\n".join(zeilen) + "\n"


def baue(ordner, szenen, ziel):
    """szenen: [(text, bilddatei, stimmung)] -> fertiges Hochkant-Video. Gibt die Länge zurück."""
    toene, abschnitte, laengen, zahl = [], [], [], 0
    for text, _, _ in szenen:
        ton, sr = sprich(text)
        n = round((len(ton) / sr + PAUSE) * FPS)
        abschnitte.append((zahl / FPS, len(ton) / sr, text))
        # Ton exakt auf Bildlänge bringen, damit nichts auseinanderläuft
        anfang, ende = round(zahl * sr / FPS), round((zahl + n) * sr / FPS)
        toene.append(np.pad(ton, (0, max(0, ende - anfang - len(ton))))[:ende - anfang])
        laengen.append(n)
        zahl += n
    (ordner / "text.ass").write_text(untertitel(abschnitte), encoding="utf-8")
    stimme = np.concatenate(toene)
    stimme = stimme / max(0.01, float(np.abs(stimme).max())) * 0.85
    mix = np.clip(stimme + musik(len(stimme) / sr, sr)[:len(stimme)], -1, 1)
    with wave.open(str(ordner / "ton.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((mix * 32767).astype("<i2").tobytes())

    with open(ordner / "ffmpeg.log", "w+") as log:
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{B}x{H}", "-r", str(FPS), "-i", "-",
             "-i", "ton.wav", "-vf", "ass=text.ass", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", "-ac", "2",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-maxrate", "14M", "-bufsize", "28M", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", str(Path(ziel).resolve())],
            cwd=ordner, stdin=subprocess.PIPE, stderr=log)
        try:
            for i, ((_, bild, stimmung), n) in enumerate(zip(szenen, laengen, strict=True)):
                szene = Szene(bild, stimmung, i)
                for k in range(n):
                    ff.stdin.write(szene.frame(k / FPS, n / FPS).tobytes())
            ff.stdin.close()
        except BrokenPipeError:
            pass   # Grund steht im Protokoll
        except BaseException:
            ff.kill()
            raise
        if ff.wait():
            log.seek(0)
            raise RuntimeError("ffmpeg: " + log.read()[-600:])
    return zahl / FPS
