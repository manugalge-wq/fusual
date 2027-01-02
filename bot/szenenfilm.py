"""Film nur aus bewegten Clips: Die Figuren sprechen selbst, kein Erzähler, keine Standbilder.

python -m bot.szenenfilm clips_ordner ziel.mp4
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

from .bild3d import B, H
from .bilder import FILM
from .clips import name
from .schnitt import fluss, montage, sprecher, titel, ton

FPS, VOR, NACH = 24, 0.2, 0.35
# Figur: Supertonic-Stimme, Tonhöhe
STIMMEN = {"Panda": (5, 1.04), "Mutter": (0, 0.96), "Vater": (6, 0.94), "Trainerin": (4, 0.93), "Nashorn": (9, 0.94)}
# Szene: Sprechweise, Geräusche (Name, Zeitpunkt, Lautstärke)
REGIE = {
    1: ("ruhig", []),
    2: ("traurig", [("uhr", 0, .6), ("glas", 0.1, .5)]),
    3: ("action", [("regen", 0, .8), ("schritte", 0, 1.0)]),
    4: ("action", [("papier", 0.1, 1.0)]),
    5: ("ruhig", []),
    6: ("action", [("sandsack", 0.15, 1.0), ("sandsack", 0.6, .9), ("whoosh", 2.0, .8), ("treffer", 2.5, .9), ("einschlag", 2.8, .8)]),
    7: ("spannend", []),
    8: ("action", [("schritte", 0, 1.0)]),
    9: ("hoffnung", []),
    10: ("spannend", [("publikum", 0, .7), ("treffer", 1.6, .6)]),
    11: ("action", [("publikum", 0, .7), ("treffer", 0.1, 1.0), ("einschlag", 1.2, .9)]),
    12: ("action", [("publikum", 0, .4), ("herzschlag", 0, .8)]),
    13: ("triumph", [("whoosh", 0.5, 1.0), ("treffer", 1.1, 1.0), ("einschlag", 1.1, .8)]),
    14: ("ruhig", [("einschlag", 2.2, 1.0), ("ringglocke3", 2.4, .8), ("jubel", 2.5, 1.0)]),
    15: ("triumph", []),
}
START = {1: 0.9, 2: 1.7, 4: 0.0, 5: 0.4, 6: 0.0, 7: 0.8}      # hier stimmt die Mimik, sonst sucht der Schnitt selbst
SPAET = {6: 2.9, 13: 0.3, 14: 0.5}      # hier kommt erst die Handlung, dann das Wort
MINDEST = {3: 2.4, 4: 2.0, 6: 4.0, 8: 2.8, 11: 2.6, 13: 2.0, 14: 3.6, 15: 3.4}
MUSIK = [(1, 4, "melancholisch"), (5, 9, "aufbau"), (10, 14, "kampf"), (15, 15, "hoffnung")]
LAUFEND = ("regen", "publikum", "schritte", "uhr", "herzschlag")


def _bilder(clip, start, dauer, nah):
    """Bilder eines Clips auf genaue Länge. Reicht das Material nicht, läuft es etwas langsamer, nie als Standbild.
    nah: ab der Hälfte ein Sprung in die Nahaufnahme, damit der Schnitt schneller wirkt."""
    film = cv2.VideoCapture(str(clip))
    rate, zahl = film.get(cv2.CAP_PROP_FPS), int(film.get(cv2.CAP_PROP_FRAME_COUNT))
    n, erst = round(dauer * FPS), round(start * rate)
    schritt = min(rate / FPS, (zahl - 1 - erst) / max(1, n - 1))
    pos, bild = -1, None
    for i in range(n):
        while pos < round(erst + i * schritt):
            da, b = film.read()
            pos += 1
            if da:
                bild = b
        aus = bild if bild.shape[:2] == (H, B) else cv2.resize(bild, (B, H), interpolation=cv2.INTER_CUBIC)
        if nah and i >= n * .52:
            h, b = int(H / 1.3), int(B / 1.3)
            y, x = int((H - h) * .28), (B - b) // 2
            aus = cv2.resize(aus[y:y + h, x:x + b], (B, H), interpolation=cv2.INTER_CUBIC)
        yield aus
    film.release()


def main(clips, ziel):
    clips, film, plan, zeit = Path(clips), json.loads(FILM.read_text("utf-8")), [], 0.0
    stimme, worte, geraeusche = [], [], []
    for s in film["szenen"]:
        nr, clip = s["nr"], clips / name(s["nr"])
        if not clip.exists():
            continue
        art, laute = REGIE[nr]
        vor, laenge = SPAET.get(nr, VOR), 0.0
        if s["text"]:
            wer, hoehe = STIMMEN[s["sprecher"]]
            x, sr, zeiten = sprecher.erzaehle(s["text"], art, person=wer, hoehe=hoehe)
            laenge = vor + len(x) / sr + NACH
            stimme.append((zeit + vor, x, sr))
            worte += [(w, a + zeit + vor, e + zeit + vor) for w, a, e in zeiten]
        glatt = clip.with_suffix(".hd.mp4")
        if not glatt.exists():
            halb = clip.with_suffix(".teil.mp4")
            fluss.fluessig(clip, halb, FPS)
            halb.rename(glatt)
        dauer = round(max(laenge, MINDEST.get(nr, 1.8)) * FPS) / FPS
        start = START[nr] if nr in START else montage.bestes_stueck(glatt, dauer)[0]
        geraeusche += [(zeit + v, g, laut, max(.3, dauer - v) if g in LAUFEND else None) for g, v, laut in laute if v < dauer]
        plan.append(dict(nr=nr, start=zeit, dauer=dauer, ab=start, clip=glatt))
        zeit += dauer
    if not plan:
        raise SystemExit("Noch keine Clips da.")
    print(f"{len(plan)} Szenen, {zeit:.1f} s: " + ", ".join(f"{p['nr']}={p['dauer']:.1f}" for p in plan), flush=True)

    musik = []
    for von, bis, art in MUSIK:
        teil = [p for p in plan if von <= p["nr"] <= bis]
        if teil:
            musik.append((teil[0]["start"], teil[-1]["start"] + teil[-1]["dauer"], art))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        werte = ton.mische(zeit, stimme, geraeusche, musik, tmp / "ton.wav")
        print("Ton:", round(werte["lufs"], 1), "LUFS", werte["warnungen"], flush=True)
        titel.titel(titel.gruppiere(worte, 3), tmp / "text.ass")
        ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{B}x{H}", "-r", str(FPS), "-i", "-",
                               "-i", str(tmp / "ton.wav"), "-vf", titel.ass_filter(tmp / "text.ass"), "-c:v", "libx264", "-preset", "veryfast",
                               "-crf", "19", "-maxrate", "12M", "-bufsize", "24M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                               "-movflags", "+faststart", "-shortest", str(ziel)], stdin=subprocess.PIPE)
        for p in plan:
            for b in _bilder(p["clip"], p["ab"], p["dauer"], nah=p["dauer"] >= 2.6 and p["nr"] not in (6, 11, 13, 14)):
                ff.stdin.write(b.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Schnitt fehlgeschlagen.")
    print(f"Film fertig: {ziel}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
