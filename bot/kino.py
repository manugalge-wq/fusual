"""Setzt einen Film zusammen: Stimme, Clips (oder bewegte Startbilder als Ersatz), Farblook, Ton, Untertitel.

python -m bot.kino clips_ordner ziel.mp4
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .bilder import FILM, VORLAGEN
from .bild3d import B, H, Szene
from .clips import name
from .schnitt import fluss, montage, sprecher, titel, ton
from .schnitt.look import Look

FPS, VOR, NACH = 24, 0.35, 0.45      # Luft vor und nach dem gesprochenen Text
# je Szene: Farblook, Sprechstimmung, Übergang in die Szene, Geräusche (Name, Versatz, Lautstärke)
REGIE = {
    1: ("zuhause", "ernst", "schwarz", [("schritte", 0.2, .5)]),
    2: ("zuhause", "traurig", "hart", [("kuehlschrank", 0, .8), ("uhr", 0, .7), ("glas", 3.0, .5)]),
    3: ("strasse", "spannend", "hart", [("regen", 0, .8), ("schritte", 0, .9)]),
    4: ("arbeit", "ernst", "hart", [("papier", 0.3, .8), ("kuehlschrank", 0, .5)]),
    5: ("strasse", "ruhig", "blende", [("regen", 0, .9), ("sandsack", 1.2, .25), ("sandsack", 2.3, .25)]),
    6: ("training", "ruhig", "hart", [("sandsack", 0.4, .8), ("sandsack", 2.6, .6)]),
    7: ("training", "ruhig", "hart", []),
    8: ("training", "spannend", "schwarz", [("schritte", 0, 1.0)]),
    9: ("hoffnung", "hoffnung", "blende", [("schritte", 0.3, .5), ("tuer", 0, .5)]),
    10: ("training", "ernst", "blende", [("publikum", 1.0, .25)]),
    11: ("kampf", "spannend", "hart", [("publikum", 0, .7), ("ringglocke", 0.1, .8)]),
    12: ("kampf", "action", "hart", [("whoosh", 0.5, 1.0), ("einschlag", 1.1, 1.0), ("treffer", 1.1, 1.0)]),
    13: ("kampf", "traurig", "weissblitz", [("herzschlag", 0, 1.0)]),
    14: ("kampf", "spannend", "hart", [("publikum", 0, .5)]),
    15: ("kampf", "action", "hart", [("whoosh", 0.6, 1.0), ("treffer", 1.1, 1.0), ("einschlag", 1.1, .9), ("ringglocke3", 1.7, .8), ("jubel", 1.8, .9)]),
    16: ("hoffnung", "triumph", "blende", [("schritte", 0.2, .4)]),
    17: ("hoffnung", "ruhig", "schwarz", [("ringglocke", 3.6, .3)]),
}
OHNE_TEXT = {12: 2.0, 15: 2.8}
NACHLAUF = 2.6                       # Titelkarte am Ende
MUSIK = [(1, 3, "melancholisch"), (4, 5, "leer"), (6, 10, "aufbau"), (11, 12, "kampf"), (13, 14, "leer"), (15, 15, "kampf"), (16, 17, "hoffnung")]


LOOK_STAERKE = {"arbeit": .45, "zuhause": .6, "training": .6, "strasse": .7, "kampf": .8, "hoffnung": .8}    # Fell soll rot bleiben


def _szene(auftrag):
    """Ein Szenenstück mit Look, stumm, genau `dauer` lang."""
    nr, dauer, clip, ziel = auftrag
    cv2.setNumThreads(1)
    look, k, n = Look(REGIE[nr][0], seed=nr), LOOK_STAERKE[REGIE[nr][0]], round(dauer * FPS)

    def fertig(b, t):
        return cv2.addWeighted(look.frame(b, t), k, b, 1 - k, 0).tobytes()
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{B}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(ziel)], stdin=subprocess.PIPE)
    if clip:
        film = cv2.VideoCapture(str(clip))
        for i in range(n):
            da, b = film.read()
            if da:
                bild = b
            ff.stdin.write(fertig(cv2.resize(bild, (B, H), interpolation=cv2.INTER_CUBIC), i / FPS))
    else:
        s = Szene(VORLAGEN / f"{nr:02}.jpg", {12: "action", 15: "action"}.get(nr, "ruhig"), nr)
        s.teilchen = []              # die schwebenden Punkte sehen in Räumen wie Schnee aus
        for i in range(n):
            ff.stdin.write(fertig(s.frame(i / FPS, dauer), i / FPS))
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError(f"Szene {nr} fehlgeschlagen.")
    return ziel


def main(clips, ziel):
    clips, film = Path(clips), json.loads(FILM.read_text("utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp, zeit, stimme, worte, plan, geraeusche = Path(tmp), 0.0, [], [], [], []
        for s in film["szenen"]:
            nr = s["nr"]
            if s["text"]:
                x, sr, zeiten = sprecher.erzaehle(s["text"], REGIE[nr][1])
                dauer = VOR + len(x) / sr + NACH
                stimme.append((zeit + VOR, x, sr))
                worte += [(w, a + zeit + VOR, e + zeit + VOR) for w, a, e in zeiten]
            else:
                dauer = OHNE_TEXT[nr]
            dauer = round((dauer + (NACHLAUF if nr == 17 else 0)) * FPS) / FPS
            for g, versatz, laut in REGIE[nr][3]:
                laenge = dauer - versatz if g in ("regen", "kuehlschrank", "publikum", "schritte", "uhr", "herzschlag") else None
                geraeusche.append((zeit + versatz, g, laut, laenge))
            c = clips / name(nr)
            plan.append(dict(nr=nr, start=zeit, dauer=dauer, clip=c if c.exists() else None))
            zeit += dauer
        print(f"Länge {zeit:.1f} s, animiert: {[p['nr'] for p in plan if p['clip']]}", flush=True)

        # aus jedem Clip das beste Stück nehmen, auf Länge bringen
        def stueck(p):
            if not p["clip"]:
                return None
            glatt = p["clip"].with_suffix(".hd.mp4")
            if not glatt.exists():
                fluss.fluessig(p["clip"], glatt, FPS)
            a, _ = montage.bestes_stueck(glatt, p["dauer"])
            z = tmp / f"roh{p['nr']}.mp4"
            montage.montiere([dict(datei=glatt, start=a, dauer=p["dauer"], uebergang="hart", tempo=1.0, ruck=False)], z, FPS)
            return z
        auftraege = [(p["nr"], p["dauer"] + 0.6, stueck(p), tmp / f"s{p['nr']}.mp4") for p in plan]
        with ProcessPoolExecutor(3) as pool:
            fertig = list(pool.map(_szene, auftraege))
        stumm = tmp / "stumm.mp4"
        montage.montiere([dict(datei=f, start=0.0, dauer=p["dauer"], uebergang=REGIE[p["nr"]][2], tempo=1.0, ruck=p["nr"] in (12, 15))
                          for f, p in zip(fertig, plan, strict=True)], stumm, FPS)
        print("Schnitt fertig", flush=True)

        von = {p["nr"]: p["start"] for p in plan}
        bis = {p["nr"]: p["start"] + p["dauer"] for p in plan}
        werte = ton.mische(zeit, stimme, geraeusche, [(von[a], bis[b], m) for a, b, m in MUSIK], tmp / "ton.wav")
        print("Ton:", {k: v for k, v in werte.items() if k != "pfad"}, flush=True)
        titel.titel(titel.gruppiere(worte), tmp / "text.ass",
                    karte=(film["titel"], zeit - NACHLAUF + 0.3, zeit - 0.1, "Folge 1"))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(stumm), "-i", str(tmp / "ton.wav"), "-vf", titel.ass_filter(tmp / "text.ass"),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-maxrate", "8M", "-bufsize", "16M", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(ziel)], check=True)
    print(f"Film fertig: {ziel}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
