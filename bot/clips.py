"""Animiert die Startbilder eines Films mit Wan 2.2, bis alle Szenen da sind oder das Tageskontingent leer ist.

python -m bot.clips ["3,7"]    genannte Szenen neu, sonst alle noch fehlenden. Rohclips liegen im Release "videos".
"""
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from . import ablage, animation, bilder
from .bilder import FILM, NAME, VORLAGEN

STIL = ("High-end 3D animated feature film, lively exaggerated acting, consistent character design, face and clothes stay exactly the same, natural weight and timing, "
        "one continuous shot. ")


def name(nr):
    return f"film-{NAME}-{nr:02}.mp4"


def vorhanden():
    r = ablage._gh("release", "view", ablage.TAG, "-R", os.environ["GITHUB_REPOSITORY"], "--json", "assets", pruefen=False)
    return {a["name"] for a in json.loads(r.stdout)["assets"]} if not r.returncode else set()


def main(auswahl=""):
    film = json.loads(FILM.read_text("utf-8"))
    nummern = [int(x) for x in re.findall(r"\d+", auswahl)]
    da, fertig = vorhanden(), 0
    offen = [s for s in film["szenen"] if (s["nr"] in nummern if nummern else name(s["nr"]) not in da)]
    offen.sort(key=lambda s: nummern.index(s["nr"]) if nummern else s["nr"])
    ohne_bild = [str(s["nr"]) for s in offen if not (VORLAGEN / f"{s['nr']:02}.jpg").exists()]
    if ohne_bild:
        bilder.main(",".join(ohne_bild))
        offen = [s for s in offen if (VORLAGEN / f"{s['nr']:02}.jpg").exists()]
    for s in offen:
        with tempfile.TemporaryDirectory() as tmp:
            ziel, t = Path(tmp) / name(s["nr"]), time.time()
            try:
                for schritte, sek in ((4, 4.0), (4, 3.0)):      # sparsamer, wenn das Kontingent knapp wird
                    try:
                        animation.wan(VORLAGEN / f"{s['nr']:02}.jpg", STIL + s["bewegung"], ziel, sek, schritte)
                        break
                    except Exception as e:
                        if "quota" not in str(e).lower() or (schritte, sek) == (4, 3.0):
                            raise
                        print(f"  Szene {s['nr']} mit {schritte} Schritten, {sek:.0f} s: {str(e)[:110]}")
            except Exception as e:
                text = " ".join(f"{type(e).__name__}: {e}".split())[:400]
                print(f"::warning::Szene {s['nr']}: {text}")
                if "quota" in text.lower():
                    break
                continue
            fertig += 1
            print(f"Clip {s['nr']} in {time.time() - t:.0f} s: {ablage.hochladen(ziel)}")
    print(f"Clips neu: {fertig}, offen: {len(offen) - fertig}")
    if offen and not fertig:
        raise RuntimeError("Kein Clip wurde fertig.")


if __name__ == "__main__":
    try:
        from .__main__ import schluessel_saeubern
        schluessel_saeubern()
        main(*sys.argv[1:2])
    except Exception as e:
        print("::error::" + " ".join(f"{type(e).__name__}: {e}".split())[:600])
        sys.exit(1)
