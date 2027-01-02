"""Startbilder eines festen Drehbuchs: erst ein Bild je Figur, dann alle Szenen mit diesen Figuren als Vorlage.

python -m bot.bilder ["3,7"]    zeichnet alle oder nur die genannten Szenen neu
"""
import json
import os
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import yaml

from . import ablage, ki

WURZEL = Path(__file__).resolve().parent.parent
NAME = os.environ.get("FILM", "").strip() or "menschen"
FILM = WURZEL / "filme" / f"{NAME}.json"
VORLAGEN = WURZEL / "state" / "filme" / NAME      # wird mit dem Stand gespeichert
STIL = ("Hand-drawn 2D anime film still, traditional cel animation, clean confident ink lines, flat cel shading with two tones, expressive natural body language, "
        "detailed hand-painted gouache background, cinematic composition, natural film colours, not 3D, not glossy, not a photo")
ENDE = "Every character is fully clothed. Vertical composition. No text, no letters, no signs, no watermark."
ORT = ("Empty narrow old apartment stairwell without any people, worn wooden steps, brown wooden banister, cracked grey plaster walls, "
       "one small landing window, low-angle view up the stairs, soft daylight")


def klein(pfad, kopf=False):
    """Vorlage unter 512 Pixel. kopf: nur Kopf und Oberkörper, sonst übernimmt die KI auch die steife Haltung."""
    b = cv2.imread(str(pfad))
    if kopf:
        b = b[:int(len(b) * .5), int(b.shape[1] * .14):int(b.shape[1] * .86)]
    f = 511 / max(b.shape[:2])
    return cv2.imencode(".jpg", cv2.resize(b, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def namen(film, szene):
    return [n for n in film["figuren"] if re.search(rf"\b{n}\b", szene["bild"])]


def prompt(film, szene, figuren, ort):
    text = szene["bild"]
    for n in film["figuren"]:
        text = re.sub(rf"\b{n}\b", f"the {_kurz(film, n)}", text)
    teile = [film.get("stil", STIL), text]
    for i, n in enumerate(figuren):
        teile.append(f"The {_kurz(film, n)} has the same face, hair or fur and clothes as the character in image {i}, but a completely different pose, "
                     f"seen as described above: {film['figuren'][n]}. Only one of him or her" + ("" if "kurz" in film else ", at most one tail"))
    if ort:
        teile.append(f"Same staircase, walls and banister as in image {len(figuren)}, but with the camera angle and light described above")
    return ". ".join(t.strip().rstrip(".") for t in teile) + ". " + ENDE


def _kurz(film, name):
    return {"Panda": "young red panda man", "Mutter": "red panda mother", "Vater": "red panda father",
            "Trainerin": "badger woman", "Nashorn": "rhinoceros boxer", **film.get("kurz", {})}[name]


def main(auswahl=""):
    cfg = yaml.safe_load((WURZEL / "config.yaml").read_text("utf-8"))
    film = json.loads(FILM.read_text("utf-8"))
    VORLAGEN.mkdir(parents=True, exist_ok=True)
    nummern = [int(x) for x in re.findall(r"\d+", auswahl)] or [s["nr"] for s in film["szenen"]]
    fehler = 0
    for n, aussehen in film["figuren"].items():
        if not (VORLAGEN / f"{n}.jpg").exists():
            ki.bild(cfg, f"{film.get('stil', STIL)}. Character design sheet, one single character, full body, standing, front view, neutral pose, "
                         f"plain light grey background: {aussehen}. {ENDE}", VORLAGEN / f"{n}.jpg")
            print(f"Figur {n} fertig")
    if not (VORLAGEN / "Ort.jpg").exists():
        ki.bild(cfg, f"{film.get('stil', STIL)}. {ORT}. {ENDE}", VORLAGEN / "Ort.jpg")
    for s in film["szenen"]:
        if s["nr"] not in nummern:
            continue
        figuren = namen(film, s)
        ort = VORLAGEN / "Ort.jpg" if s.get("ort") else None
        vorlagen = [klein(VORLAGEN / f"{n}.jpg", kopf=True) for n in figuren] + ([klein(ort)] if ort else [])
        try:
            ki.bild(cfg, prompt(film, s, figuren, ort), VORLAGEN / f"{s['nr']:02}.jpg", vorlagen)
            print(f"Szene {s['nr']} fertig")
        except ki.KIFehler as e:
            fehler += 1
            print(f"::warning::Szene {s['nr']}: {str(e)[:300]}")
            if "daily free allocation" in str(e):      # heute kommt kein Bild mehr
                break
    paket = WURZEL / f"bilder-{datetime.now():%y%m%d%H%M}.zip"
    with zipfile.ZipFile(paket, "w") as z:
        for b in sorted(VORLAGEN.glob("*.jpg")):
            z.write(b, b.name)
    print("Paket: " + (ablage.hochladen(paket) if os.environ.get("GITHUB_REPOSITORY") else str(paket)))
    if fehler and not any((VORLAGEN / f"{n:02}.jpg").exists() for n in nummern):
        raise RuntimeError("Kein Bild wurde fertig.")


if __name__ == "__main__":
    try:
        from .__main__ import schluessel_saeubern
        schluessel_saeubern()
        main(*sys.argv[1:2])
    except Exception as e:
        print("::error::" + " ".join(f"{type(e).__name__}: {e}".split())[:600])
        sys.exit(1)
