"""Echte Animation: Eine Video-KI bewegt die Figuren aus einem Startbild (Gratis-Kontingent von Hugging Face).

python -m bot.animation    erstellt genau eine Testszene
"""
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml

from . import ablage, ki

RAUM = "zerogpu-aoti/wan2-2-fp8da-aoti-faster"   # Wan 2.2 14B, Bild zu Video
WURZEL = Path(__file__).resolve().parent.parent

BILD = ("Full body shot of a young anthropomorphic red panda boxer in a worn blue hoodie, grey sweatpants and red boxing gloves, "
        "fighting stance in an underground boxing ring, facing a huge anthropomorphic rhino fighter in a leather vest and long trousers. "
        "Both fully clothed, whole bodies visible, dust in the spotlights, cheering crowd in the background. "
        "Vertical composition. No text, no letters.")
BEWEGUNG = ("Anime fight scene. The red panda ducks under a heavy punch, steps forward and throws a fast uppercut with his whole body. "
            "The rhino staggers backwards. Legs, arms, torso and head move dynamically, the hoodie flutters, dust flies, the crowd cheers. "
            "Fluid hand-drawn anime animation, dynamic camera.")


def _pfad(x):
    """Gradio liefert je nach Version einen Pfad, ein Wörterbuch oder verschachtelte Werte."""
    while not isinstance(x, (str, Path)):
        x = x["video"] if isinstance(x, dict) and "video" in x else x["path"] if isinstance(x, dict) else x[0]
    return Path(x)


def animiere(bild, bewegung, ziel, sekunden=5.0):
    from gradio_client import Client, handle_file
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise ki.KIFehler("HF_TOKEN fehlt.")
    ergebnis = Client(RAUM, token=token).predict(
        input_image=handle_file(str(bild)), prompt=bewegung, steps=6, duration_seconds=sekunden,
        guidance_scale=1, guidance_scale_2=1, seed=42, randomize_seed=True, api_name="/generate_video")
    shutil.copy(_pfad(ergebnis), ziel)
    return ziel


def main():
    cfg = yaml.safe_load((WURZEL / "config.yaml").read_text("utf-8"))
    aus = WURZEL / "ausgabe"
    aus.mkdir(exist_ok=True)
    name = f"animation-{datetime.now():%y%m%d%H%M}"
    bild = aus / f"{name}.jpg"
    ki.bild(cfg, f"{cfg['geschichten']['bildstil'].strip()}. {BILD}", bild)
    print("Startbild fertig")
    video = animiere(bild, BEWEGUNG, aus / f"{name}.mp4")
    print("Animation fertig: " + (ablage.hochladen(video) if os.environ.get("GITHUB_REPOSITORY") else str(video)))


if __name__ == "__main__":
    try:
        from .__main__ import schluessel_saeubern
        schluessel_saeubern()
        main()
    except Exception as e:
        print("::error::" + " ".join(f"{type(e).__name__}: {e}".split())[:600])
        sys.exit(1)
