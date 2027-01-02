"""Echte Animation: Eine Video-KI bewegt die Figuren aus einem Startbild (Gratis-Kontingent von Hugging Face).

python -m bot.animation    erstellt genau eine Testszene
"""
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import yaml

from . import ablage, ki
from .bild3d import B, H, _hochkant, vierfach

WURZEL = Path(__file__).resolve().parent.parent

BILD = ("Mid-action full body shot: a young anthropomorphic red panda boxer in a blue hoodie, grey sweatpants and red boxing gloves "
        "leaps through the air towards the viewer's right, fist pulled back, hoodie flying. A huge anthropomorphic rhino fighter in a "
        "leather vest and long trousers swings a massive punch at him. Both fully clothed, whole bodies visible, extreme dynamic poses, "
        "strong foreshortening, dust and sweat in the spotlights, underground boxing ring, cheering crowd. "
        "Vertical composition. No text, no letters.")
BEWEGUNG = ("High-energy anime fight, action starts immediately in the first frame. The red panda twists in mid-air past the rhino's fist, "
            "lands, spins and slams a powerful uppercut into the rhino's chin. The rhino's head snaps back, his whole body lifts off and "
            "crashes into the ropes, which bounce. Fast full-body movement with weight and follow-through, clothes and fur react to every motion, "
            "impact shockwave, dust burst, camera tracks the fighters in one continuous shot. Sakuga quality hand-drawn anime animation.")
NEGATIV = ("static, still image, slow start, frozen pose, extra limbs, extra arms, deformed hands, fused fingers, duplicate character, "
           "morphing, blurry, low quality, text, subtitles, watermark")


def _pfad(x):
    """Gradio liefert je nach Version einen Pfad, ein Wörterbuch oder verschachtelte Werte."""
    while not isinstance(x, (str, Path)):
        x = x["video"] if isinstance(x, dict) and "video" in x else x["path"] if isinstance(x, dict) else x[0]
    return Path(x)


def _raum(name):
    from gradio_client import Client
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise ki.KIFehler("HF_TOKEN fehlt.")
    return Client(name, token=token)


def wan(bild, bewegung, ziel, sekunden=5.0, schritte=8):
    """Wan 2.2 14B"""
    from gradio_client import handle_file
    erg = _raum("zerogpu-aoti/wan2-2-fp8da-aoti-faster").predict(
        input_image=handle_file(str(bild)), prompt=bewegung, negative_prompt=NEGATIV, steps=schritte, duration_seconds=sekunden,
        guidance_scale=1, guidance_scale_2=1, seed=42, randomize_seed=True, api_name="/generate_video")
    shutil.copy(_pfad(erg), ziel)


def ltx(bild, bewegung, ziel, ton=None, sekunden=3):
    """LTX-2.5. ton: fertige Tonspur, die Lippen bewegen sich dazu."""
    from gradio_client import handle_file
    raum = _raum("alexnasa/ltx-2-TURBO")
    mehr = dict(duration=sekunden, audio_path=handle_file(str(ton)), enhance_prompt=False) if ton else {}
    try:
        erg = raum.predict(first_frame=handle_file(str(bild)), end_frame=None, prompt=bewegung, generation_mode="Image-to-Video",
                           width=704, height=1280, randomize_seed=True, api_name="/generate_video", **mehr)
    except (TypeError, ValueError):   # Felder haben sich geändert: Beschreibung ins Protokoll
        raum.view_api()
        raise
    shutil.copy(_pfad(erg), ziel)


def veredeln(quelle, ziel, fps=60):
    """Full HD per Anime-KI und weiche Zwischenbilder."""
    film = cv2.VideoCapture(str(quelle))
    rate = film.get(cv2.CAP_PROP_FPS) or 16
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{B}x{H}", "-r", str(rate),
                           "-i", "-", "-vf", f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1:scd=fdiff", "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ziel)],
                          stdin=subprocess.PIPE)
    zahl = 0
    while True:
        da, roh = film.read()
        if not da:
            break
        ff.stdin.write(cv2.resize(vierfach(_hochkant(roh)), (B, H), interpolation=cv2.INTER_AREA).tobytes())
        zahl += 1
    ff.stdin.close()
    if ff.wait() or not zahl:
        raise RuntimeError("Veredeln fehlgeschlagen.")


def main():
    cfg = yaml.safe_load((WURZEL / "config.yaml").read_text("utf-8"))
    aus = WURZEL / "ausgabe"
    aus.mkdir(exist_ok=True)
    name, fertig = f"animation-{datetime.now():%y%m%d%H%M}", 0
    bild = aus / f"{name}.jpg"
    ki.bild(cfg, f"{cfg['geschichten']['bildstil'].strip()}. {BILD}", bild)
    for kurz, funktion in (("wan", wan), ("ltx", ltx)):
        try:
            t = time.time()
            roh, schoen = aus / f"{name}-{kurz}-roh.mp4", aus / f"{name}-{kurz}.mp4"
            funktion(bild, BEWEGUNG, roh)
            print(f"{kurz}: animiert in {time.time() - t:.0f} s")
            veredeln(roh, schoen)
            print(f"{kurz} fertig: " + (ablage.hochladen(schoen) if os.environ.get("GITHUB_REPOSITORY") else str(schoen)))
            fertig += 1
        except Exception as e:   # das andere Modell trotzdem versuchen
            print(f"::warning::{kurz}: " + " ".join(f"{type(e).__name__}: {e}".split())[:600])
    if not fertig:
        raise RuntimeError("Keine Video-KI hat geliefert.")


if __name__ == "__main__":
    try:
        from .__main__ import schluessel_saeubern
        schluessel_saeubern()
        main()
    except Exception as e:
        print("::error::" + " ".join(f"{type(e).__name__}: {e}".split())[:600])
        sys.exit(1)
