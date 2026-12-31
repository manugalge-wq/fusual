"""python -m bot            Tageslauf: auswerten, entscheiden, drehen, einplanen
python -m bot --probe    Videos drehen, aber nichts veröffentlichen
python -m bot --pruefen  nur die Zugänge testen"""
import argparse
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import yaml

from . import ablage, buffer, film, ki, story, strategie

WURZEL = Path(__file__).resolve().parent.parent
STAND, AUSGABE = WURZEL / "state" / "stories.json", WURZEL / "ausgabe"


def schluessel_saeubern():
    """Beim Kopieren rutschen leicht Leerzeichen oder Zeilenumbrüche mit. Zeigt nie den Inhalt an."""
    for name in ("GEMINI_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "BUFFER_API_KEY"):
        wert = os.environ.get(name, "")
        if len(wert.split()) > 1:
            raise ki.KIFehler(f"{name} enthält mehrere Wörter oder Zeilen. Bitte nur den Schlüssel selbst eintragen.")
        os.environ[name] = wert.strip()
        if not wert.isascii():
            raise ki.KIFehler(f"{name} enthält ungültige Zeichen. Bitte neu kopieren und eintragen.")
    konto = os.environ["CLOUDFLARE_ACCOUNT_ID"]
    if konto and not re.fullmatch(r"[0-9a-fA-F]{32}", konto):
        raise ki.KIFehler("CLOUDFLARE_ACCOUNT_ID ist keine Account-ID (32 Zeichen, nur 0-9 und a-f).")


def laden():
    return json.loads(STAND.read_text("utf-8")) if STAND.exists() else {"stories": [], "verworfen": [], "letzter_tag": ""}


def speichern(stand):
    STAND.parent.mkdir(exist_ok=True)
    neu = STAND.with_suffix(".tmp")
    neu.write_text(json.dumps(stand, ensure_ascii=False, indent=1), "utf-8")
    neu.replace(STAND)


def termine(cfg, jetzt, anzahl):
    """Freie Uhrzeiten von heute; sind sie vorbei, geht es im Stundentakt weiter."""
    tz = ZoneInfo(cfg["zeitzone"])
    heute = jetzt.astimezone(tz)
    plan = []
    for u in cfg["uhrzeiten"]:
        h, m = map(int, u.split(":"))
        t = heute.replace(hour=h, minute=m, second=0, microsecond=0).astimezone(timezone.utc)
        if t > jetzt + timedelta(minutes=45):
            plan.append(t)
    while len(plan) < anzahl:
        plan.append(max(plan[-1] if plan else jetzt, jetzt) + timedelta(hours=1))
    return plan[:anzahl]


def figurenbild(cfg, s, d, tmp):
    """Referenzbild der Figuren; bleibt für alle Folgen einer Geschichte gleich. Ohne Figuren oder bei Fehler: None."""
    pfad = STAND.parent / "figuren" / f"{s['id']}.jpg"
    if pfad.exists():
        return pfad.read_bytes()
    if not d["figuren"]:
        return None
    try:
        ki.bild(cfg, story.figurenprompt(cfg, d), tmp / "figuren.jpg")
    except ki.KIFehler as e:
        print(f"  Ohne Figuren-Referenz weiter ({e})")
        return None
    bild = cv2.imread(str(tmp / "figuren.jpg"))
    faktor = 511 / max(bild.shape[:2])
    klein = cv2.resize(bild, None, fx=faktor, fy=faktor, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", klein, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def drehen(cfg, s):
    """Drehbuch, Bilder, Stimme, Schnitt. Gibt (drehbuch, datei, figurenbild) zurück."""
    d = story.drehbuch(cfg, s)
    folge = len(s["folgen"]) + 1
    AUSGABE.mkdir(exist_ok=True)
    datei = AUSGABE / f"{s['id']}-{folge}.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        referenz = figurenbild(cfg, s, d, tmp)
        szenen = []
        for i, szene in enumerate(d["szenen"]):
            bild = tmp / f"bild{i}.jpg"
            mit = any(n.lower() in szene["bild"].lower() for n in d["figuren"])
            ki.bild(cfg, story.bildprompt(cfg, d, szene), bild, referenz if mit else None)
            szenen.append((szene["text"], bild, szene["stimmung"]))
        laenge = film.baue(tmp, szenen, datei)
    print(f"  Video fertig: {datei.name}, {laenge:.0f} s")
    return d, datei, referenz


def tageslauf(probe=False, erzwingen=False):
    cfg = yaml.safe_load((WURZEL / "config.yaml").read_text("utf-8"))
    jetzt = datetime.now(timezone.utc)
    stand, probleme = laden(), []
    stories = stand["stories"]
    org, kan = (None, {}) if probe else buffer.kanaele(cfg["plattformen"])

    if not probe:
        for p in set(cfg["plattformen"]) - set(kan):
            probleme.append(f"{p} ist in Buffer nicht verbunden.")
        try:
            for m in strategie.bewerte(stories, buffer.aufrufe(org, list(kan.values())), cfg, jetzt):
                print(m)
            for weg in stories:   # Referenzbilder beendeter Geschichten werden nicht mehr gebraucht
                if weg["status"] == "papierkorb":
                    (STAND.parent / "figuren" / f"{weg['id']}.jpg").unlink(missing_ok=True)
            bekannt = {p: s["titel"] for s in stories for f in s["folgen"] for p in f["posts"].values()}
            gemeldet = stand.setdefault("gemeldete_fehler", [])
            for pid, grund in buffer.fehlgeschlagen(org, list(kan.values())).items():
                if pid in bekannt and pid not in gemeldet:
                    gemeldet.append(pid)
                    probleme.append(f"Post nicht veröffentlicht ({bekannt[pid]}): {grund}")
        except buffer.BufferFehler as e:   # Auswertung darf das Drehen nicht verhindern
            probleme.append(f"Auswertung nicht möglich: {e}")
        speichern(stand)

    tag = jetzt.astimezone(ZoneInfo(cfg["zeitzone"])).date().isoformat()
    if stand["letzter_tag"] == tag and not (probe or erzwingen):
        print("Für heute ist schon alles geplant.")
        return probleme

    v = cfg["videos_pro_tag"]
    serien = [] if probe else strategie.serien_heute(stories, cfg)
    fmin, fmax = max(1, v["min"] - len(serien)), v["max"] - len(serien)
    titel = [s["titel"] for s in stories]
    gut = [f"{s['titel']}: {s['idee']}" for s in stories if s["status"] == "serie"][-8:]
    schlecht = [s["titel"] for s in stories if s["status"] == "papierkorb"][-8:]
    alle = story.ideen(cfg, fmax, titel[-60:], gut, schlecht)
    neu = strategie.neue_auswaehlen(alle, fmin, fmax)
    stand["verworfen"] = (stand["verworfen"] + [{"titel": i["titel"], "chance": i["chance"], "tag": tag}
                                                for i in alle if i not in neu])[-200:]
    kandidaten = serien + [{
        "id": f"{jetzt:%y%m%d%H%M}-{n}", "titel": i["titel"], "idee": i["idee"], "chance": i["chance"],
        "status": "test",
        "figuren": {}, "folgen": []} for n, i in enumerate(neu)]
    if probe:
        kandidaten = kandidaten[:1]
    zeiten = termine(cfg, jetzt, len(kandidaten))
    fertig = 0
    for s, wann in zip(kandidaten, zeiten):
        folge = len(s["folgen"]) + 1
        print(f"{'Serie, Folge ' + str(folge) if folge > 1 else 'Neu'}: {s['titel']} (KI-Prognose {s['chance']:.0f}/100)")
        try:
            d, datei, referenz = drehen(cfg, s)
            if probe:
                (datei.with_suffix(".json")).write_text(json.dumps(d, ensure_ascii=False, indent=1), "utf-8")
                fertig += 1
                if os.environ.get("GITHUB_REPOSITORY"):
                    print("  Direkter Link: " + ablage.hochladen(datei))
                continue
            url = ablage.hochladen(datei)
            asset = buffer.asset(url, org)
        except Exception as e:   # ein kaputtes Video soll die anderen nicht aufhalten
            probleme.append(f"{s['titel']}: {type(e).__name__}: {e}")
            continue
        wann = max(wann, datetime.now(timezone.utc) + timedelta(minutes=10))
        kurz = d["titel"] + (f" (Teil {folge})" if folge > 1 else "")
        text = f"{kurz}\n\n{d['beschreibung']}\n\nMit KI erstellt, Geschichte frei erfunden.\n{' '.join(d['hashtags'])}"
        eintrag = {"titel": kurz, "zusammenfassung": d["zusammenfassung"], "geplant": wann.isoformat(),
                   "posts": {}, "aufrufe": {}, "punkte": None}
        for p, kanal in kan.items():
            try:
                eintrag["posts"][p] = buffer.plane(p, kanal, asset, kurz, text, wann)
            except buffer.BufferFehler as e:
                probleme.append(f"{kurz}, {p}: {e}")
        if eintrag["posts"]:
            if folge == 1:
                s["figuren"] = d["figuren"]
                stories.append(s)
                if referenz:
                    (STAND.parent / "figuren").mkdir(parents=True, exist_ok=True)
                    (STAND.parent / "figuren" / f"{s['id']}.jpg").write_bytes(referenz)
            s["folgen"].append(eintrag)
            stand["letzter_tag"] = tag
            fertig += 1
            speichern(stand)   # sofort sichern, damit nichts doppelt gepostet wird
            print(f"  Geplant für {wann.astimezone(ZoneInfo(cfg['zeitzone'])):%H:%M} Uhr: {', '.join(eintrag['posts'])}")
        datei.unlink()
    if not probe:
        speichern(stand)
        try:
            ablage.aufraeumen(jetzt)
        except Exception as e:
            print(f"Aufräumen übersprungen: {e}")
        if fertig < v["min"]:
            probleme.append(f"Nur {fertig} statt mindestens {v['min']} Videos geschafft.")
    elif not fertig:
        probleme.append("Probevideo nicht geschafft.")
    return probleme


def pruefen():
    cfg, probleme = yaml.safe_load((WURZEL / "config.yaml").read_text("utf-8")), []

    def versuch(name, f):
        try:
            print(f"OK      {name}: {f()}")
        except Exception as e:
            print(f"FEHLER  {name}: {e}")
            probleme.append(name)
    with tempfile.TemporaryDirectory() as t:
        versuch("Text-KI", lambda: ki.frage(cfg, 'Antworte nur mit {"ok": true}'))
        versuch("Bild-KI", lambda: ki.bild(cfg, "a happy cat", Path(t) / "x.jpg") or "Bild erstellt")
        versuch("Buffer", lambda: ", ".join(buffer.kanaele(cfg["plattformen"])[1]))
    return probleme


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--probe", action="store_true")
    a.add_argument("--pruefen", action="store_true")
    a.add_argument("--erzwingen", action="store_true", help="auch wenn heute schon geplant wurde")
    a = a.parse_args()
    try:
        schluessel_saeubern()
        probleme = pruefen() if a.pruefen else tageslauf(a.probe, a.erzwingen)
    except (ki.KIFehler, buffer.BufferFehler) as e:
        probleme = [str(e)]
    for p in probleme:
        print("::error::" + " ".join(p.split()))
    sys.exit(bool(probleme))
