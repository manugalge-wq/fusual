"""Entscheidet, welche Geschichten weitergehen und welche in den Papierkorb kommen.

Status: test -> serie oder papierkorb; serie -> papierkorb, wenn sie nachlässt.
"""
from datetime import datetime
from statistics import median


def bewerte(stories, aufrufe, cfg, jetzt):
    """Hält die Aufrufe nach 48 Stunden fest, vergleicht mit dem Kanal und entscheidet.
    Gibt lesbare Entscheidungen zurück."""
    a = cfg["auswahl"]
    folgen = [(s, f) for s in stories for f in s["folgen"]]
    for _, f in folgen:
        alter = (jetzt - datetime.fromisoformat(f["geplant"])).total_seconds() / 3600
        if alter < a["bewertung_nach_stunden"]:
            continue
        for plattform, post in f["posts"].items():
            wert = aufrufe.get(post)
            # 0 kann auch heißen: Buffer hat die Zahlen noch nicht geholt
            if plattform not in f["aufrufe"] and wert is not None and (wert > 0 or alter >= 96):
                f["aufrufe"][plattform] = wert

    for s, f in folgen:
        if f["punkte"] is not None or not f["aufrufe"]:
            continue
        alter = (jetzt - datetime.fromisoformat(f["geplant"])).total_seconds() / 3600
        if len(f["aufrufe"]) < len(f["posts"]) and alter < 96:
            continue   # auf die übrigen Plattformen noch kurz warten
        verhaeltnisse = []
        for plattform, wert in f["aufrufe"].items():
            andere = [g["aufrufe"][plattform] for _, g in folgen if g is not f and plattform in g["aufrufe"]][-30:]
            if len(andere) >= a["vergleichsvideos"]:
                verhaeltnisse.append(wert / max(1, median(andere)))
        if verhaeltnisse:
            f["punkte"] = round(sum(verhaeltnisse) / len(verhaeltnisse), 2)

    meldungen = []
    for s in stories:
        bewertet = [f for f in s["folgen"] if f["punkte"] is not None]
        if not bewertet:
            continue
        letzte = bewertet[-1]
        summe = sum(letzte["aufrufe"].values())
        if s["status"] == "test":
            viral = letzte["punkte"] >= a["viral_ab"] and summe >= a["viral_min_aufrufe"]
            s["status"] = "serie" if viral else "papierkorb"
            s["grund"] = f"{summe} Aufrufe, {letzte['punkte']}x Kanalschnitt"
            meldungen.append(f"{'WEITER' if viral else 'PAPIERKORB'}: {s['titel']} ({s['grund']})")
        elif s["status"] == "serie" and len(bewertet) >= 2 and \
                all(f["punkte"] < a["serie_stoppt_unter"] for f in bewertet[-2:]):
            s["status"] = "papierkorb"
            s["grund"] = "zwei schwache Folgen hintereinander"
            meldungen.append(f"SERIE BEENDET: {s['titel']}")
    return meldungen


def staerke(s):
    p = [f["punkte"] for f in s["folgen"] if f["punkte"] is not None]
    return p[-1] if p else 0


def serien_heute(stories, cfg):
    laufend = sorted((s for s in stories if s["status"] == "serie"), key=staerke, reverse=True)
    # mindestens ein Platz bleibt für neue Geschichten
    return laufend[:min(cfg["auswahl"]["serien_gleichzeitig"], cfg["videos_pro_tag"]["max"] - 1)]


def neue_auswaehlen(ideen, frei_min, frei_max):
    """Die KI bestimmt innerhalb der Grenzen selbst, wie viele Ideen gut genug sind (ab 70 von 100)."""
    gut = [i for i in ideen if i["chance"] >= 70]
    return ideen[:max(frei_min, min(frei_max, len(gut)))]
