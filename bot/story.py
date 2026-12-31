"""Ideen, Vorauswahl und Drehbücher."""
import random

from . import ki

REGELN = """Feste Regeln:
- Die Geschichte endet IMMER gut und in sich abgeschlossen.
- Nur frei erfundene Figuren. Keine echten Personen, Marken oder bekannten Film- und Comicfiguren.
- Jugendfrei: kein Blut, keine Verletzungen im Detail (sportliche Wettkämpfe sind erlaubt), nichts Sexuelles, kein Hass, keine Gesundheits- oder Finanztipps.
- Nicht als wahre Begebenheit ausgeben."""


def ideen(cfg, anzahl, bisher, gut, schlecht):
    g = cfg["geschichten"]
    n = cfg["auswahl"]["ideen_pro_tag"]
    welten = random.sample(g["welten"], min(n, len(g["welten"])))
    prompt = f"""Du entwickelst Kurzvideo-Geschichten für Reels, TikTok und Shorts. Sprache: {g['sprache']}.
Art der Geschichten: {g['art']}
{REGELN}

Das lief auf diesem Kanal gut: {gut or 'noch keine Daten'}
Das lief schlecht: {schlecht or 'noch keine Daten'}
Schon benutzt, nicht wiederholen: {bisher or 'nichts'}

Denke dir {n} Ideen aus, je eine für diese Welten: {'; '.join(welten)}.
Hauptfiguren, Konflikte und Titel müssen sich klar unterscheiden. Höchstens eine Idee dreht sich um Rennen oder Turniere.
Vermeide Titel nach dem Muster "Der mutige X und das große Y". Beurteile danach jede streng wie ein Redakteur:
Wie wahrscheinlich bleibt man nach den ersten 2 Sekunden dran, schaut bis zum Ende und teilt das Video?
Nutze die ganze Skala von 0 bis 100.

Antworte nur als JSON:
{{"ideen": [{{"titel": "...", "idee": "2-3 Sätze mit Konflikt, Wendung und gutem Ende", "einstieg": "erster Satz", "chance": 0, "grund": "kurz"}}]}}"""

    def pruefen(d):
        liste = [i for i in d["ideen"] if i["titel"] and i["idee"]]
        for i in liste:
            i["chance"] = float(i["chance"])
        if len(liste) < anzahl:
            raise ValueError("zu wenige Ideen")
        return sorted(liste, key=lambda i: -i["chance"])

    return ki.frage(cfg, prompt, pruefen)


def _pruefe_drehbuch(cfg, d):
    szenen = d["szenen"]
    if not 5 <= len(szenen) <= 12:
        raise ValueError(f"{len(szenen)} Szenen statt {cfg['geschichten']['szenen']}")
    woerter = 0
    for s in szenen:
        # Zwei getrennte Sätze: kleine Modelle schreiben sonst viel zu kurze Szenen
        if "satz1" in s:
            s["text"] = " ".join(x if x[-1:] in ".!?…" else x + "." for x in (str(s.pop("satz1")).strip(), str(s.pop("satz2")).strip()) if x)
        if not s["text"].strip() or not s["bild"].strip():
            raise ValueError("leere Szene")
        woerter += len(s["text"].split())
        if s.get("stimmung") not in ("ruhig", "spannend", "action"):
            s["stimmung"] = "spannend"
    ziel = cfg["geschichten"]["woerter"]
    if not ziel * 0.65 <= woerter <= ziel * 1.6:
        raise ValueError(f"alle Szenentexte zusammen haben {woerter} Wörter, es sollen etwa {ziel} sein")
    d["titel"], d["beschreibung"] = d["titel"].strip()[:80], d["beschreibung"].strip()[:600]
    d["figuren"] = {str(k): str(v) for k, v in d["figuren"].items()}
    d["hashtags"] = ["#" + str(h).strip().lstrip("#").replace(" ", "") for h in d["hashtags"]][:5]
    if not d["titel"] or not d["zusammenfassung"]:
        raise ValueError("Titel oder Zusammenfassung fehlt")
    return d


def drehbuch(cfg, story):
    """Schreibt die nächste Folge. Eine zweite KI-Runde prüft Regeln und Ende."""
    g = cfg["geschichten"]
    folge = len(story["folgen"]) + 1
    auftrag = f"Titel: {story['titel']}\nIdee: {story['idee']}"
    if folge > 1:
        bisher = "\n".join(f"Folge {i}: {f['zusammenfassung']}" for i, f in enumerate(story["folgen"], 1))
        auftrag += (f"\nDas ist Folge {folge} einer erfolgreichen Serie. Bisher:\n{bisher}\n"
                    f"Feste Figuren, unverändert übernehmen: {story['figuren']}\n"
                    "Neues Abenteuer mit denselben Figuren, auch für neue Zuschauer verständlich.")
    basis = f"""Schreibe das Drehbuch für ein Kurzvideo. Sprache: {g['sprache']}.
{auftrag}
{REGELN}

- Genau {g['szenen']} Szenen, zusammen etwa {g['woerter']} gesprochene Wörter.
  Jede Szene hat zwei vollständige Sätze ("satz1" und "satz2") mit je 7 bis 11 Wörtern.
  Beispiel: "satz1": "Jede Nacht schleicht Mio heimlich in die kalte Backstube.", "satz2": "Denn ohne sein Brot muss die kleine Schwester hungern."
- Szene 1 beginnt mitten im Problem und macht sofort neugierig. Keine Begrüßung.
- Szene 1 oder 2 sagt klar, was die Hauptfigur will und warum es ihr so wichtig ist.
- Zahlen ausschreiben, keine Emojis im gesprochenen Text.
- "bild": englische Bildbeschreibung, was genau zu sehen ist. Figuren beim Namen nennen. Keine Schrift im Bild.
  Immer mitten in einer Bewegung, mit klarem Vordergrund und tiefem Hintergrund. Blickwinkel von Szene zu Szene wechseln.
- "stimmung": "ruhig", "spannend" oder "action", passend zur Szene.
- "figuren": Name -> genaue englische Beschreibung des Aussehens (Art, Alter, Farben, Kleidung).
  Jede menschenähnliche Figur, auch Tiere auf zwei Beinen, trägt Oberteil und Hose oder ein Kleid.

Antworte nur als JSON:
{{"titel": "...", "beschreibung": "1-2 Sätze mit Frage an die Zuschauer", "hashtags": ["..."],
"figuren": {{"Name": "english description"}}, "zusammenfassung": "2 Sätze inklusive Ende",
"szenen": [{{"satz1": "gesprochen", "satz2": "gesprochen", "bild": "english", "stimmung": "spannend"}}]}}"""
    mangel = ""
    for versuch in range(3):
        d = ki.frage(cfg, basis + (f"\n\nDein letzter Entwurf hatte diesen Mangel, behebe ihn: {mangel}" if mangel else ""),
                     lambda x: _pruefe_drehbuch(cfg, x))
        text = "\n".join(s["text"] + " [Bild: " + s["bild"] + "]" for s in d["szenen"])
        urteil = ki.frage(cfg, f"""Prüfe das Drehbuch für ein Kurzvideo von etwa 50 Sekunden.
{REGELN}

Titel: {d['titel']}
{text}

1. "regelverstoss": true nur, wenn eine der festen Regeln klar verletzt ist, zum Beispiel kein gutes Ende.
2. "gut": false nur bei groben Schwächen: Handlung widersprüchlich, Ziel der Hauptfigur unklar oder
   deutliche Fehler im {g['sprache']}. Eine ausführliche Einführung ist in 50 Sekunden nicht nötig.
Antworte nur als JSON: {{"regelverstoss": true oder false, "gut": true oder false, "mangel": "was genau zu ändern ist, sonst leer"}}""",
                          lambda x: {"verstoss": x["regelverstoss"] is not False, "gut": x["gut"] is True,
                                     "mangel": str(x.get("mangel", ""))})
        # Regelverstöße blockieren immer, reine Stilkritik nur, solange noch nachgebessert werden kann
        if not urteil["verstoss"] and (urteil["gut"] or versuch == 2):
            if folge > 1:   # Figuren bleiben über alle Folgen gleich
                d["figuren"] = {**d["figuren"], **story["figuren"]}
            return d
        mangel = urteil["mangel"]
        print(f"  Drehbuch wird überarbeitet: {mangel[:200]}")
    raise ki.KIFehler(f"Drehbuch verstößt gegen die Regeln: {mangel}")


def figurenprompt(cfg, d):
    return f"{cfg['geschichten']['bildstil'].strip()}. Character reference, full body, standing side by side, plain light background: " + \
           "; ".join(f"{n}: {b}" for n, b in d["figuren"].items()) + ". All humanoid characters fully clothed. No text, no letters."


def bildprompt(cfg, d, szene):
    dabei = [f"{n}: {b}" for n, b in d["figuren"].items() if n.lower() in szene["bild"].lower()]
    return f"{cfg['geschichten']['bildstil'].strip()}. {szene['bild']}. " + \
           (f"Characters: {'; '.join(dabei)}. " if dabei else "") + \
           ("Same characters and design as in the reference image, but in the new scene. " if dabei else "") + \
           "All humanoid characters fully clothed. Each character appears exactly once, faces fully visible in the upper half. Vertical composition. No text, no letters, no watermark."
