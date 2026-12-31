"""Untertitel mit mitlaufend gefärbtem Wort und eine schlichte Titelkarte, als ASS-Datei für ffmpeg.

    gruppen = gruppiere(wortzeiten)                       # [(wort, start, ende)] aus sprecher.erzaehle
    titel(gruppen, "text.ass", karte=("Der letzte Gong", 0.0, 2.5))
    ffmpeg ... -vf <ass_filter("text.ass")>

Schrift: Poppins ExtraBold (SIL Open Font License 1.1, github.com/google/fonts), liegt samt Lizenz in bot/schrift/.
"""
import re
import struct
from functools import lru_cache
from pathlib import Path

SCHRIFT = Path(__file__).resolve().parents[1] / "schrift" / "Poppins-ExtraBold.ttf"
SCHRIFTNAME = "Poppins ExtraBold"
B, H = 1080, 1920
# Freie Fläche: links und rechts je 140 px (Knopfleiste rechts), Text endet 520 px über dem unteren Rand,
# darunter liegen Name, Beschreibung und Musikzeile. Oben halten sich Karte und Text unter 270 px (14 %).
RAND, UNTEN, OBEN = 140, 1400, 270
BREITE = B - 2 * RAND
GROESSE, KARTENGROESSE, KONTUR = 128, 176, 8
ZEILE = 0.72             # Zeilenabstand je Punkt Schriftgröße; die Schrift selbst brächte zu viel Luft mit
WEISS, AKZENT, DUNKEL = "&HFFFFFF&", "&H30BEFF&", "&H1A1210&"      # ASS schreibt Blau-Grün-Rot; Akzent = #FFBE30


# Wörter, die zum folgenden gehören: eine Gruppe soll nicht mit ihnen enden
OFFEN = set("""der die das den dem des ein eine einer einem einen eines sein seine seiner seinem seinen ihr ihre ihrer ihrem ihren
mein meine meinem meinen in im an am auf aus bei beim mit nach von vom vor zu zum zur seit für um durch ohne über unter gegen bis
und oder aber dass wenn als wie noch nur nicht sich so sehr kein keine keinen er sie es ich du wir""".split())


# ---------------------------------------------------------------- Textbreite aus der Schriftdatei

@lru_cache(maxsize=None)
def _schrift():
    """-> (Zeichen -> Breite je Punkt Schriftgröße)"""
    d = SCHRIFT.read_bytes()
    tab = {d[12 + 16 * i:16 + 16 * i].decode(): struct.unpack(">I", d[20 + 16 * i:24 + 16 * i])[0]
           for i in range(struct.unpack(">H", d[4:6])[0])}
    zahl = struct.unpack(">H", d[tab["hhea"] + 34:tab["hhea"] + 36])[0]
    # libass setzt Schriftgröße = Ober- plus Unterlänge aus OS/2 (usWinAscent, usWinDescent)
    hoehe = sum(struct.unpack(">2H", d[tab["OS/2"] + 74:tab["OS/2"] + 78]))
    vorschub = [struct.unpack(">H", d[tab["hmtx"] + 4 * i:tab["hmtx"] + 4 * i + 2])[0] for i in range(zahl)]
    c, breiten = tab["cmap"], {}
    for i in range(struct.unpack(">H", d[c + 2:c + 4])[0]):
        o = c + struct.unpack(">I", d[c + 8 + 8 * i:c + 12 + 8 * i])[0]
        if struct.unpack(">H", d[o:o + 2])[0] != 4:
            continue
        n = struct.unpack(">H", d[o + 6:o + 8])[0] // 2
        lies = lambda ab: struct.unpack(f">{n}H", d[ab:ab + 2 * n])
        ende, anfang, delta, versatz = lies(o + 14), lies(o + 16 + 2 * n), lies(o + 16 + 4 * n), lies(o + 16 + 6 * n)
        for k in range(n):
            for z in range(anfang[k], min(ende[k], 0xFFFE) + 1):
                g = z
                if versatz[k]:
                    p = o + 16 + 6 * n + 2 * k + versatz[k] + 2 * (z - anfang[k])
                    g = struct.unpack(">H", d[p:p + 2])[0]
                    if not g:
                        continue
                g = (g + delta[k]) & 0xFFFF
                breiten[chr(z)] = vorschub[min(g, zahl - 1)] / hoehe
    return breiten


def textbreite(text, groesse=GROESSE):
    b = _schrift()
    return sum(b.get(z, 0.7) for z in text) * groesse


# ---------------------------------------------------------------- Gruppen und Zeilen

def _sauber(wort):
    return re.sub(r"[{}\\*\s]+", " ", wort).strip()


def gruppiere(wortzeiten, hoechstens=4):
    """Fasst Wörter zu Sinnhäppchen zusammen: Ende bei Satzzeichen, Atempause oder wenn zwei Zeilen voll sind."""
    gruppen, akt = [], []
    for w in wortzeiten:
        if not _sauber(w[0]):
            continue
        if akt and (len(akt) >= hoechstens or w[1] - akt[-1][2] > 0.35 or akt[-1][0][-1] in ".!?…:;"
                    or (akt[-1][0][-1] == "," and len(akt) > 1)
                    or textbreite(" ".join(_sauber(x[0]) for x in akt + [w])) > BREITE * 1.7):
            mit = []
            while len(akt) - len(mit) > 2 and akt[-1 - len(mit)][0].lower() in OFFEN:      # Satzzeichen am Wort verhindert das
                mit.insert(0, akt[-1 - len(mit)])
            gruppen.append(akt[:len(akt) - len(mit)])
            akt = mit
        akt.append(w)
    if akt:
        gruppen.append(akt)
    # Kein einzelnes Wort allein stehen lassen, wenn es im selben Satz noch zur Gruppe davor passt
    aus = []
    for g in gruppen:
        v = aus[-1] if aus else None
        if v and len(g) == 1 and v[-1][0][-1] not in ".!?…:;," and g[0][1] - v[-1][2] <= 0.35 and len(v) > 2:
            g = [v.pop()] + g
        aus.append(g)
    return aus


def umbruch(woerter, groesse, breite, zeilen=2):
    """-> (Zeilen als Listen von Wortnummern, Schriftgröße). Verkleinert, bis alles passt."""
    while True:
        beste = _teile(tuple(woerter), groesse, breite, zeilen)
        if beste or groesse <= 24:
            return beste or [[i] for i in range(len(woerter))], groesse
        groesse -= 4


def _teile(woerter, groesse, breite, zeilen):
    """Wenigste Zeilen, darunter die gleichmäßigste Aufteilung; None, wenn es nicht passt."""
    if textbreite(" ".join(woerter), groesse) <= breite:
        return [list(range(len(woerter)))]
    beste = None
    if zeilen > 1:
        for k in range(1, len(woerter)):
            links = textbreite(" ".join(woerter[:k]), groesse)
            rest = _teile(woerter[k:], groesse, breite, zeilen - 1) if links <= breite else None
            if rest:
                teil = [list(range(k))] + [[i + k for i in z] for z in rest]
                weiteste = max(textbreite(" ".join(woerter[i] for i in z), groesse) for z in teil)
                if beste is None or (len(teil), weiteste) < beste[0]:
                    beste = ((len(teil), weiteste), teil)
    return beste[1] if beste else None


# ---------------------------------------------------------------- ASS

def _zeit(s):
    cs = max(0, round(s * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


KOPF = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {B}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: U,{SCHRIFTNAME},{GROESSE},&H00FFFFFF,&H001A1210,&H70000000,0,1,{KONTUR},4,2,{RAND},{RAND},{H - UNTEN}
Style: K,{SCHRIFTNAME},{KARTENGROESSE},&H00FFFFFF,&H001A1210,&H70000000,0,1,0,0,8,{RAND},{RAND},0

[Events]
Format: Layer, Start, End, Style, Text
"""


def _gruppe(g, bis, unten, weiter):
    """Eine Einblendung; das gesprochene Wort wechselt weich in die Akzentfarbe und zurück."""
    texte = [_sauber(w[0]) for w in g]
    zeilen, groesse = umbruch(texte, GROESSE, BREITE)
    t0 = g[0][1]
    teile = []
    for z in zeilen:
        stuecke = []
        for i in z:
            an = max(0, round((g[i][1] - t0) * 1000))
            aus = round(((g[i + 1][1] if i + 1 < len(g) else bis) - t0) * 1000)
            farbe = rf"\1c{AKZENT}" if i == 0 else rf"\1c{WEISS}\t({max(0, an - 40)},{an + 40},\1c{AKZENT})"
            if i + 1 < len(g):
                farbe += rf"\t({max(an + 40, aus - 40)},{max(an + 41, aus + 40)},\1c{WEISS})"
            stuecke.append(f"{{{farbe}}}{texte[i]}")
        teile.append(" ".join(stuecke))
    aus = []
    for i, z in enumerate(teile):
        y = unten - round((len(teile) - 1 - i) * groesse * ZEILE)
        aus.append(f"Dialogue: 1,{_zeit(t0)},{_zeit(bis)},U,"
                   rf"{{\an2\move({B // 2},{y + 12},{B // 2},{y},0,160)\fad(120,{0 if weiter else 80})\fs{groesse}}}{z}")
    return aus


def _karte(text, start, ende, unterzeile=""):
    """Titel mittig über abgedunkeltem Bild, darunter ein kurzer Strich und auf Wunsch eine Unterzeile."""
    t = f"Dialogue: {{}},{_zeit(start)},{_zeit(ende)},K,"
    woerter = _sauber(text).split()
    zeilen, groesse = umbruch(woerter, KARTENGROESSE, BREITE, 3)
    hoch = round(groesse * ZEILE)
    oben = max(OBEN, 860 - hoch * len(zeilen) // 2)
    aus = [t.format(2) + rf"{{\an7\pos(0,0)\fad(250,350)\1c&H000000&\1a&H60&\p1}}m 0 0 l {B} 0 {B} {H} 0 {H}{{\p0}}"]
    for i, z in enumerate(zeilen):            # eigene Zeilenhöhe, die Schrift bringt sehr viel Luft mit
        aus.append(t.format(3) + rf"{{\an8\pos({B // 2},{oben + i * hoch})\fad(500,350)\fs{groesse}}}" + " ".join(woerter[k] for k in z))
    y = oben + hoch * len(zeilen) + round(groesse * 0.35)
    aus.append(t.format(3) + rf"{{\an7\pos({B // 2 - 70},{y})\fad(700,350)\1c{AKZENT}\p1}}m 0 0 l 140 0 140 10 0 10{{\p0}}")
    if _sauber(unterzeile):
        w = _sauber(unterzeile).split()
        zz, gr = umbruch(w, 64, BREITE)
        for i, z in enumerate(zz):
            aus.append(t.format(3) + rf"{{\an8\pos({B // 2},{y + 36 + i * round(gr * ZEILE)})\fad(700,350)\fs{gr}}}" + " ".join(w[k] for k in z))
    return aus


def titel(wortgruppen, ziel_ass, karte=None, unten=UNTEN):
    """wortgruppen: [[(wort, start, ende), ...], ...] in Filmsekunden, zeitlich geordnet.
    karte: None oder (text, start, ende[, unterzeile]). unten: Unterkante des Textes in px, höchstens 1400.
    Schreibt die Datei und gibt ihren Pfad zurück."""
    gruppen = [g for g in ([w for w in g if _sauber(w[0])] for g in wortgruppen) if g]
    zeilen = _karte(*karte) if karte else []
    for i, g in enumerate(gruppen):
        bis = max(g[-1][2] + 0.25, g[0][1] + 0.5)               # kurz stehen lassen, nie in die nächste Gruppe hinein
        if i + 1 < len(gruppen):
            naechste = gruppen[i + 1][0][1]
            bis = naechste if naechste - bis < 0.2 else bis
        weiter = i + 1 < len(gruppen) and gruppen[i + 1][0][1] <= bis       # nahtlos: nicht ausblenden, sonst flackert es
        zeilen += _gruppe(g, bis, unten, weiter)
    ziel = Path(ziel_ass)
    ziel.write_text(KOPF + "\n".join(zeilen) + "\n", encoding="utf-8")
    return ziel


def ass_filter(pfad):
    """Filtertext für ffmpeg -vf, mit der mitgelieferten Schrift."""
    def e(p):
        s = re.sub(r"([\\':])", r"\\\1", str(p))                 # erst der Filterwert, dann der Filtergraph
        return re.sub(r"([\\'\[\],;])", r"\\\1", s)
    return f"ass=filename={e(pfad)}:fontsdir={e(SCHRIFT.parent)}"
