"""Schnitt: wählt aus KI-Clips die brauchbaren Stellen und montiert sie bildgenau zu einem stummen Hochkantfilm.

Zeitrechnung: "dauer" ist die Länge im FERTIGEN Film. Der Film ist genau so lang wie die Summe aller Dauern (auf ganze
Bilder gerundet, ohne aufsummierten Fehler). Übergänge verkürzen nichts: Bei Blende und Wischer läuft der alte Clip unter
dem Anfang des neuen einfach weiter. "uebergang" beschreibt immer den Wechsel vom vorigen Clip IN diesen Clip.

Zusätzliche, freiwillige Angaben je Clip:
  tempo            auch als Rampe [(anteil 0..1 der Dauer, tempo), ...]
  treffer          Zeitpunkt des Treffers in der Quelldatei (s): davor Zeitlupe, Standbild, danach schnell weiter.
                   Mit "ruck" beginnt das Rucken genau dort, sonst am Clipanfang.
  einfrieren       Länge des Standbilds beim Treffer (s), Vorgabe 0.125
  uebergang_dauer  Länge des Übergangs (s)
"""
import json
import math
import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np

B, H = 1080, 1920
UEBERGAENGE = {"hart": 0, "blende": 0.5, "schwarz": 0.7, "weissblitz": 0.25, "wischer": 0.34, "passend": 0.6}
PRUEFRATE, PRUEFBREITE = 16, 240
GENAU = "lanczos+accurate_rnd+full_chroma_int+full_chroma_inp"   # sonst wird jeder Durchgang dunkler und grünlich


# ---------- Lesen ----------

def _daten(datei):
    """Bildrate, Länge in Sekunden und Seitenverhältnis (Drehung berücksichtigt)."""
    def frage(*mehr):
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", *mehr, "-show_streams", "-show_format", "-of", "json",
                            str(datei)], capture_output=True, text=True)
        info = json.loads(p.stdout or "{}")
        if p.returncode or not info.get("streams"):
            raise ValueError(f"Kein lesbares Video: {datei} {p.stderr.strip()[:200]}")
        return info
    info = frage()
    s = info["streams"][0]

    def bruch(x):
        z, _, n = (x or "0").partition("/")
        return float(z) / float(n or 1) if float(n or 1) else 0.0
    rate = bruch(s.get("avg_frame_rate")) or bruch(s.get("r_frame_rate")) or 24.0
    rate = min(max(rate, 1.0), 60.0)
    laenge = float(s.get("duration") or 0)
    if not laenge:   # z. B. WebM: Bilder zählen
        n = int(frage("-count_packets")["streams"][0].get("nb_read_packets") or 0)
        laenge = n / rate if n else float(info["format"].get("duration") or 0)
    if laenge <= 0:
        raise ValueError(f"Video ohne Bilder: {datei}")
    b, h = s["width"], s["height"]
    if any(abs(int(float(d.get("rotation", 0)))) % 180 == 90 for d in s.get("side_data_list", [])):
        b, h = h, b
    return rate, laenge, b / h


class _Leser:
    """Liefert Bilder der Reihe nach mit fester Rate und Größe; hält höchstens zwei Bilder im Speicher."""

    def __init__(self, datei, rate, breite, hoehe, start=0.0):
        self.b, self.h, self.nr = breite, hoehe, -1
        self.vorher = self.jetzt = self.voraus = None
        self.ende = False
        vf = (f"fps={rate}:start_time=0,scale={breite}:{hoehe}:force_original_aspect_ratio=increase:flags={GENAU},"
              f"crop={breite}:{hoehe},setsar=1")
        self.fehler = tempfile.TemporaryFile()
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(start, 0):.6f}", "-i", str(datei), "-map", "0:v:0",
                                   "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=self.fehler)

    def _lies(self):
        roh = b"" if self.ende else self.p.stdout.read(self.b * self.h * 3)
        if len(roh) < self.b * self.h * 3:
            self.ende = True
            return None
        return np.frombuffer(roh, np.uint8).reshape(self.h, self.b, 3)

    def paar(self, nr):
        """Bild nr und sein Nachfolger. Nach dem Ende bleibt das letzte Bild stehen."""
        if self.jetzt is None:
            self.jetzt, self.voraus, self.nr = self._lies(), self._lies(), 0
            if self.jetzt is None:
                self.fehler.seek(0)
                raise ValueError("Keine Bilder im Clip: " + self.fehler.read().decode(errors="replace")[:300])
        while self.nr < nr and self.voraus is not None:
            self.jetzt, self.voraus, self.nr = self.voraus, self._lies(), self.nr + 1
        return self.jetzt, self.jetzt if self.voraus is None else self.voraus

    def zu(self):
        self.p.kill()
        self.p.stdout.close()
        self.p.wait()
        self.fehler.close()


# ---------- Beste Stelle ----------

def _fluss(a, b, dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)):
    return dis.calc(a, b, None)


def _gitter(h, b):
    y, x = np.mgrid[0:h, 0:b].astype(np.float32)
    return x, y


def _widerspruch(hin, her):
    """Wo passen Hin- und Rückbewegung nicht zusammen? Dort wird etwas erfunden, verwischt oder aufgelöst (Pixelabstand)."""
    h, b = hin.shape[:2]
    x, y = _gitter(h, b)
    zx, zy = x + hin[..., 0], y + hin[..., 1]
    d = np.linalg.norm(hin + cv2.remap(her, zx, zy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), axis=2)
    d[(zx < 0) | (zy < 0) | (zx > b - 1) | (zy > h - 1)] = 0   # aus dem Bild gelaufen ist kein Fehler
    return d


def _messen(clip):
    """Je Prüfbild: Bewegung, Anteil zerfallender Fläche, Schärfe, Anteil verwischter Kacheln, Bildsprung."""
    rate, laenge, verh = _daten(clip)
    rate = min(rate, PRUEFRATE)
    b, h = PRUEFBREITE, max(16, round(PRUEFBREITE / verh))
    leser, werte, alt, alt_e, nr = _Leser(clip, rate, b, h), [], None, None, 0
    x, y = _gitter(h, b)
    try:
        while True:
            bild = leser.paar(nr)[0]
            if leser.nr < nr:
                break
            g = cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(g, cv2.CV_32F)
            e = cv2.blur(np.abs(lap), (17, 17))
            if alt is None:
                werte.append((0, 0, lap.std(), 0, 0))
            else:
                hin, her = _fluss(alt, g), _fluss(g, alt)
                weg = np.linalg.norm(her, axis=2)
                auf = [cv2.remap(q, x + her[..., 0], y + her[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                       for q in (alt.astype(np.float32), alt_e)]
                verwischt = (weg > 1) & (auf[1] > 5) & (e < 0.6 * auf[1])
                werte.append((weg.mean(), (_widerspruch(hin, her) > 2).mean(), lap.std(), verwischt.mean(),
                              np.abs(auf[0] - g).mean()))
            alt, alt_e, nr = g, e, nr + 1
    finally:
        leser.zu()
    return rate, laenge, np.array(werte, np.float64)


def _glatt(w, n):
    n = min(n | 1, len(w) if len(w) % 2 else len(w) - 1)
    return w if n < 3 else np.convolve(np.pad(w, n // 2, mode="edge"), np.ones(n) / n, "valid")


def _bewerten(rate, w):
    """Wert je Bild (hoch = gut), Fehler je Bild (0..1.35) und Schnittstellen innerhalb des Clips."""
    n = len(w)
    bew, zerfall, scharf, wisch, rest = w.T
    if n > 1:
        bew = np.r_[bew[1], bew[1:]]
    schnitt = (zerfall > 0.4) & (rest > 20)
    r = max(1, round(0.75 * rate))
    ueblich = np.array([np.percentile(scharf[max(0, i - r):i + r + 1], 70) for i in range(n)])
    abfall = np.clip((1 - scharf / np.maximum(ueblich, 1e-6) - 0.05) / 0.2, 0, 1)
    fehler = 0.6 * np.clip(zerfall / 0.15, 0, 1) + 0.5 * abfall + 0.4 * np.clip(wisch / 0.06, 0, 1)
    fehler = np.maximum(fehler - 0.15, 0)   # etwas davon hat jede schnelle Bewegung
    weich, mitte = _glatt(bew, round(rate * 0.3)), np.median(bew)
    anlauf = np.zeros(n)   # träge ist nur der Anfang, und nur im Vergleich zum Rest: ruhige Szenen sind erlaubt
    for i in range(n):
        if weich[i] >= 0.45 * mitte or mitte < 0.03:
            break
        anlauf[i] = 1
    spaet = np.linspace(0, 1, n)   # die Video-KI entfernt sich mit der Zeit vom gezeichneten Startbild
    guete = 0.4 * np.clip(weich / max(mitte, 1e-6), 0, 1) - fehler - 0.4 * anlauf - 0.1 * spaet
    return guete, fehler, np.flatnonzero(schnitt)


def bestes_stueck(clip, sekunden):
    """Bester zusammenhängender Abschnitt als (start, ende) in Sekunden. Ist der Clip zu kurz, der ganze Clip."""
    if sekunden <= 0:
        raise ValueError("sekunden muss größer als 0 sein.")
    rate, laenge, w = _messen(clip)
    if sekunden >= laenge - 0.5 / rate:
        return 0.0, laenge
    guete, fehler, schnitte = _bewerten(rate, w)
    n = min(len(w), max(1, math.ceil(sekunden * rate - 1e-6)))
    bestes = (-1e9, 0)
    for i in range(len(w) - n + 1):
        # ein einzelnes kaputtes Bild fällt auf, auch wenn der Durchschnitt gut ist
        p = guete[i:i + n].mean() - 0.4 * fehler[i:i + n].max() - 3 * ((schnitte > i) & (schnitte < i + n)).any()
        if p > bestes[0] + 1e-6:
            bestes = (p, i)
    start = min(bestes[1] / rate, laenge - sekunden)
    return start, start + sekunden


# ---------- Zeitplan ----------

def _tempo_bei(tempo, anteil):
    if isinstance(tempo, (int, float)):
        return float(tempo)
    a, v = zip(*sorted(tempo))
    return float(np.interp(anteil, a, v))


def _lauf(clip, n, gesamt, fps, faktor):
    """Quellzeit für jedes Ausgabebild und Nummer des Treffer-Bilds."""
    p, zeiten, treffer, halt, wann = float(clip["start"]), [], clip.get("treffer"), 0, None
    for k in range(gesamt):
        zeiten.append(p)
        if halt:
            halt -= 1
            continue
        v = _tempo_bei(clip.get("tempo", 1.0), min(1, k / n)) * faktor
        if treffer is not None:
            d = p - treffer
            if wann is None:
                v *= 1 - 0.6 * float(np.clip(1 + d / 0.3, 0, 1))         # Anlauf in die Zeitlupe
            else:
                v *= float(np.interp(d, [0, 0.12, 0.4, 0.8], [0.5, 1.4, 1.3, 1]))   # und mit Schwung heraus
            if wann is None and p + v / fps >= treffer:
                p, wann = treffer, k + 1
                halt = max(0, round(clip.get("einfrieren", 0.125) * fps) - 1)
                continue
        p += v / fps
    return zeiten, wann if wann is not None and wann < n else None


def _planen(clips, fps):
    if not clips:
        raise ValueError("Keine Clips.")
    if fps <= 0:
        raise ValueError("fps muss größer als 0 sein.")
    plan, summe, a = [], 0.0, 0
    for nr, c in enumerate(clips):
        art = c.get("uebergang") or "hart"
        tempo = c.get("tempo", 1.0)
        stufen = [tempo] if isinstance(tempo, (int, float)) else [v for _, v in tempo]
        if art not in UEBERGAENGE:
            raise ValueError(f"Clip {nr}: unbekannter Übergang {art!r}. Erlaubt: {', '.join(UEBERGAENGE)}")
        if not stufen or min(stufen) <= 0:
            raise ValueError(f"Clip {nr}: tempo muss größer als 0 sein.")
        summe += float(c["dauer"])
        e = round(summe * fps)
        if e <= a:
            raise ValueError(f"Clip {nr}: dauer {c['dauer']} ist kürzer als ein Bild.")
        plan.append({"nr": nr, "clip": c, "a": a, "n": e - a, "art": art, "nachlauf": 0})
        a = e
    for i, p in enumerate(plan):
        if i == 0:
            p["art"] = {"blende": "schwarz", "wischer": "hart", "passend": "hart"}.get(p["art"], p["art"])
        n = round(p["clip"].get("uebergang_dauer", UEBERGAENGE[p["art"]]) * fps) if p["art"] != "hart" else 0
        if p["art"] == "schwarz":   # halb im alten, halb im neuen Clip
            n = max(1, min(n // 2, p["n"] // 2, plan[i - 1]["n"] // 2 if i else 10**9))
        p["ueber"] = min(n, p["n"])
        if p["art"] in ("blende", "wischer"):
            plan[i - 1]["nachlauf"] = p["ueber"]
    for p in plan:
        c, gesamt = p["clip"], p["n"] + p["nachlauf"]
        p["rate"], laenge, _ = _daten(c["datei"])
        letzte = laenge - 1 / p["rate"]
        if not 0 <= c["start"] <= letzte + 1e-6:
            raise ValueError(f"Clip {p['nr']}: start {c['start']} liegt außerhalb der Datei ({laenge:.2f} s).")
        if c.get("treffer") is not None:   # genau auf ein echtes Quellbild legen, damit kein Zwischenbild einfriert
            c = p["clip"] = {**c, "treffer": round(c["treffer"] * p["rate"]) / p["rate"]}
            if c["treffer"] < c["start"] - 1 / p["rate"]:
                raise ValueError(f"Clip {p['nr']}: treffer liegt vor start.")
            c["treffer"] = max(c["treffer"], c["start"])
        faktor = 1.0   # zu wenig Material: lieber unmerklich langsamer als ein Standbild
        p["zeiten"], p["treffer"] = _lauf(c, p["n"], gesamt, fps, faktor)
        if p["zeiten"][-1] > letzte + 1e-6:
            unten, oben = 0.6, 1.0
            for _ in range(20):
                faktor = (unten + oben) / 2
                unten, oben = (faktor, oben) if _lauf(c, p["n"], gesamt, fps, faktor)[0][-1] <= letzte else (unten, faktor)
            faktor = unten
            p["zeiten"], p["treffer"] = _lauf(c, p["n"], gesamt, fps, faktor)
            steht = sum(z > letzte + 1e-6 for z in p["zeiten"][:p["n"]])
            if faktor < 0.85 or steht:
                warnings.warn(f"Clip {p['nr']}: Material zu kurz, Tempo x{faktor:.2f}" + (f", {steht} Bilder Standbild" if steht else ""))
        if c.get("treffer") is not None and p["treffer"] is None:
            warnings.warn(f"Clip {p['nr']}: Der Treffer bei {c['treffer']:.2f} s kommt in der Dauer nicht mehr vor.")
    return plan


def zeitplan(clips, fps=24):
    """Ohne zu rendern: je Clip {"start", "dauer", "treffer"} im fertigen Film (treffer None, wenn keiner vorkommt)."""
    return [{"start": p["a"] / fps, "dauer": p["n"] / fps,
             "treffer": None if p["treffer"] is None else (p["a"] + p["treffer"]) / fps} for p in _planen(clips, fps)]


# ---------- Bilder ----------

class _Zwischen:
    """Zwischenbilder für Quellen mit niedriger Bildrate; bei unklarer Bewegung bleibt das nähere Originalbild."""

    def __init__(self):
        self.nr, self.x, self.y = None, *_gitter(H, B)

    def bild(self, nr, a, b, t):
        if self.nr != nr:
            ga, gb = (cv2.cvtColor(cv2.resize(q, (B // 4, H // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for q in (a, b))
            hin, her = _fluss(ga, gb), _fluss(gb, ga)
            self.schlecht = np.maximum(_widerspruch(hin, her), _widerspruch(her, hin)) > 1.5
            self.f = cv2.resize(hin, (B, H)) * 4
            self.nr = nr
        nah = a if t < 0.5 else b
        if self.schlecht.mean() > 0.02:
            return nah
        fx, fy = self.f[..., 0], self.f[..., 1]
        va = cv2.remap(a, self.x - t * fx, self.y - t * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        vb = cv2.remap(b, self.x + (1 - t) * fx, self.y + (1 - t) * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Zeigen beide verschobenen Bilder dort Verschiedenes, gäbe das Mischen halb durchsichtige Doppelbilder (schnelle Fäuste)
        doppelt = cv2.resize(cv2.absdiff(va, vb), (B // 4, H // 4), interpolation=cv2.INTER_AREA).max(2) > 28
        schlecht = cv2.morphologyEx((doppelt | self.schlecht).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if schlecht.mean() > 0.002:
            return nah
        mitte = cv2.addWeighted(va, 1 - t, vb, t, 0)
        if not schlecht.any():
            return mitte
        maske = cv2.GaussianBlur(cv2.dilate(schlecht, np.ones((13, 13), np.uint8)).astype(np.float32), (0, 0), 3)
        maske = cv2.resize(maske, (B, H))[..., None]
        return (mitte + (nah.astype(np.float32) - mitte) * maske + 0.5).astype(np.uint8)


def _rucken(bild, t):
    """Abklingendes Kamerarucken; der leichte Zoom hält die Ränder aus dem Bild."""
    k = math.exp(-t / 0.14)
    m = cv2.getRotationMatrix2D((B / 2, H / 2), 0.5 * k * math.sin(47 * t + 1), 1 + 0.07 * k)
    m[0, 2] += 26 * k * math.cos(58 * t)
    m[1, 2] += 34 * k * math.sin(71 * t + 0.8)
    return cv2.warpAffine(bild, m, (B, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _bilder(p, fps):
    """Alle Ausgabebilder eines Clips samt Nachlauf, eins nach dem anderen."""
    c, rate, zeiten = p["clip"], p["rate"], p["zeiten"]
    erstes = int(c["start"] * rate + 1e-6)   # Quellbild; knapp davor ansetzen, damit es sicher als erstes kommt
    leser, zwischen = _Leser(c["datei"], rate, B, H, (erstes - 0.1) / rate), None
    ruck_ab = (p["treffer"] if c.get("treffer") is not None else 0) if c.get("ruck") else None
    try:
        for k, z in enumerate(zeiten):
            i = z * rate - erstes
            nr = int(i + 1e-6)
            t = max(0.0, i - nr)
            a, b = leser.paar(nr)
            if leser.nr < nr or t < 0.1:
                bild = a
            elif t > 0.9 or rate > 1.8 * fps:
                bild = a if t < 0.5 else b
            else:
                zwischen = zwischen or _Zwischen()
                bild = zwischen.bild(nr, a, b, t)
            if ruck_ab is not None and 0 <= k - ruck_ab < 0.7 * fps:
                bild = _rucken(bild, (k - ruck_ab) / fps)
            yield bild
    finally:
        leser.zu()


def _weich(t):
    return t * t * (3 - 2 * t)


def _hell(bild, f):
    return cv2.convertScaleAbs(bild, alpha=f)


def _wischer(alt, neu, t, schritt):
    """Reißschwenk: Beide Bilder liegen nebeneinander, die Kamera fegt nach rechts darüber."""
    x = int(round(B * _weich(t)))
    tempo = 6 * t * (1 - t) * schritt * B
    bild = np.hstack([alt[:, x:], neu[:, :x]])
    n = int(tempo * 0.8) | 1
    return cv2.blur(bild, (n, 1), borderType=cv2.BORDER_REPLICATE) if n > 2 else bild


def _kanten(bild):
    g = cv2.cvtColor(cv2.resize(bild, (B // 12, H // 12), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(k, (0, 0), 2)


def _anpassen(alt, neu):
    """Ausschnitt (x, y, Zoom) des neuen Bilds, dessen Umrisse am besten auf dem alten liegen; ohne Ähnlichkeit neutral."""
    vorlage, k = _kanten(alt), _kanten(neu)
    h, b = vorlage.shape
    bestes, grund = (0.0, 0.0, 1.0), 0.0
    for z in np.arange(1.0, 1.26, 0.05):
        gross = cv2.resize(k, (round(b * z), round(h * z)))
        _, wert, _, (x, y) = cv2.minMaxLoc(np.nan_to_num(cv2.matchTemplate(gross, vorlage, cv2.TM_CCOEFF_NORMED)))
        if z == 1.0:
            grund = wert
        elif wert > max(0.3, grund + 0.03 + 0.2 * (z - 1)):
            grund, bestes = wert - 0.03 - 0.2 * (z - 1), (x * 12, y * 12, float(z))
    return bestes


def _ausschnitt(bild, lage, f):
    x, y, z = lage
    z1 = 1 + (z - 1) * f
    if z1 < 1.0005:
        return bild
    m = np.float32([[z1, 0, -x * f], [0, z1, -y * f]])
    return cv2.warpAffine(bild, m, (B, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _film(plan, fps):
    alt_quelle, letztes = None, None
    quelle = None
    try:
        for i, p in enumerate(plan):
            quelle, n, art = _bilder(p, fps), p["ueber"], p["art"]
            danach = plan[i + 1] if i + 1 < len(plan) and plan[i + 1]["art"] == "schwarz" else None
            lage = None
            for k in range(p["n"]):
                bild = next(quelle)
                if art == "passend" and k == 0:
                    lage = _anpassen(letztes, bild)
                if k < n:
                    t = (k + 1) / (n + 1)
                    if art == "blende":
                        bild = cv2.addWeighted(next(alt_quelle), 1 - _weich(t), bild, _weich(t), 0)
                    elif art == "wischer":
                        bild = _wischer(next(alt_quelle), bild, t, 1 / (n + 1))
                    elif art == "schwarz":
                        bild = _hell(bild, _weich(k / n if i else t))   # der Film selbst beginnt nicht mit reinem Schwarz
                    elif art == "weissblitz":
                        w = (1 - k / n) ** 1.6
                        bild = cv2.addWeighted(bild, 1 - w, np.full_like(bild, 255), w, 0)
                    elif art == "passend":
                        bild = _ausschnitt(bild, lage, 1 - _weich(k / n))
                if danach and k >= p["n"] - danach["ueber"]:
                    bild = _hell(bild, _weich((p["n"] - 1 - k) / danach["ueber"]))
                letztes = bild
                yield bild
            if alt_quelle:
                alt_quelle.close()
            alt_quelle = quelle
    finally:
        for q in (alt_quelle, quelle):
            if q:
                q.close()


def montiere(clips, ziel, fps=24):
    """Schneidet die Clips zu einem stummen Film (1080x1920) und gibt je Clip (start, dauer) in Sekunden zurück."""
    plan, ziel = _planen(clips, fps), Path(ziel)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    halb = ziel.with_name(ziel.stem + ".teil.mp4")
    with tempfile.TemporaryFile() as fehler:
        ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{B}x{H}", "-r", str(fps),
                               "-i", "-", "-an", "-vf", f"scale=out_color_matrix=bt709:out_range=tv:flags={GENAU},format=yuv420p", "-c:v", "libx264",
                               "-preset", "veryfast", "-crf", "16", "-colorspace", "bt709", "-color_primaries", "bt709",
                               "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", str(halb)],
                              stdin=subprocess.PIPE, stderr=fehler)
        film, zahl = _film(plan, fps), 0
        try:
            for bild in film:
                ff.stdin.write(np.ascontiguousarray(bild).data)
                zahl += 1
            ff.stdin.close()
            if ff.wait() or zahl != plan[-1]["a"] + plan[-1]["n"]:
                raise BrokenPipeError
            os.replace(halb, ziel)
        except BrokenPipeError:
            ff.wait()
            fehler.seek(0)
            raise RuntimeError("Schnitt fehlgeschlagen: " + fehler.read().decode(errors="replace")[:400]) from None
        finally:
            film.close()
            if ff.poll() is None:
                ff.kill()
                ff.wait()
            halb.unlink(missing_ok=True)
    return [(p["a"] / fps, p["n"] / fps) for p in plan]
