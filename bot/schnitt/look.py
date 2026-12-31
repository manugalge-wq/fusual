"""Einheitlicher Film-Look: Flächen glätten, Farbstimmung, Lichtschein, Vignette, Korn. Nur numpy und cv2.

    look = Look("strasse", seed=3)
    ref = statistik(bilder_aus_leitclip)          # einmal je Stimmung
    quelle = statistik(bilder_aus_diesem_clip)    # einmal je Clip, sonst pumpt die Helligkeit
    aus = look.frame(angleichen(bild, ref, quelle), t)

Look ist zustandslos: gleiches Bild, gleiches t und gleicher seed ergeben immer dasselbe Ergebnis. Nichts wird pro Bild
gemessen oder normiert, darum kann der Look selbst kein Flackern erzeugen. Untertitel erst danach zeichnen.
"""
from typing import NamedTuple

import cv2
import numpy as np

B, H = 1080, 1920
LUMA = np.array([0.114, 0.587, 0.299], np.float32)   # BGR
KORN_FPS = 12                                        # Korn wechselt wie auf Zweien gezeichnet, nicht mit 60 Hz

# schatten/mitten/lichter: Farbverschiebung (B, G, R) in 8-Bit-Stufen; hell: Exponent (<1 heller); schein: Stärke
STIMMUNGEN = {
    "zuhause":  dict(satt=0.62, kontrast=0.00, hell=1.04, schatten=(9, 3, -3), mitten=(7, 1, -6), lichter=(3, 1, -5),
                     schein=0.30, scheinfarbe=(0.95, 0.97, 1.0), vignette=0.24, korn=1.8),
    "arbeit":   dict(satt=0.74, kontrast=0.12, hell=0.94, schatten=(5, 6, -5), mitten=(3, 8, -9), lichter=(4, 5, -8),
                     schein=0.45, scheinfarbe=(1.0, 1.0, 0.86), vignette=0.18, korn=1.7),
    "strasse":  dict(satt=0.80, kontrast=0.12, hell=1.12, schatten=(16, 4, -5), mitten=(14, 0, -8), lichter=(6, 1, -3),
                     schein=0.60, scheinfarbe=(1.0, 0.94, 0.90), vignette=0.28, korn=1.9),
    "training": dict(satt=0.88, kontrast=0.05, hell=0.95, schatten=(-2, 3, 8), mitten=(-9, 1, 8), lichter=(-14, 0, 6),
                     schein=0.45, scheinfarbe=(0.74, 0.92, 1.0), vignette=0.22, korn=2.1),
    "kampf":    dict(satt=0.98, kontrast=0.28, hell=1.00, schatten=(5, 0, -2), mitten=(0, -1, 1), lichter=(-5, 0, 4),
                     schein=0.45, scheinfarbe=(0.92, 0.97, 1.0), vignette=0.30, korn=2.1),
    "hoffnung": dict(satt=1.10, kontrast=0.04, hell=0.84, schatten=(2, 2, 10), mitten=(-8, 2, 12), lichter=(-22, 0, 6),
                     schein=0.60, scheinfarbe=(0.62, 0.86, 1.0), vignette=0.12, korn=1.5),
}


def _saettigung(s):
    return (np.eye(3, dtype=np.float32) * s + (1 - s) * LUMA[None]).astype(np.float32)


def _kurven(p):
    x = np.linspace(0, 1, 256)
    y = x ** p["hell"]
    y += p["kontrast"] * 4 * (y - 0.42) * y * (1 - y)          # S-Kurve mit festen Enden
    y = np.where(y > 0.82, 0.82 + 0.24 * np.tanh((y - 0.82) / 0.24), y)   # Glanzlichter weich abrollen statt Plastikglanz
    y = 0.022 + y * 0.978                                      # Schwarz minimal angehoben wie auf Film
    lut = np.empty((256, 3))
    for k in range(3):
        lut[:, k] = (y * 255 + p["schatten"][k] * (1 - y) ** 2 * np.minimum(1, y * 6)
                     + p["mitten"][k] * 4 * y * (1 - y) + p["lichter"][k] * y ** 1.5)
    return np.maximum.accumulate(lut, 0).round().clip(0, 255).astype(np.uint8)[None]


def _entrauschen():
    """Kennlinie für die Abweichung von der geglätteten Fläche: Kleines verschwindet, Linien bleiben, dunkle etwas kräftiger."""
    d = np.arange(256) - 128.0
    a = np.abs(d)
    e = np.clip((a - 2) / 10, 0, 1)
    r = d * (0.25 + 0.75 * e * e * (3 - 2 * e))
    r = np.where(d < 0, r * (1 + 0.12 * np.clip((a - 12) / 20, 0, 1)), r)
    return (r + 128).round().clip(0, 255).astype(np.uint8)


class Look:
    def __init__(self, stimmung, seed=0):
        if stimmung not in STIMMUNGEN:
            raise ValueError(f"Unbekannte Stimmung {stimmung!r}, möglich: {', '.join(STIMMUNGEN)}")
        p = STIMMUNGEN[stimmung]
        self.stimmung, self.seed = stimmung, int(seed)
        self._matrix, self._lut, self._kern = _saettigung(p["satt"]), _kurven(p), _entrauschen()
        self._schein = (np.array(p["scheinfarbe"], np.float32) * p["schein"])
        y, x = np.mgrid[0:H, 0:B].astype(np.float32)
        r = np.sqrt(((x - B / 2) / (B * 0.80)) ** 2 + ((y - H * 0.47) / (H * 0.68)) ** 2)
        v = np.clip((r - 0.35) / 0.65, 0, 1)
        v = 255 * (1 - p["vignette"] * v * v * (3 - 2 * v))
        rng = np.random.default_rng(self.seed & 0xFFFFFFFF)
        v += rng.random(v.shape, np.float32) - 0.5             # gerastert, sonst Ringe im Verlauf
        self._vignette = cv2.merge([v.round().clip(0, 255).astype(np.uint8)] * 3)
        n = cv2.GaussianBlur(rng.standard_normal((H + 128, B + 128), np.float32), (0, 0), 0.7)
        n = 128 + (n - n.mean()) / n.std() * p["korn"]
        self._korn = cv2.merge([n.round().clip(0, 255).astype(np.uint8)] * 3)

    def _glaetten(self, bild):
        klein = cv2.resize(bild, (B // 2, H // 2), interpolation=cv2.INTER_AREA)
        basis = cv2.resize(cv2.bilateralFilter(klein, 5, 26, 2.4), (B, H), interpolation=cv2.INTER_LINEAR)
        rest = cv2.LUT(cv2.addWeighted(bild, 1, basis, -1, 128), self._kern)
        return cv2.addWeighted(basis, 1, rest, 1, -128)

    def _licht(self, bild):
        """Nur was hell ist UND heller als seine Umgebung, leuchtet: Lampen ja, Himmel oder weiße Wand nein."""
        k = cv2.resize(bild, (B // 8, H // 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        hell = k @ LUMA
        umfeld = cv2.GaussianBlur(hell, (0, 0), 22)
        m = np.clip((hell - 150) / 80, 0, 1) * np.clip((hell - umfeld - 25) / 70, 0, 1)
        q = k * m[..., None]
        s = 0.55 * cv2.GaussianBlur(q, (0, 0), 3) + 0.65 * cv2.GaussianBlur(q, (0, 0), 11)
        s = (s * self._schein).clip(0, 255).astype(np.uint8)
        return cv2.resize(s, (B, H), interpolation=cv2.INTER_LINEAR)

    def frame(self, bild, t):
        if bild.dtype != np.uint8 or bild.shape != (H, B, 3):
            raise ValueError(f"Erwartet uint8 {H}x{B}x3, bekam {bild.dtype} {bild.shape}")
        aus = self._glaetten(bild)
        aus = cv2.LUT(cv2.transform(aus, self._matrix), self._lut)
        aus = cv2.multiply(aus, self._vignette, scale=1 / 255)
        schein = self._licht(bild)                             # nach der Vignette, damit Lampen am Rand nicht ergrauen
        aus = cv2.add(aus, cv2.multiply(schein, cv2.bitwise_not(aus), scale=1 / 255))   # "Negativ multiplizieren"
        z = np.random.default_rng([self.seed & 0xFFFFFFFF, int(max(0.0, t) * KORN_FPS + 1e-6)])
        y, x = z.integers(0, 129, 2)
        return cv2.addWeighted(aus, 1, self._korn[y:y + H, x:x + B], 1, -128)


class Statistik(NamedTuple):
    hell: float      # mittlere Helligkeit 0..1
    streuung: float  # Kontrast
    satt: float      # mittlere Buntheit 0..1
    stich: tuple     # Farbstich (B, G, R) der unbunten Flächen gegenüber ihrer Helligkeit


def statistik(bilder):
    """Statistik eines Bildes oder mehrerer Bilder eines Clips (3 bis 8 über den Clip verteilt genügen)."""
    if isinstance(bilder, np.ndarray) and bilder.ndim == 3:
        bilder = [bilder]
    px = [cv2.resize(b, (68, 120), interpolation=cv2.INTER_AREA).reshape(-1, 3) for b in bilder]
    if not px:
        raise ValueError("statistik braucht mindestens ein Bild")
    p = np.concatenate(px).astype(np.float32) / 255
    y = p @ LUMA
    bunt = p.max(1) - p.min(1)
    # Stich nur aus mittelhellen, wenig bunten Flächen: ein orangefarbenes Fell soll kein "Farbstich" sein
    g = np.exp(-(bunt / 0.12) ** 2) * np.clip(4 * y * (1 - y), 0, 1) + 1e-6
    stich = ((p - y[:, None]) * g[:, None]).sum(0) / g.sum() * min(1.0, float(g.mean()) / 0.08)
    return Statistik(float(y.mean()), float(y.std()), float(bunt.mean()), tuple(float(s) for s in stich))


def angleichen(bild, referenz_statistik, quelle=None, staerke=0.7):
    """Zieht Helligkeit, Kontrast, Buntheit und Farbstich zur Referenz, begrenzt, damit Nacht nicht zu Tag wird.

    quelle: Statistik des ganzen Clips. Ohne sie wird das Einzelbild gemessen; das ist nur für Standbilder gedacht,
    in Clips könnte die Helligkeit mitwandern.
    """
    q, r = quelle or statistik(bild), referenz_statistik
    m0 = float(np.clip(q.hell, 0.04, 0.96))
    m1 = float(np.clip(r.hell, 0.04, 0.96))
    x = np.linspace(0, 1, 256)
    y = x ** float(np.clip((np.log(m1) / np.log(m0)) ** staerke, 0.65, 1.5))
    m = m0 + (m1 - m0) * staerke
    k = (min(4.0, r.streuung / max(q.streuung, 0.02)) - 1) * staerke / (4 * m * (1 - m))
    y += float(np.clip(k, -0.3, 0.3)) * 4 * (y - m) * y * (1 - y)
    lut = np.empty((256, 3))
    for c in range(3):
        lut[:, c] = y + np.clip((r.stich[c] - q.stich[c]) * staerke, -0.07, 0.07) * 4 * y * (1 - y)
    lut = (np.maximum.accumulate(lut, 0) * 255).round().clip(0, 255).astype(np.uint8)[None]
    s = float(np.clip((max(r.satt, 0.02) / max(q.satt, 0.02)) ** staerke, 0.75, 1.25))
    if abs(s - 1) > 0.02:
        bild = cv2.transform(bild, _saettigung(s))
    return cv2.LUT(bild, lut)
