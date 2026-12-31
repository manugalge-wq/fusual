"""Macht aus einem Standbild eine bewegte Einstellung: hochskalieren, Tiefe schätzen, Kamera durch die Szene fahren."""
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

B, H = 1080, 1920
MODELLE = Path(__file__).resolve().parent.parent / "modelle"
TIEFE_URL = "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx"
_netze = {}


def _netz(name):
    if name not in _netze:
        pfad = Path(__file__).with_name("anime_x4.onnx")   # Real-ESRGAN animevideov3, BSD-3
        if name == "tiefe":                                 # Depth Anything V2 Small, Apache-2.0
            pfad = MODELLE / "tiefe.onnx"
            if not pfad.exists():
                MODELLE.mkdir(exist_ok=True)
                urllib.request.urlretrieve(TIEFE_URL, pfad.with_suffix(".teil"))
                pfad.with_suffix(".teil").rename(pfad)
        _netze[name] = ort.InferenceSession(str(pfad), providers=["CPUExecutionProvider"])
    return _netze[name]


def _hochkant(bild):
    h, b = bild.shape[:2]
    if b * H > h * B:
        neu = round(h * B / H)
        return bild[:, (b - neu) // 2:(b - neu) // 2 + neu]
    neu = round(b * H / B)
    return bild[(h - neu) // 2:(h - neu) // 2 + neu]


def vierfach(bild):
    """KI-Hochskalierung in Kacheln, damit der Speicher reicht."""
    netz, (h, b) = _netz("gross"), bild.shape[:2]
    aus, k, rand = np.empty((h * 4, b * 4, 3), np.uint8), 256, 12
    for y in range(0, h, k):
        for x in range(0, b, k):
            y0, x0 = max(0, y - rand), max(0, x - rand)
            y1, x1 = min(h, y + k), min(b, x + k)
            teil = bild[y0:min(h, y1 + rand), x0:min(b, x1 + rand), ::-1].astype(np.float32) / 255
            r = netz.run(None, {"x": teil.transpose(2, 0, 1)[None].copy()})[0][0].transpose(1, 2, 0)[..., ::-1]
            r = r[(y - y0) * 4:(y - y0 + y1 - y) * 4, (x - x0) * 4:(x - x0 + x1 - x) * 4]
            aus[y * 4:y1 * 4, x * 4:x1 * 4] = (r.clip(0, 1) * 255).round().astype(np.uint8)
    return aus


def tiefe(bild):
    """0 = weit weg, 1 = ganz vorn; weichgezeichnet, damit Kanten nicht reißen."""
    netz = _netz("tiefe")
    x = cv2.resize(bild, (518, 518), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32).transpose(2, 0, 1)[None]
    d = netz.run(None, {netz.get_inputs()[0].name: x})[0].squeeze().astype(np.float32)
    lo, hi = np.percentile(d, [2, 98])
    d = ((d - lo) / max(1e-6, hi - lo)).clip(0, 1).astype(np.float32)
    # Vordergrund leicht ausdehnen: verzerrt wird dann der Hintergrund, nicht das Gesicht
    return cv2.GaussianBlur(cv2.dilate(d, np.ones((9, 9))), (0, 0), 7)


class Szene:
    def __init__(self, pfad, stimmung, nummer):
        roh = cv2.imread(str(pfad))
        if roh is None:
            raise RuntimeError(f"Bild nicht lesbar: {Path(pfad).name}")
        roh = _hochkant(roh)
        gross = vierfach(roh)
        self.nah = cv2.resize(gross, (2160, 3840), interpolation=cv2.INTER_AREA)
        self.weit = cv2.resize(gross, (1512, 2688), interpolation=cv2.INTER_AREA)
        d = tiefe(roh)
        self.d = cv2.resize(d, (B, H), interpolation=cv2.INTER_LINEAR)
        # Blickpunkt für die Nahaufnahme: Schwerpunkt des Vordergrunds, eher oben (Gesicht)
        gewicht = np.where(d > 0.6, d, 0) * np.linspace(1.6, 0.1, 518)[:, None] + 1e-6
        ys, xs = np.mgrid[0:518, 0:518] / 517
        self.fx = float(np.clip((gewicht * xs).sum() / gewicht.sum(), 0.33, 0.67))
        self.fy = float(np.clip((gewicht * ys).sum() / gewicht.sum(), 0.32, 0.40))   # nicht tiefer, sonst fehlt der Kopf
        self.stimmung, self.seite = stimmung, 1 if nummer % 2 else -1
        z = np.random.default_rng(nummer)
        self.teilchen = z.random((46, 4))
        self.linien = [self._linien(z) for _ in range(3)] if stimmung == "action" else []
        self.gx, self.gy = np.meshgrid(np.linspace(-0.5, 0.5, B, dtype=np.float32), np.linspace(-0.5, 0.5, H, dtype=np.float32))

    @staticmethod
    def _linien(z):
        """Anime-Tempolinien vom Rand zur Mitte."""
        m = np.zeros((H // 2, B // 2), np.uint8)
        for w in z.random(70) * 2 * np.pi:
            r0, br = 430 + z.random() * 160, 0.004 + z.random() * 0.010
            p = [(270 + np.cos(w) * r0 * 0.75, 480 + np.sin(w) * r0)]
            p += [(270 + np.cos(w + s * br) * 1200, 480 + np.sin(w + s * br) * 1200) for s in (-1, 1)]
            cv2.fillPoly(m, [np.array(p, np.int32)], 255, cv2.LINE_AA)
        return cv2.resize(m, (B, H)).astype(np.float32)[..., None] / 255

    def frame(self, t, dauer):
        """Bild zum Zeitpunkt t. Jede Szene hat zwei Einstellungen: Totale, dann Nahaufnahme."""
        schnitt = dauer * 0.55
        nah = t >= schnitt
        lokal, laenge = (t - schnitt, dauer - schnitt) if nah else (t, schnitt)
        p = lokal / max(laenge, 0.1)
        weich = p * p * (3 - 2 * p)
        kraft = {"ruhig": 0.8, "spannend": 1.0, "action": 1.25}[self.stimmung]
        s = self.seite * (-1 if nah else 1)
        if nah:
            quelle, zoom, cx, cy = self.nah, 1.55 + 0.16 * kraft * weich, self.fx, self.fy
        else:
            quelle, zoom, cx, cy = self.weit, 1.10 + 0.14 * kraft * weich, 0.5, 0.5
        zoom += 0.10 * kraft * np.exp(-lokal * 9)            # kurzer Ruck direkt nach dem Schnitt
        ruck = {"ruhig": 0.0012, "spannend": 0.0022, "action": 0.0055}[self.stimmung]
        cx += ruck * (np.sin(t * 7.1) + 0.6 * np.sin(t * 13.7)) + s * 0.012 * kraft * (p - 0.5)
        cy += ruck * (np.sin(t * 8.3 + 1) + 0.6 * np.sin(t * 17.1))
        zoom = float(zoom)   # sonst rechnet numpy in float64 weiter, das remap ablehnt
        halb = 0.5 / zoom
        cx, cy = np.clip(cx, halb + 0.004, 1 - halb - 0.004), np.clip(cy, halb + 0.004, 1 - halb - 0.004)

        # Tiefe an der sichtbaren Stelle ablesen, Vorn und Hinten verschieden stark bewegen
        u, v = self.gx / zoom + np.float32(cx), self.gy / zoom + np.float32(cy)
        d = cv2.resize(self.d[int((cy - halb) * H):int((cy + halb) * H) + 1, int((cx - halb) * B):int((cx + halb) * B) + 1],
                       (B, H), interpolation=cv2.INTER_LINEAR) - 0.5
        quer = np.float32(-s * 0.030 * kraft * (p - 0.5) * 2 / zoom)
        vor = np.float32(-0.075 * kraft * (weich - 0.5) / zoom)
        u, v = u + d * (quer + self.gx * vor), v + d * (self.gy * vor)
        h, b = quelle.shape[:2]
        bild = cv2.remap(quelle, u * (b - 1), v * (h - 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return self._effekte(bild, t, lokal)

    def _effekte(self, bild, t, lokal):
        # schwebende Lichtpunkte bzw. Funken
        k = np.zeros((H // 4, B // 4, 3), np.uint8)
        tempo = {"ruhig": 0.03, "spannend": 0.08, "action": 0.30}[self.stimmung]
        farbe = (200, 235, 255) if self.stimmung == "ruhig" else (70, 160, 255)
        for x, y, g, phase in self.teilchen:
            px = (x + 0.03 * np.sin(t * (0.6 + g) + phase * 6.3)) % 1
            py = (y - t * tempo * (0.5 + g)) % 1
            hell = 0.35 + 0.65 * abs(np.sin(t * 1.4 + phase * 6.3))
            cv2.circle(k, (int(px * B * 2), int(py * H * 2)), int((1 + 2.2 * g) * 8), [c * hell for c in farbe], -1, cv2.LINE_AA, 3)
        bild = cv2.add(bild, cv2.resize(cv2.GaussianBlur(k, (0, 0), 1.1), (B, H)))
        if self.linien and lokal < 0.7:
            m = self.linien[int(t * 12) % 3] * (0.75 * (1 - lokal / 0.7))
            bild = (bild + (255 - bild) * m).astype(np.uint8)
        if lokal < 0.10 and self.stimmung != "ruhig":
            bild = cv2.addWeighted(bild, 1, np.full_like(bild, 255), 0.35 * (1 - lokal / 0.10), 0)
        return bild
