"""Bildveredelung für KI-Clips: erst scharf auf 1080x1920, dann weiche Zwischenbilder.

fluessig(quelle, ziel, fps=48) -> Länge in Sekunden

Ablauf, sparsam von klein nach groß:
1. Vergrößern nur der Originalbilder mit Real-ESRGAN, und dort nur die Kacheln, die sich nicht aus dem vorigen Bild
   übernehmen lassen. Das spart Zeit und verhindert, dass ruhige Flächen flimmern.
2. RIFE schätzt auf dem kleinen Bild, wohin sich alles bewegt. Verschoben werden damit die schon großen Bilder.
3. Passen beide Seiten nicht zusammen (schneller Schlag, Schnitt), bleibt das Original stehen, statt zu verschmieren.

Lizenzen: RIFE 4.6 (hzwer, MIT) im ncnn-Format von nihui/rife-ncnn-vulkan (MIT), ncnn (BSD-3), Real-ESRGAN (BSD-3).
"""
import hashlib
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .. import bild3d

B, H = bild3d.B, bild3d.H
RIFE_URL = "https://raw.githubusercontent.com/nihui/rife-ncnn-vulkan/20221029/models/rife-v4.6/flownet."
RIFE_SHA = {"param": "724569596bcd1e7b9fa50455c604777ebed99746d2ef40aa86e31b5725f1053c", "bin": "f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958"}
KACHEL, RAND = 52, 12          # Kacheln im kleinen Bild; der Rand wird mitgerechnet und weich überblendet
ABWEICHUNG = 14.0              # ab diesem Farbfehler (0-255) wird eine Kachel neu vergrößert
RUHIG_MAX, BEWEGT_MAX = 24, 1  # so viele Bilder darf eine ruhige bzw. bewegte Kachel übernommen werden
KONFLIKT = 0.0025              # Anteil widersprüchlicher Bildfläche, ab dem das Original gehalten wird
KERNE = 4
_rife = _esrgan = None


def _modell(endung):
    pfad = bild3d.MODELLE / f"rife46.{endung}"
    if not pfad.exists():
        bild3d.MODELLE.mkdir(exist_ok=True)
        with urllib.request.urlopen(RIFE_URL + endung, timeout=60) as r:
            daten = r.read()
        if hashlib.sha256(daten).hexdigest() != RIFE_SHA[endung]:
            raise RuntimeError(f"RIFE-Modell ({endung}) hat eine falsche Prüfsumme.")
        teil = pfad.with_name(pfad.name + ".teil")
        teil.write_bytes(daten)
        teil.rename(pfad)
    return str(pfad)


def _gitter(h, b):
    return np.meshgrid(np.arange(b, dtype=np.float32), np.arange(h, dtype=np.float32))


def _schiebe(bild, fluss, art=cv2.INTER_LINEAR):
    """Holt jeden Bildpunkt von der Stelle, auf die der Fluss (h, b, 2) zeigt."""
    x, y = _gitter(*bild.shape[:2])
    return cv2.remap(bild, x + fluss[..., 0], y + fluss[..., 1], art, borderMode=cv2.BORDER_REPLICATE)


def _ohne_sonderschicht(text):
    """Ersetzt die Schicht rife.Warp, die ncnn nicht kennt, durch eingebaute (skalieren, Gitter addieren, GridSample)."""
    kopf, _, *zeilen = text.strip().splitlines()
    zahl = sum(z.startswith("rife.Warp") for z in zeilen)
    neu = []
    for name in ("skala", "gitter"):
        neu += [f"Input {name} 0 1 {name}", f"Split {name}_s 1 {zahl} {name} " + " ".join(f"{name}{k}" for k in range(zahl))]
    k = 0
    for z in zeilen:
        if not z.startswith("rife.Warp"):
            neu.append(z)
            continue
        _, name, _, _, bild, fluss, aus = z.split()
        neu += [f"BinaryOp {name}_m 2 1 {fluss} skala{k} {name}_a 0=2", f"BinaryOp {name}_p 2 1 {name}_a gitter{k} {name}_b 0=0",
                f"GridSample {name} 2 1 {bild} {name}_b {aus} 0=1 1=2 2=1 3=1"]
        k += 1
    blobs = sum(int(z.split()[3]) for z in neu)
    return "\n".join([kopf, f"{len(neu)} {blobs}", *neu]) + "\n"


def _netz():
    global _rife
    if _rife is None:
        import ncnn
        netz = ncnn.Net()
        netz.opt.num_threads = 1    # parallel laufen mehrere Bilder; OpenMP im Netz wartet bei vollen Kernen ewig
        with tempfile.NamedTemporaryFile("w", suffix=".param") as f:
            f.write(_ohne_sonderschicht(Path(_modell("param")).read_text()))
            f.flush()
            if netz.load_param(f.name) or netz.load_model(_modell("bin")):
                raise RuntimeError("RIFE-Modell nicht lesbar.")
        _rife = netz
    return _rife


def _bewegung(a, b, t):
    """Fluss vom Zeitpunkt t zu a (Kanal 0-1) und zu b (2-3), dazu der Anteil von a."""
    import ncnn
    h, w = a.shape[:2]
    hv, wv = h + -h % 32, w + -w % 32
    x, y = _gitter(hv, wv)
    ein = {"skala": np.stack([np.full((hv, wv), 2 / (wv - 1)), np.full((hv, wv), 2 / (hv - 1))]),
           "gitter": np.stack([x * 2 / (wv - 1) - 1, y * 2 / (hv - 1) - 1]), "in2": np.full((1, hv, wv), t)}
    for name, bild in (("in0", a), ("in1", b)):
        voll = cv2.copyMakeBorder(bild, 0, hv - h, 0, wv - w, cv2.BORDER_REPLICATE)
        ein[name] = voll[..., ::-1].transpose(2, 0, 1) / 255
    # ncnn merkt sich nur Zeiger: Felder und Matten müssen bis zum Schluss leben, sonst kommt Speichermüll heraus
    felder = {name: np.ascontiguousarray(x, np.float32) for name, x in ein.items()}
    matten = {name: ncnn.Mat(x) for name, x in felder.items()}
    lauf = _netz().create_extractor()
    for name, m in matten.items():
        lauf.input(name, m)
    fluss, anteil = np.array(lauf.extract("327")[1]), np.array(lauf.extract("332")[1])
    del lauf, matten, felder
    return fluss.transpose(1, 2, 0)[:h, :w].copy(), anteil[0, :h, :w].copy()


def _konflikt(a, b, fluss, anteil):
    """Anteil der Fläche, auf der beide Seiten sichtbar Verschiedenes zeigen und trotzdem gemischt würden."""
    d = np.abs(_schiebe(a, fluss[..., :2]).astype(np.float32) - _schiebe(b, fluss[..., 2:])).max(2)
    geist = cv2.blur(d * 4 * anteil * (1 - anteil), (5, 5))
    return float((geist > 60).mean())


def _vergroessern(teil):
    global _esrgan
    if _esrgan is None:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1       # vier Teilbilder nebeneinander sind schneller als ein Bild auf vier Kernen
        _esrgan = ort.InferenceSession(str(Path(bild3d.__file__).with_name("anime_x4.onnx")), o, providers=["CPUExecutionProvider"])
    x = teil[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255
    r = _esrgan.run(None, {"x": x.copy()})[0][0].transpose(1, 2, 0)[..., ::-1]
    return (r.clip(0, 1) * 255).round().astype(np.uint8)


class _Lupe:
    """Vergrößert Bild für Bild und übernimmt, was sich nicht oder nur sauber verschoben hat."""

    def __init__(self, pool):
        self.pool = pool
        self.klein = self.gross = self.alter = None
        self.gerechnet = self.gesamt = 0
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def _ki(self, bild, neu):
        """Vergrößert die gewählten Kacheln samt Rand; der Rest bleibt schwarz."""
        h, b = bild.shape[:2]
        aus = np.zeros((h * 4, b * 4, 3), np.uint8)

        def teil(r):
            y0, y1, x0, x1 = r[0] * KACHEL, min(h, r[1] * KACHEL), r[2] * KACHEL, min(b, r[3] * KACHEL)
            # doppelter Rand: außen rechnet das Netz ungenau, innen wird überblendet
            ya, yb, xa, xb = max(0, y0 - 2 * RAND), min(h, y1 + 2 * RAND), max(0, x0 - 2 * RAND), min(b, x1 + 2 * RAND)
            yc, yd, xc, xd = max(0, y0 - RAND), min(h, y1 + RAND), max(0, x0 - RAND), min(b, x1 + RAND)
            g = _vergroessern(bild[ya:yb, xa:xb])
            aus[yc * 4:yd * 4, xc * 4:xd * 4] = g[(yc - ya) * 4:(yd - ya) * 4, (xc - xa) * 4:(xd - xa) * 4]
            return (yb - ya) * (xb - xa)

        self.gerechnet += sum(self.pool.map(teil, _rechtecke(neu)))
        return cv2.resize(aus, (B, H), interpolation=cv2.INTER_AREA).astype(np.float32)

    def __call__(self, bild):
        h, b = bild.shape[:2]
        self.gesamt += h * b
        zy, zx = -(-h // KACHEL), -(-b // KACHEL)
        if self.klein is None:
            neu, self.alter = np.ones((zy, zx), bool), np.zeros((zy, zx), int)
        else:
            fluss = self.dis.calc(cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY), cv2.cvtColor(self.klein, cv2.COLOR_BGR2GRAY), None)
            tempo = np.linalg.norm(fluss, axis=2)
            still = cv2.blur(np.abs(bild.astype(np.float32) - self.klein).max(2), (5, 5))
            # wo auch das unverschobene Bild passt, gar nicht verschieben: das bleibt scharf und flimmert nicht
            fluss *= cv2.GaussianBlur((still > ABWEICHUNG * 0.6).astype(np.float32), (0, 0), 4)[..., None]
            fehler = cv2.blur(np.abs(bild.astype(np.float32) - _schiebe(self.klein, fluss)).max(2), (5, 5))
            neu = np.zeros((zy, zx), bool)
            for j in range(zy):
                for i in range(zx):
                    k = np.s_[j * KACHEL:(j + 1) * KACHEL, i * KACHEL:(i + 1) * KACHEL]
                    grenze = RUHIG_MAX if np.percentile(still[k], 99) < ABWEICHUNG else BEWEGT_MAX
                    neu[j, i] = np.percentile(fehler[k], 99) > ABWEICHUNG or tempo[k].max() > 40 or self.alter[j, i] >= grenze
        if neu.mean() > 0.6:
            neu[:] = True
        self.alter = np.where(neu, 0, self.alter + 1)

        if self.klein is not None:
            gf = cv2.resize(fluss, (B, H), interpolation=cv2.INTER_LINEAR) * np.float32([B / b, H / h])
            alt = _schiebe(self.gross, gf, cv2.INTER_CUBIC)
            # langsame Helligkeitsänderungen mitnehmen
            d = cv2.GaussianBlur(bild.astype(np.float32) - _schiebe(self.klein, fluss), (0, 0), 5)
            alt = np.clip(alt + cv2.resize(d, (B, H)), 0, 255)
        if neu.any():
            frisch = self._ki(bild, neu)
            maske = np.repeat(np.repeat(neu.astype(np.uint8), KACHEL, 0), KACHEL, 1)[:h, :b]
            weit = cv2.dilate(maske, np.ones((RAND - 1, RAND - 1), np.uint8))
            gewicht = cv2.blur(weit.astype(np.float32), (RAND - 1, RAND - 1))
        if self.klein is None:
            aus = frisch
        elif neu.any():
            # Flimmern dämpfen: wo das alte Bild passt, nur zur Hälfte erneuern
            gewicht = gewicht * np.clip(0.5 + fehler / ABWEICHUNG / 2, 0.5, 1)
            g = cv2.resize(gewicht, (B, H))[..., None]
            aus = alt + (frisch - alt) * g
        else:
            aus = alt
        self.klein, self.gross = bild, aus.round().astype(np.uint8)
        return self.gross


def _rechtecke(neu):
    """Fasst Kacheln zu möglichst großen Rechtecken zusammen (weniger doppelt gerechneter Rand)."""
    offen, liste = neu.copy(), []
    for j, i in np.argwhere(neu):
        if not offen[j, i]:
            continue
        x = i
        while x < neu.shape[1] and offen[j, x]:
            x += 1
        y = j
        while y < neu.shape[0] and offen[y, i:x].all():
            y += 1
        offen[j:y, i:x] = False
        hoch = max(2, 40 // (x - i))                    # große Flächen auf die Kerne verteilen
        liste += [(k, min(y, k + hoch), i, x) for k in range(j, y, hoch)]
    return liste


def _zwischen(a, b, fluss, anteil):
    """Zwischenbild aus den großen Nachbarbildern."""
    h, w = fluss.shape[:2]
    f = cv2.resize(fluss, (B, H), interpolation=cv2.INTER_LINEAR) * np.float32([B / w, H / h] * 2)
    m = cv2.resize(anteil, (B, H), interpolation=cv2.INTER_LINEAR)
    return cv2.blendLinear(_schiebe(a, f[..., :2], cv2.INTER_CUBIC), _schiebe(b, f[..., 2:], cv2.INTER_CUBIC), m, 1 - m)


def _lesen(quelle):
    film = cv2.VideoCapture(str(quelle))
    rate, bilder = film.get(cv2.CAP_PROP_FPS) or 16, []
    while True:
        da, roh = film.read()
        if not da:
            break
        roh = bild3d._hochkant(roh)
        if roh.shape[1] > B // 2:      # mehr bringt vor der Vergrößerung nichts und kostet nur Zeit
            roh = cv2.resize(roh, (B // 2, H // 2), interpolation=cv2.INTER_AREA)
        bilder.append(roh.copy())
    film.release()
    if not bilder:
        raise RuntimeError(f"Clip nicht lesbar: {quelle}")
    return rate, bilder


def fluessig(quelle, ziel, fps=48, bericht=None):
    """Schreibt den Clip als 1080x1920 mit fps Bildern pro Sekunde (ohne Ton) und gibt seine Länge zurück.

    bericht: optionales Wörterbuch, das mit Messwerten gefüllt wird."""
    rate, klein = _lesen(quelle)
    _netz()                              # einmal laden, bevor mehrere Fäden es brauchen
    _vergroessern(klein[0][:32, :32])
    zahl = max(1, round(len(klein) / rate * fps))
    pool = ThreadPoolExecutor(KERNE)
    lupe, gehalten, konflikte = _Lupe(pool), [], []
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{B}x{H}",
                           "-r", str(fps), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                           "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(ziel)],
                          stdin=subprocess.PIPE)
    try:
        gross = {0: lupe(klein[0])}
        for i in range(len(klein)):
            if i + 1 < len(klein):
                gross[i + 1] = lupe(klein[i + 1])
            # alle Ausgabebilder zwischen Original i und i+1
            zeiten = [t for t in (k * rate / fps - i for k in range(zahl)) if -1e-6 <= t < 1 - 1e-6]
            mitten = [t for t in zeiten if t > 0.02] if i + 1 < len(klein) else []
            felder = {}
            if mitten and np.abs(klein[i].astype(np.int16) - klein[i + 1]).max() > 3:
                felder = dict(zip(mitten, pool.map(lambda t: _bewegung(klein[i], klein[i + 1], t), mitten)))
                k = max(_konflikt(klein[i], klein[i + 1], *f) for f in felder.values())
                konflikte.append((i, round(k, 5)))
                if k > KONFLIKT:
                    felder = {}
                    gehalten.append(i)
            for t in zeiten:
                if t in felder:
                    bild = _zwischen(gross[i], gross[i + 1], *felder[t])
                else:
                    bild = gross[i + 1] if t in mitten and t > 0.5 else gross[i]
                ff.stdin.write(bild.tobytes())
            del gross[i]
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("ffmpeg konnte den Clip nicht schreiben.")
    finally:
        pool.shutdown()
        if ff.poll() is None:
            ff.kill()
            ff.wait()
    if bericht is not None:
        bericht.update(gehalten=gehalten, konflikte=konflikte, vergroessert=round(lupe.gerechnet / lupe.gesamt, 3))
    return zahl / fps
