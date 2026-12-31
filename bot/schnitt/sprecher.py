"""Erzählstimme: Text rein, fertig gemischte Sprache mit Wortzeiten raus.

    ton, sr, zeiten = erzaehle("Er fiel hin. Er stand auf.", "ernst")

ton: float32 mono, sr: immer 48000, zeiten: [(wort, start, ende)] in Sekunden.
*Wort* im Text hebt ein Wort hervor (kurzes Innehalten davor, etwas lauter).

Der Text wird Satz für Satz gesprochen. Eine kleine Spracherkennung hört jede Aufnahme gegen:
Verschluckte Wörter führen zu einem neuen Versuch, und sie liefert die Wortzeiten für die Untertitel.

Stimmen (beide aus github.com/k2-fsa/sherpa-onnx, Release "tts-models"):
- supertonic: Supertonic 3 (Supertone Inc.), Modell OpenRAIL-M, Code MIT. Standard.
- thorsten:   Piper "thorsten high", Datensatz CC0 (Thorsten Müller). Ersatz, falls die erste nicht lädt.
Erkennung: NVIDIA NeMo FastConformer CTC (Release "asr-models").
"""
import difflib
import os
import re
import shutil
import subprocess
import tarfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 48000
MODELLE = Path(os.environ.get("FUSUAL_MODELLE") or Path(__file__).resolve().parents[2] / "modelle")
RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
ORDNER = {
    "supertonic": ("tts-models", "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"),
    "thorsten": ("tts-models", "vits-piper-de_DE-thorsten-high"),
    "ohr": ("asr-models", "sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k-int8"),
}
SPRECHER = 8      # Supertonic hat 10 Stimmen (0-4 weiblich, 5-9 männlich); 8 war am besten verständlich
VERSUCHE = 3

# tempo: Sprechtempo, satz: Pause zwischen Sätzen (s), schluss: Tempo des letzten Satzes relativ,
# pegel: Lautstärke (dB), waerme/klarheit: Klangfarbe (dB bei 180 Hz / 3,5 kHz), raum: Hallanteil
STIMMUNGEN = {
    "ruhig":    dict(tempo=0.98, satz=0.50, schluss=0.96, pegel=-0.5, waerme=1.5, klarheit=2.0, raum=0.10),
    "traurig":  dict(tempo=0.90, satz=0.75, schluss=0.94, pegel=-1.5, waerme=2.5, klarheit=1.0, raum=0.14),
    "ernst":    dict(tempo=0.94, satz=0.60, schluss=0.95, pegel=-0.5, waerme=2.0, klarheit=2.0, raum=0.10),
    "spannend": dict(tempo=1.05, satz=0.36, schluss=0.95, pegel=0.0, waerme=1.0, klarheit=2.5, raum=0.09),
    "action":   dict(tempo=1.14, satz=0.22, schluss=1.00, pegel=1.0, waerme=0.5, klarheit=3.0, raum=0.06),
    "hoffnung": dict(tempo=0.98, satz=0.52, schluss=0.93, pegel=0.0, waerme=2.0, klarheit=2.5, raum=0.12),
    "triumph":  dict(tempo=1.03, satz=0.42, schluss=0.92, pegel=1.0, waerme=1.0, klarheit=3.0, raum=0.12),
}


# ---------------------------------------------------------------- Modelle

def _hole(name):
    marke, ordner = ORDNER[name]
    ziel = MODELLE / ordner
    if not ziel.exists():
        MODELLE.mkdir(parents=True, exist_ok=True)
        archiv, roh = MODELLE / f"{ordner}.tar.bz2", MODELLE / f"{ordner}.teil"
        try:
            with urllib.request.urlopen(f"{RELEASE}/{marke}/{ordner}.tar.bz2", timeout=60) as q, open(archiv, "wb") as z:
                shutil.copyfileobj(q, z)
            shutil.rmtree(roh, ignore_errors=True)
            with tarfile.open(archiv) as t:
                t.extractall(roh, filter="data")
            (roh / ordner).rename(ziel)      # erst nach vollständigem Entpacken sichtbar
        finally:
            archiv.unlink(missing_ok=True)
            shutil.rmtree(roh, ignore_errors=True)
    return ziel


@lru_cache(maxsize=None)
def _stimme(name):
    """-> Funktion (text, tempo) -> (ton, samplerate)"""
    import sherpa_onnx as so
    o = _hole(name)
    if name == "supertonic":
        modell = so.OfflineTtsModelConfig(num_threads=2, supertonic=so.OfflineTtsSupertonicModelConfig(
            duration_predictor=str(o / "duration_predictor.int8.onnx"), text_encoder=str(o / "text_encoder.int8.onnx"),
            vector_estimator=str(o / "vector_estimator.int8.onnx"), vocoder=str(o / "vocoder.int8.onnx"),
            tts_json=str(o / "tts.json"), unicode_indexer=str(o / "unicode_indexer.bin"), voice_style=str(o / "voice.bin")))
    else:
        modell = so.OfflineTtsModelConfig(num_threads=2, vits=so.OfflineTtsVitsModelConfig(
            model=str(next(o.glob("*.onnx"))), tokens=str(o / "tokens.txt"), data_dir=str(o / "espeak-ng-data"),
            noise_scale=0.6, noise_scale_w=0.7))
    tts = so.OfflineTts(so.OfflineTtsConfig(model=modell))

    def sprich(text, tempo, person=SPRECHER):
        if name == "supertonic":
            c = so.GenerationConfig()
            c.sid, c.num_steps, c.speed, c.extra = person, 12, tempo, {"lang": "de"}
            a = tts.generate(text, c)
        else:
            a = tts.generate(text, sid=0, speed=tempo * 0.82)     # Thorsten spricht von Haus aus sehr schnell
        return np.asarray(a.samples, np.float32), a.sample_rate
    return sprich


@lru_cache(maxsize=None)
def _ohr():
    """-> Funktion (ton, sr) -> [(textstück, zeit)] oder None, wenn das Modell fehlt."""
    try:
        import sherpa_onnx as so
        o = _hole("ohr")
        erkenner = so.OfflineRecognizer.from_nemo_ctc(model=str(o / "model.int8.onnx"), tokens=str(o / "tokens.txt"), num_threads=2)
    except Exception as e:
        print(f"Spracherkennung nicht verfügbar, Wortzeiten werden geschätzt: {e}")
        return None

    def hoere(ton, sr):
        s = erkenner.create_stream()
        n = round(len(ton) * 16000 / sr)      # selbst umrechnen, sonst schreibt sherpa jedes Mal ins Protokoll
        s.accept_waveform(16000, _umrechnen(ton, n))
        erkenner.decode_stream(s)
        return list(zip(s.result.tokens, s.result.timestamps))
    return hoere


# ---------------------------------------------------------------- Text

ABKUERZUNG = re.compile(r"(?:^|\s)(?:\w|\d+|Dr|Nr|Prof|Hr|Fr|St|ca|bzw|usw|etc)\.$")


def saetze(text):
    """Zerlegt in Sätze; Abkürzungen und Ordnungszahlen trennen nicht."""
    teile, akt = [], ""
    for stueck in re.split(r"(?<=[.!?…:])[\"“”»«']*\s+", " ".join(text.split())):
        akt = f"{akt} {stueck}".strip()
        if not ABKUERZUNG.search(akt):
            teile.append(akt)
            akt = ""
    return [t for t in teile + [akt] if re.search(r"\w", t)]


def _norm(t):
    t = t.lower().replace("ß", "ss").replace("x", "cks").replace("ph", "f")
    return re.sub(r"[\W_]", "", t)


def _woerter(satz):
    """Wörter wie in den Untertiteln; alleinstehende Zeichen (–) hängen am vorigen Wort."""
    aus = []
    for w in satz.split():
        if re.search(r"\w", w) or not aus:
            aus.append(w)
        else:
            aus[-1] += " " + w
    return aus


# ---------------------------------------------------------------- Wortzeiten

def _umrechnen(ton, n):
    """Bandbegrenzt auf n Werte umrechnen (FFT)."""
    f = np.fft.rfft(ton)
    k = n // 2 + 1
    f = f[:k] if len(f) > k else np.pad(f, (0, k - len(f)))
    return (np.fft.irfft(f, n) * (n / len(ton))).astype(np.float32)


def _huelle(ton, sr, schritt=0.01):
    h = max(1, int(sr * schritt))
    x = np.pad(ton, (0, -len(ton) % h)).reshape(-1, h)
    return np.sqrt((x ** 2).mean(1))


def _beschneide(ton, sr, db=-42):
    """Stille am Rand weg, mit kurzer Blende."""
    e = _huelle(ton, sr)
    laut = np.flatnonzero(e > e.max() * 10 ** (db / 20))
    if e.max() < 1e-4 or not len(laut):
        return ton[:0]
    h = int(sr * 0.01)
    x = ton[max(0, (laut[0] - 2) * h):(laut[-1] + 5) * h].copy()
    b = min(len(x) // 2, int(sr * 0.012))
    x[:b] *= np.linspace(0, 1, b)
    x[-b:] *= np.linspace(1, 0, b)
    return x


def _aehnlich(satz, gehoert):
    return difflib.SequenceMatcher(None, _norm(satz), _norm("".join(t for t, _ in gehoert)), autojunk=False).ratio()


def _starts(woerter, dauer, gehoert):
    """Startzeit je Wort: aus der Erkennung, Lücken anteilig nach Buchstaben gefüllt."""
    soll = "".join(_norm(w) for w in woerter)
    grenzen = np.cumsum([0] + [len(_norm(w)) for w in woerter])
    stuetz = {0: 0.0, len(soll): dauer}
    if gehoert:
        ist, zeit = "", []
        for i, (tok, t) in enumerate(gehoert):
            n = _norm(tok)
            bis = gehoert[i + 1][1] if i + 1 < len(gehoert) else min(dauer, t + 0.2)
            zeit += [t + (bis - t) * k / len(n) for k in range(len(n))]
            ist += n
        for b in difflib.SequenceMatcher(None, soll, ist, autojunk=False).get_matching_blocks():
            if b.size >= 2:
                stuetz.update({b.a + k: zeit[b.b + k] for k in range(b.size) if b.a + k})
    x = sorted(stuetz)
    y = np.maximum.accumulate([min(stuetz[i], dauer) for i in x])
    return list(np.interp(grenzen[:-1], x, y))


def _nachziehen(starts, woerter, ton, sr):
    """Die Erkennung liegt bis zu 0,2 s daneben. Kürzester Weg über alle Wortgrenzen: nah an der Schätzung,
    an einer leisen Stelle und mit Wortlängen, die zur Buchstabenzahl passen."""
    e = np.convolve(np.pad(_huelle(ton, sr), 1, "edge"), np.ones(3) / 3, "valid")
    leise = np.clip(20 * np.log10(e / e.max() + 1e-4) + 40, 0, 40) / 40        # 0 = still, 1 = laut
    laenge = np.array([1.5 + len(_norm(w)) for w in woerter])
    soll = laenge / laenge.sum() * len(ton) / sr
    wahl = [np.array([0])] + [np.arange(max(0, int(s * 100) - 32), min(len(e), int(s * 100) + 16)) for s in starts[1:]]
    wahl.append(np.array([len(e)]))
    kosten, herkunft = [np.zeros(1)], []
    for i in range(1, len(wahl)):
        d = (wahl[i][:, None] - wahl[i - 1][None, :]) / 100
        k = kosten[-1][None, :] + 1.5 * (np.log(np.maximum(d, 0.01) / soll[i - 1]) / 0.5) ** 2 + np.where(d < 0.05, 1e3, 0)
        herkunft.append(k.argmin(1))
        neu = k.min(1)
        if i < len(starts):
            ab = wahl[i] / 100 - starts[i]                 # gemessen: eher zu spät als zu früh erkannt
            neu = neu + (ab / np.where(ab < 0, 0.2, 0.1)) ** 2 + 2.5 * leise[wahl[i]]
        kosten.append(neu)
    j, aus = 0, []
    for i in range(len(wahl) - 1, 0, -1):
        j = herkunft[i - 1][j]
        aus.append(wahl[i - 1][j] / 100)
    return aus[::-1]


def _wortzeiten(woerter, ton, sr, gehoert):
    dauer = len(ton) / sr
    starts = _nachziehen(_starts(woerter, dauer, gehoert), woerter, ton, sr)
    e = _huelle(ton, sr)
    laut = e > e.max() * 0.03
    aus = []
    for i, w in enumerate(woerter):
        a, b = starts[i], starts[i + 1] if i + 1 < len(woerter) else dauer
        if i + 1 < len(woerter) and w[-1] in ",;:–-…":       # Atempause nicht dem Wort zuschlagen
            l = np.flatnonzero(laut[int(a * 100):int(b * 100)])
            if len(l):
                b = min(b, a + (l[-1] + 1) / 100)
        aus.append((w, a, max(b, a + 0.02)))
    return aus


# ---------------------------------------------------------------- Klang

def _zisch(ton):
    """S-Laute zähmen: der Bereich über 5 kHz wird nur leiser, solange er die Grenze überschreitet."""
    f = np.fft.rfftfreq(len(ton), 1 / SR)
    hoch = np.fft.irfft(np.fft.rfft(ton) * np.clip((f - 4500) / 1000, 0, 1), len(ton))
    e = np.convolve(np.pad(_huelle(hoch, SR, 0.005), 1, "edge"), np.ones(3) / 3, "valid")
    g = np.minimum(1, (0.12 * _pegel(ton, SR) / np.maximum(e, 1e-9)) ** 0.65)
    g = np.interp(np.arange(len(ton)), (np.arange(len(e)) + 0.5) * SR * 0.005, g)
    return ton + hoch * (g - 1)


def _raum(ton, anteil):
    """Kleiner, dunkler Raum: 0,18 s Nachhall aus gefiltertem Rauschen."""
    n = int(SR * 0.18)
    r = np.random.default_rng(7).standard_normal(n) * np.exp(-np.arange(n) / (SR * 0.035))
    r[:int(SR * 0.008)] = 0
    r = np.convolve(r, np.ones(14) / 14, "same")
    r /= np.sqrt((r ** 2).sum())
    m = 1 << (len(ton) + n).bit_length()
    hall = np.fft.irfft(np.fft.rfft(ton, m) * np.fft.rfft(r, m), m)[:len(ton)]
    return ton + anteil * hall


def veredle(ton, sr, s):
    """Hochpass, Klangfarbe, S-Laute, sanfte Kompression, Raum, einheitliche Lautheit. -> float32 bei 48 kHz"""
    kette = (f"aresample={SR},highpass=f=75,equalizer=f=180:t=q:w=0.9:g={s['waerme']},equalizer=f=350:t=q:w=1.2:g=-1.5,"
             f"equalizer=f=3500:t=q:w=0.9:g={s['klarheit']},"
             "acompressor=threshold=-24dB:ratio=2.5:attack=12:release=180:knee=6dB")
    ton = ton * (0.1 / max(_pegel(ton, sr), 1e-6))
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-af", kette,
                        "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], input=ton.astype("<f4").tobytes(), capture_output=True)
    if p.returncode:
        raise RuntimeError("Klangbearbeitung: " + p.stderr.decode()[-400:])
    x, n = np.frombuffer(p.stdout, "<f4"), round(len(ton) * SR / sr)
    x = np.pad(x, (0, max(0, n - len(x))))[:n]
    x = _raum(_zisch(x), s["raum"])
    x = x * (0.13 * 10 ** (s["pegel"] / 20) / max(_pegel(x, SR), 1e-6))
    g = 0.6                                                          # weiche Kappung oberhalb 0,6, Spitze < 0,9
    a = np.abs(x)
    return np.where(a > g, np.sign(x) * (g + 0.29 * np.tanh((a - g) / 0.29)), x).astype(np.float32)


def _pegel(ton, sr):
    """Effektivwert der gesprochenen Stellen, Pausen zählen nicht."""
    e = _huelle(ton, sr, 0.05)
    return float(np.sqrt((e[e > e.max() * 0.1] ** 2).mean())) if len(e) and e.max() > 0 else 0.0


# ---------------------------------------------------------------- Ablauf

def _aufnahme(sprich, ohr, satz, tempo):
    """Beste von höchstens VERSUCHE Aufnahmen: die, in der alle Wörter zu hören sind."""
    beste = None
    for _ in range(VERSUCHE):
        ton, sr = sprich(satz, tempo)
        ton = _beschneide(ton, sr)
        if len(ton) < sr * 0.15:
            continue
        gehoert = ohr(np.pad(ton, int(sr * 0.2)), sr) if ohr else []
        gehoert = [(t, max(0.0, z - 0.2)) for t, z in gehoert]
        if not re.search("[a-zäöü]", "".join(t for t, _ in gehoert).lower()):
            gehoert = []        # sehr kurze Sätze hält die Erkennung manchmal für Russisch: zählt als nicht gehört
        note = _aehnlich(satz, gehoert) if gehoert else 0.0
        if beste is None or note > beste[0]:
            beste = (note, ton, sr, gehoert)
        if not ohr or note >= 0.97:
            break
    if beste is None:
        raise RuntimeError(f"Sprachausgabe ist leer: {satz!r}")
    if beste[3] and beste[0] < 0.75 and len(_norm(satz)) > 6:
        print(f"Aussprache unsicher ({beste[0]:.2f}): {satz!r} klingt wie {''.join(t for t, _ in beste[3])!r}")
    return beste[1:]


def erzaehle(text, stimmung="ruhig", stimme=None, person=None, hoehe=1.0):
    """-> (ton float32 mono, 48000, [(wort, start, ende)]). Unbekannte Stimmung zählt als "ruhig".
    person: Nummer der Supertonic-Stimme (0-4 weiblich, 5-9 männlich), hoehe: unter 1 tiefer, über 1 höher."""
    s = STIMMUNGEN.get(stimmung, STIMMUNGEN["ruhig"])
    liste = saetze(text)
    if not liste:
        raise ValueError("Kein Text zum Sprechen.")
    try:
        sprich = _stimme(stimme or "supertonic")
    except Exception as e:
        if stimme:
            raise
        print(f"Hauptstimme nicht verfügbar, nehme Thorsten: {e}")
        sprich = _stimme("thorsten")
    if person is not None or hoehe != 1.0:
        grund, wer = sprich, SPRECHER if person is None else person

        def sprich(satz, tempo):      # schneller abspielen = höher; das Sprechtempo gleicht es aus
            ton, sr = grund(satz, tempo / hoehe, wer)
            return ton, round(sr * hoehe)
    ohr = _ohr()

    teile, zeiten, pos = [], [], 0
    for i, satz in enumerate(liste):
        letzter = i == len(liste) - 1
        tempo = s["tempo"] * (s["schluss"] if letzter and i else 1.0)
        roh, betont = _woerter(satz), set()
        for k, w in enumerate(roh):
            if re.search(r"\*[^*]+\*", w):
                betont.add(k)
            roh[k] = w.replace("*", "")
        ton, sr, gehoert = _aufnahme(sprich, ohr, " ".join(roh), tempo)
        wz = _wortzeiten(roh, ton, sr, gehoert)
        ton, wz = _betone(ton, sr, wz, betont)
        zeiten += [(w, pos / sr + a, pos / sr + b) for w, a, b in wz]
        teile.append(ton)
        pos += len(ton)
        # Doppelpunkt und kurze Sätze halten die Spannung, lange Sätze brauchen mehr Luft
        faktor = 0.6 if satz[-1] == ":" else 1.3 if satz.endswith(("...", "…")) else 0.85 if len(roh) < 4 else 1.0
        stille = int(sr * (0.12 if letzter else s["satz"] * faktor))
        teile.append(np.zeros(stille, np.float32))
        pos += stille
    fertig = veredle(np.concatenate(teile), sr, s)
    return fertig, SR, [(w, round(float(a), 3), round(float(b), 3)) for w, a, b in zeiten]


def _betone(ton, sr, wz, betont):
    """Vor betonten Wörtern 90 ms innehalten, das Wort 2 dB anheben."""
    for k in sorted(betont):
        w, a, b = wz[k]
        if k:                   # an der leisesten Stelle rund um den Wortanfang aufschneiden
            e = _huelle(ton, sr)
            v = max(0, int(a * 100) - 8)
            schnitt = (v + int(np.argmin(e[v:int(a * 100) + 5]))) * int(sr * 0.01)
            f = min(schnitt, len(ton) - schnitt, int(sr * 0.008))
            links, rechts = ton[:schnitt].copy(), ton[schnitt:].copy()
            if f > 0:
                links[-f:] *= np.linspace(1, 0, f)
                rechts[:f] *= np.linspace(0, 1, f)
            d = 0.09
            ton = np.concatenate([links, np.zeros(int(sr * d), np.float32), rechts])
            wz = [(x, p, q) if j < k else (x, p + d, q + d) for j, (x, p, q) in enumerate(wz)]
            w, a, b = wz[k]
        t = np.arange(len(ton)) / sr
        ton = (ton * 10 ** (2 / 20 * np.interp(t, [a - .03, a + .02, b - .02, b + .03], [0, 1, 1, 0]))).astype(np.float32)
    return ton, wz
