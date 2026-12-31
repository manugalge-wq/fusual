"""Tonspur des Films: Geraeusche, Musik und Mischung.

Alles wird hier rechnerisch erzeugt (nur numpy), es stecken keine fremden
Aufnahmen darin. Gleiche Eingaben ergeben immer dieselbe Datei.

    mische(dauer, stimme, geraeusche, musikplan, ziel_wav, sr=48000) -> dict

    stimme      [(start, numpy_float32, samplerate), ...]
    geraeusche  [(start, name, lautstaerke, laenge_oder_None), ...]
                lautstaerke 1.0 = fuer dieses Geraeusch normal (linear, 0..4)
                laenge None = Flaechen bis Filmende, sonst natuerliche Laenge
    musikplan   [(start, ende, stimmung), ...]

Namen: siehe GERAEUSCHE und STIMMUNGEN. "stille" daempft alles, was vorher
begonnen hat; was waehrend der Stille neu beginnt, bleibt klar hoerbar.
"""
import math
import wave
import zlib
from functools import lru_cache

import numpy as np

ZIEL_LUFS = -14.0
GRENZE_DBTP = -1.5      # Reserve zu -1 dB, weil AAC die Spitzen etwas anhebt
STIMME_LUFS = -16.0     # Bezugspegel in der Mischung vor der Endlautheit
STIMMUNGEN = ("melancholisch", "leer", "aufbau", "kampf", "hoffnung")


def _db(x):
    return 10.0 ** (x / 20.0)


def _rng(*schluessel):
    return np.random.default_rng(zlib.crc32(repr(schluessel).encode()))


# ---------------------------------------------------------------- Werkzeuge

def _fftlaenge(n):
    """Kleinste Zahl 2^a*3^b*5^c >= n, damit die FFT schnell bleibt."""
    best = 1 << max(0, int(n - 1).bit_length())
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            z = p35
            while z < n:
                z *= 2
            best = min(best, z)
            p35 *= 3
        p5 *= 5
    return best


def _filter(x, sr, tief=None, hoch=None):
    """Kausaler Butterworth 2. Ordnung: tief = Hochpass-, hoch = Tiefpassgrenze."""
    n = x.shape[-1]
    if n == 0:
        return x
    m = _fftlaenge(n + int(0.1 * sr))
    f = np.fft.rfftfreq(m, 1 / sr)
    h = np.ones(len(f), complex)
    if tief:
        s = 1j * f / tief
        h *= s * s / (s * s + math.sqrt(2) * s + 1)
    if hoch:
        s = 1j * f / hoch
        h *= 1 / (s * s + math.sqrt(2) * s + 1)
    return np.fft.irfft(np.fft.rfft(x, m) * h, m)[..., :n]


def _falte(x, ir):
    n = x.shape[-1] + ir.shape[-1] - 1
    m = _fftlaenge(n)
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[..., :n]


def _wandle_rate(x, von, nach):
    """Bandbegrenzte Umrechnung der Abtastrate ueber die FFT."""
    von, nach = int(von), int(nach)
    if von == nach or not len(x):
        return x
    g = math.gcd(von, nach)
    a, b = von // g, nach // g
    rand = a * math.ceil(0.05 * von / a)
    k = math.ceil((len(x) + 2 * rand) / a)
    k = _fftlaenge(k)
    voll = np.zeros(k * a)
    voll[rand:rand + len(x)] = x
    spek = np.fft.rfft(voll)
    neu = np.zeros(k * b // 2 + 1, complex)
    c = min(len(spek), len(neu))
    neu[:c] = spek[:c]
    aus = np.fft.irfft(neu, k * b) * (b / a)
    r = rand // a * b
    return aus[r:r + round(len(x) * nach / von)]


def _blende(x, sr, ein=0.004, aus=0.01):
    """Weiche Raender (Kosinus), damit nichts knackst."""
    x = np.array(x, float)
    n = x.shape[-1]
    e, a = min(int(ein * sr), n // 2), min(int(aus * sr), n // 2)
    if e:
        x[..., :e] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(e) / e)
    if a:
        x[..., n - a:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, a + 1) / a)
    return x


def _addiere(ziel, x, pos, pegel=1.0):
    a, b = max(0, pos), min(ziel.shape[-1], pos + x.shape[-1])
    if b > a:
        ziel[..., a:b] += pegel * x[..., a - pos:b - pos]


def _stereo(x, pan=0.0):
    """pan -1..1 mit gleichbleibender Leistung."""
    w = (pan + 1) * math.pi / 4
    return np.stack([x * math.cos(w), x * math.sin(w)]) * math.sqrt(2)


def _t(sek, sr):
    return np.arange(max(1, int(sek * sr))) / sr


def _langsam(n, sr, rng, takt, tief=0.0, hoch=1.0):
    """Weiche Zufallskurve mit etwa einem Stuetzpunkt je `takt` Sekunden."""
    k = int(n / sr / takt) + 4
    p = rng.uniform(tief, hoch, k)
    x = np.arange(n) / sr / takt + rng.uniform(0, 1)
    i = x.astype(int)
    r = x - i
    r = r * r * (3 - 2 * r)
    return p[i] * (1 - r) + p[i + 1] * r


def _rausch(n, sr, rng, kurve, kanaele=1):
    """Rauschen mit beliebiger Klangfarbe; kurve(f) liefert die Amplitude."""
    m = _fftlaenge(max(n, 256))
    f = np.fft.rfftfreq(m, 1 / sr)
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal((kanaele, m))) * kurve(f), m)[:, :n]
    x /= np.sqrt(np.mean(x * x)) + 1e-12
    return x if kanaele > 1 else x[0]


def _baender(*glocken):
    """Summe logarithmischer Glocken (Mitte Hz, Breite in Oktaven, Hoehe)."""
    def kurve(f):
        lf = np.log2(np.maximum(f, 1.0))
        return sum(h * np.exp(-0.5 * ((lf - math.log2(m)) / b) ** 2) for m, b, h in glocken)
    return kurve


def _moden(sek, sr, liste):
    """Ausschwingende Koerper: (Frequenz, Hoehe, Abklingzeit)."""
    t = _t(sek, sr)
    y = np.zeros(len(t))
    for f, h, d in liste:
        if f < sr * 0.45:
            y += h * np.sin(2 * np.pi * f * t) * np.exp(-t / d)
    return y


def _gleiter(sek, sr, von, nach, tempo, abkling):
    """Fallender tiefer Ton (Fell, Bauch, Boden)."""
    t = _t(sek, sr)
    ph = 2 * np.pi * (nach * t + (von - nach) * tempo * (1 - np.exp(-t / tempo)))
    return np.sin(ph) * np.exp(-t / abkling)


def _satt(x, trieb):
    """Obertoene fuer kleine Handylautsprecher, die unter 150 Hz stumm sind."""
    return np.tanh(x * trieb) / math.tanh(trieb)


@lru_cache(maxsize=8)
def _raum(sr, nachhall, vorlauf, hell):
    """Kuenstliche Raumantwort: fruehe Rueckwuerfe und dichter Hall."""
    rng = _rng("raum", nachhall, vorlauf)
    n = int((nachhall * 1.1 + vorlauf) * sr)
    t = np.arange(n) / sr
    ir = np.zeros((2, n))
    for tief, hoch, faktor in ((90, 400, 1.0), (400, 1600, 0.9), (1600, 5000, 0.62), (5000, 12000, 0.35)):
        if tief > hell:
            continue
        r = _filter(rng.standard_normal((2, n)), sr, tief, min(hoch, hell))
        r /= np.sqrt(np.mean(r * r))
        ir += r * np.exp(-6.9 * t / (nachhall * faktor)) * faktor * math.sqrt(min(hoch, hell) - tief)
    ir *= 1 - np.exp(-t / 0.012)
    ir = _filter(ir, sr, 120, None)
    # Auf gleiche Staerke im hoerbaren Kernbereich bringen (je Oktave gewichtet),
    # sonst ueberdecken die Tiefen des Halls den Anschlag.
    f = np.fft.rfftfreq(n, 1 / sr)
    kern = (f > 120) & (f < 4000)
    leistung = (np.abs(np.fft.rfft(ir)) ** 2).mean(0)[kern]
    ir /= math.sqrt(np.average(leistung, weights=1 / f[kern]))
    ir = np.pad(ir, ((0, 0), (int(vorlauf * sr), 0)))
    for _ in range(7):
        i = int(rng.uniform(0.004, 0.012 + vorlauf + nachhall * 0.025) * sr)
        k = np.hanning(9) * rng.uniform(0.03, 0.09)
        ir[rng.integers(2), i:i + 9] += k
    return _blende(ir, sr, 0, nachhall * 0.2)


def _hall(x, sr, nass, nachhall=1.0, vorlauf=0.01, hell=9000):
    """Gibt das trockene Signal plus Hall zurueck (Stereo, laenger als x)."""
    if x.ndim == 1:
        x = np.stack([x, x])
    y = _falte(x, _raum(sr, nachhall, vorlauf, hell)) * nass
    y[:, :x.shape[-1]] += x
    return y


# ---------------------------------------------------------------- Lautheit

def _k_gewichtet(x, sr):
    """K-Bewertung nach ITU-R BS.1770 als Frequenzgang."""
    n = x.shape[-1]
    m = _fftlaenge(n + sr // 5)
    f = np.fft.rfftfreq(m, 1 / sr)
    # Koeffizienten der Norm gelten fuer 48 kHz; dort die Antwort ausrechnen.
    z = np.exp(-2j * np.pi * np.minimum(f, 23999) / 48000)
    h1 = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z * z) / \
         (1 - 1.69065929318241 * z + 0.73248077421585 * z * z)
    h2 = (1 - 2 * z + z * z) / (1 - 1.99004745483398 * z + 0.99007225036621 * z * z)
    return np.fft.irfft(np.fft.rfft(x, m) * h1 * h2, m)[..., :n]


def _bloecke(x, sr, fenster=0.4, schritt=0.1):
    x = np.atleast_2d(x)
    if x.shape[0] == 1:
        x = np.repeat(x, 2, 0)
    n, s = int(fenster * sr), int(schritt * sr)
    if x.shape[-1] < n:
        x = np.pad(x, ((0, 0), (0, n - x.shape[-1])))
    e = np.concatenate([[0.0], np.cumsum(np.sum(_k_gewichtet(x, sr) ** 2, 0))])
    i = np.arange(0, x.shape[-1] - n + 1, s)
    return np.maximum(e[i + n] - e[i], 0) / n


def lautheit(x, sr):
    """Integrierte Lautheit in LUFS (mit Torschaltung); -inf bei Stille."""
    p = _bloecke(x, sr)
    p = p[p > 10 ** ((-70 + 0.691) / 10)]
    if not len(p):
        return -math.inf
    p = p[p > p.mean() * 0.1]
    return -0.691 + 10 * math.log10(p.mean())


def _spitzenlautheit(x, sr):
    """Lautester 100-ms-Moment, passend fuer kurze Geraeusche."""
    return -0.691 + 10 * math.log10(_bloecke(x, sr, 0.1, 0.01).max() + 1e-12)


def _ueberspitzen(x, sr):
    """Betrag je Abtastwert inklusive der Spitzen zwischen den Werten (4-fach)."""
    n = x.shape[-1]
    aus = np.zeros(n)
    stueck, rand = 1 << 18, 2048
    for a in range(0, n, stueck):
        i, j = max(0, a - rand), min(n, a + stueck + rand)
        teil = x[:, i:j]
        k = _fftlaenge(teil.shape[-1] + 1024)
        spek = np.fft.rfft(teil, k)
        gross = np.zeros((x.shape[0], 2 * k + 1), complex)
        gross[:, :spek.shape[-1]] = spek
        fein = np.abs(np.fft.irfft(gross, 4 * k) * 4).max(0)
        fein = fein[:4 * (j - i)].reshape(-1, 4).max(1)
        e = min(n, a + stueck)
        aus[a:e] = fein[a - i:e - i]
    return aus


def spitze_dbtp(x, sr):
    return 20 * math.log10(_ueberspitzen(np.atleast_2d(x), sr).max() + 1e-12)


def _begrenzer(spitzen, gain, grenze, sr):
    """Verstaerkungskurve mit Vorausschau, die `grenze` sicher einhaelt."""
    b = max(1, sr // 1000)
    n = len(spitzen)
    k = math.ceil(n / b)
    p = np.pad(spitzen, (0, k * b - n)).reshape(k, b).max(1) * gain
    noetig = np.minimum(1.0, grenze / np.maximum(p, 1e-9))
    r = 6
    fenster = np.lib.stride_tricks.sliding_window_view(np.pad(noetig, r, mode="edge"), 2 * r + 1).min(1)
    kurve, g, los = np.empty(k), 1.0, 1 - math.exp(-1 / 90)
    for i, w in enumerate(fenster.tolist()):
        g = min(w, g + (1 - g) * los)
        kurve[i] = g
    glocke = np.hanning(2 * r + 1)[1:-1]            # bleibt innerhalb des Fensters
    glatt = np.convolve(np.pad(kurve, r - 1, mode="edge"), glocke / glocke.sum(), "valid")
    return np.interp(np.arange(n), (np.arange(k) + 0.5) * b, glatt)


# ---------------------------------------------------------------- Geraeusche
# Jede Funktion: (sekunden_oder_None, sr, rng) -> mono oder (2, n)

def _regen(sek, sr, rng):
    n = int(sek * sr)
    grund = _rausch(n, sr, rng, _baender((900, 1.5, 0.5), (4500, 1.3, 1.0), (180, 0.9, 0.35)), 2)
    grund *= 0.75 + 0.35 * _langsam(n, sr, rng, 2.5)
    aus = grund * 0.30
    # Einzelne Tropfen: kurze, leicht steigende Blasentoene in vielen Spielarten.
    for _ in range(36):
        d = rng.uniform(0.004, 0.018)
        t = _t(d * 6, sr)
        f = rng.uniform(700, 5200)
        ton = np.sin(2 * np.pi * f * t * (1 + rng.uniform(0, 0.6) * t / d / 6)) * np.exp(-t / d)
        ton += _rausch(len(t), sr, rng, _baender((4000, 1, 1))) * np.exp(-t / 0.0015) * 0.6
        ton = _blende(ton, sr, 0.0007, 0.003)
        anzahl = rng.poisson(sek * rng.uniform(1.0, 5.0))
        pulse = np.zeros((2, n))
        orte = rng.integers(0, n, anzahl)
        hoehe = rng.pareto(2.5, anzahl).clip(0, 5) * 0.35
        pan = rng.uniform(0.1, 0.9, anzahl)
        np.add.at(pulse[0], orte, hoehe * np.sqrt(1 - pan))
        np.add.at(pulse[1], orte, hoehe * np.sqrt(pan))
        aus += _falte(pulse, ton)[:, :n]
    return aus


def _stadt(sek, sr, rng):
    n = int(sek * sr)
    x = _rausch(n, sr, rng, lambda f: 1 / np.maximum(f, 60) ** 1.1 / (1 + (f / 900) ** 2), 2)
    x *= 0.6 + 0.4 * _langsam(n, sr, rng, 4)
    zeit = rng.uniform(1, 5)
    while zeit < sek + 3:                           # entfernte Autos ziehen vorbei
        breite = rng.uniform(1.3, 2.6)
        a, b = max(0, int((zeit - 3 * breite) * sr)), min(n, int((zeit + 3 * breite) * sr))
        if b > a:
            t = np.arange(a, b) / sr - zeit
            auto = _rausch(b - a, sr, rng, _baender((130, 0.8, 0.8), (650, 1.0, 0.7), (1500, 0.8, 0.2)))
            w = (np.tanh(t / breite) * rng.choice([-1, 1]) * 0.8 + 1) * np.pi / 4
            auto *= np.exp(-0.5 * (t / breite) ** 2) * rng.uniform(0.4, 1.0)
            x[:, a:b] += np.stack([auto * np.cos(w), auto * np.sin(w)])
        zeit += rng.uniform(5, 11)
    return x


def _kuehlschrank(sek, sr, rng):
    n = int(sek * sr)
    t = np.arange(n) / sr
    x = np.zeros((2, n))
    for f, h in ((50, 0.5), (100, 1.0), (150, 0.35), (200, 0.55), (300, 0.3), (400, 0.16), (500, 0.08), (700, 0.04)):
        phase = rng.uniform(0, 6)                               # links = rechts, sonst Ausloeschung in Mono
        for k in (0, 1):
            x[k] += h * np.sin(2 * np.pi * f * 0.994 * t + phase) \
                * _langsam(n, sr, rng, 1.7, 0.75, 1.0)
    return x + 0.25 * _rausch(n, sr, rng, _baender((350, 1.2, 1), (1800, 0.8, 0.15)), 2)


def _folge(sek, sr, takt, klang, kanaele=2, versatz=0.0, streuung=0.0, rng=None):
    """Setzt klang(i) im Takt hintereinander."""
    aus = np.zeros((kanaele, int((sek + 2.5) * sr)))
    i, zeit = 0, versatz
    while zeit < sek - 0.02:
        ort = zeit + (rng.normal(0, streuung) if streuung else 0)
        _addiere(aus, klang(i), max(0, int(ort * sr)))
        zeit += takt(i) if callable(takt) else takt
        i += 1
    return aus


def _uhr(sek, sr, rng):
    def tick(hoch):
        y = np.zeros(int(0.12 * sr))
        for ort, h in ((0, 0.45), (0.011, 1.0), (0.019, 0.3)):  # Hemmung: drei winzige Schlaege
            m = _moden(0.08, sr, [(2350 * hoch, 1, .006), (3900 * hoch, .7, .004), (6100 * hoch, .4, .003),
                                  (820 * hoch, .6, .012), (310, .35, .02)])
            _addiere(y, _blende(m, sr, 0.0006, 0.01), int(ort * sr), h)
        return _hall(_blende(y, sr, 0, 0.01), sr, 0.35, 0.45)
    a, b = tick(1.0), tick(0.88)
    return _folge(sek or 4, sr, 1.0, lambda i: (a if i % 2 == 0 else b) * rng.uniform(.88, 1), versatz=0.05)


def _glas(sek, sr, rng):
    """Glas wird auf den Tisch gestellt und klingt kurz nach."""
    liste = []
    for f, h, d in ((1740, 1, .26), (3010, .75, .2), (4620, .5, .13), (6480, .3, .09), (8700, .18, .05)):
        f *= rng.uniform(.98, 1.02)
        liste += [(f, h, d), (f * 1.0035, h * .6, d * .9)]
    kling = _blende(_moden(1.2, sr, liste), sr, 0.0008, 0.1)
    tisch = _moden(0.3, sr, [(165, 1, .03), (290, .7, .022), (520, .4, .012)])
    tisch += _rausch(len(tisch), sr, rng, _baender((900, 1.2, 1))) * np.exp(-_t(.3, sr) / .004) * .5
    tisch = _blende(tisch, sr, 0.001, 0.05)
    y = np.zeros(int(1.5 * sr))
    _addiere(y, tisch, 0, 1.0)
    _addiere(y, kling, int(.002 * sr), .5)
    _addiere(y, tisch, int(.075 * sr), .3)
    _addiere(y, kling, int(.076 * sr), .22)
    return _hall(y, sr, 0.3, 0.6)


def _tuer(sek, sr, rng):
    """Zimmertuer faellt ins Schloss."""
    y = np.zeros(int(1.2 * sr))
    luft = _rausch(int(.3 * sr), sr, rng, _baender((350, 1.1, 1)))
    _addiere(y, _blende(luft * np.linspace(0, 1, len(luft)) ** 2, sr, .02, .03), 0, .05)
    schlag = _moden(.7, sr, [(82, 1, .09), (137, .8, .07), (214, .6, .05), (355, .4, .035), (610, .22, .02)])
    schlag = _satt(schlag * .8, 1.6)
    schlag += _rausch(len(schlag), sr, rng, _baender((700, 1.3, 1))) * np.exp(-_t(.7, sr) / .012) * .28
    _addiere(y, _blende(schlag, sr, .0015, .1), int(.27 * sr))
    for ort, h in ((.262, .25), (.335, .4), (.36, .18)):        # Falle und Schliessblech
        k = _moden(.09, sr, [(1450, 1, .008), (2600, .8, .006), (4100, .5, .004)])
        _addiere(y, _blende(k, sr, .0006, .02), int(ort * sr), h)
    return _hall(y, sr, 0.5, 0.7)


def _papier(sek, sr, rng):
    sek = sek or 1.4
    n = int(sek * sr)
    basis = _rausch(n, sr, rng, _baender((5200, .9, 1), (2100, .7, .55), (700, .6, .12)))
    huelle = np.zeros(n)
    for zentrum in np.arange(.15, sek, .42):                    # einzelne Handbewegungen
        zentrum += rng.uniform(-.08, .08)
        t = np.arange(n) / sr - zentrum
        huelle += np.exp(-0.5 * (t / rng.uniform(.06, .13)) ** 2) * rng.uniform(.5, 1)
    knister = np.zeros(n)                                       # Knicke: viele kleine Impulse
    orte = rng.integers(0, n, int(sek * 420))
    np.add.at(knister, orte, rng.pareto(1.8, len(orte)).clip(0, 8) * .25)
    korn = np.exp(-_t(.012, sr) / .0022) * (1 - np.exp(-_t(.012, sr) / .0004))
    knister = _falte(knister, korn)[:n]
    y = basis * huelle * (.12 + knister)
    return _hall(y, sr, .15, .4)


def _ein_schritt(sr, rng, hart=1.0):
    n = int(.32 * sr)
    t = np.arange(n) / sr
    f = rng.uniform(.93, 1.07)
    y = _moden(.32, sr, [(92 * f, 1, .035), (168 * f, .8, .025), (285 * f, .45, .016)])
    y += _rausch(n, sr, rng, _baender((650, 1.1, 1), (2600, .9, .35))) * np.exp(-t / .009) * .45 * hart
    roll = np.exp(-0.5 * ((t - .095) / .028) ** 2)              # Abrollen der Sohle
    y += _rausch(n, sr, rng, _baender((2400, 1, 1), (500, .8, .5))) * roll * .11
    y += _rausch(n, sr, rng, _baender((420, .9, 1))) * np.exp(-0.5 * ((t - .13) / .010) ** 2) * .2
    return _blende(y, sr, .0015, .06)


def _schritte(sek, sr, rng):
    x = _folge(sek or 2.2, sr, .56,
               lambda i: _stereo(_ein_schritt(sr, rng) * rng.uniform(.8, 1), -.12 if i % 2 else .12),
               versatz=.03, streuung=.012, rng=rng)
    return _hall(x, sr, .35, .6)


def _band_schweif(sek, sr, rng, verlauf, breite=.55, spitze=.55):
    """Rauschen mit wandernder Mitte: verlauf(u) in Hz, u = 0..1."""
    n = int(sek * sr)
    u = np.arange(n) / n
    mitte = np.log2(verlauf(u))
    y = np.zeros((2, n))
    for lf in np.arange(6.5, 13.4, .4):
        if 2 ** lf > sr * .42:
            break
        y += _rausch(n, sr, rng, _baender((2 ** lf, .22, 1)), 2) * np.exp(-0.5 * ((lf - mitte) / breite) ** 2)
    h = np.where(u < spitze, (u / spitze) ** 2.4, np.maximum(0, (1 - u) / (1 - spitze)) ** 1.7)
    return y * h


def _whoosh(sek, sr, rng):
    sek = max(.12, sek or .55)
    return _blende(_band_schweif(sek, sr, rng, lambda u: 350 + 2300 * np.exp(-((u - .55) / .24) ** 2)), sr, .01, .03)


def _springseil(sek, sr, rng):
    takt = .46
    def runde(i):
        y = np.zeros((2, int(.62 * sr)))
        w = _band_schweif(.30, sr, rng, lambda u: 500 + 1500 * np.sin(np.pi * u) ** 2, .5, .6)
        _addiere(y, w, 0, .35)
        n = int(.12 * sr)
        klatsch = _rausch(n, sr, rng, _baender((1700, 1, 1), (420, .7, .6))) * np.exp(-_t(.12, sr) / .007)
        _addiere(y, _stereo(_blende(klatsch, sr, .001, .03)), int(.25 * sr), .55 * rng.uniform(.8, 1))
        _addiere(y, _stereo(_ein_schritt(sr, rng, .5)), int(.34 * sr), .5 * rng.uniform(.8, 1))
        return y
    return _hall(_folge(sek or 2.75, sr, takt, runde, streuung=.008, rng=rng), sr, .3, .9)


def _ein_sandsack(sr, rng, kraft=1.0):
    f = rng.uniform(.93, 1.07)
    n = int(.6 * sr)
    t = np.arange(n) / sr
    y = _satt(_gleiter(.6, sr, 175 * f, 68 * f, .022, .085), 2.2)
    y += _rausch(n, sr, rng, _baender((900, .9, 1), (2300, .7, .4))) * np.exp(-t / .011) * .42
    y += _rausch(n, sr, rng, _baender((260, .8, 1))) * np.exp(-t / .05) * .22
    kette = np.zeros(n)
    for _ in range(9):
        c = _moden(.08, sr, [(rng.uniform(2300, 6800), 1, .010) for _ in range(3)])
        _addiere(kette, _blende(c, sr, .0008, .02), int(rng.uniform(.02, .34) * sr), rng.uniform(.004, .018))
    return _blende(y + kette, sr, .0015, .15) * kraft


def _sandsack(sek, sr, rng):
    if not sek:
        x = _stereo(_ein_sandsack(sr, rng))
    else:                                                       # links-rechts, Pause, Kombination
        muster = (.42, .30, .78, .42, .24, .26, .95)
        x = _folge(sek, sr, lambda i: muster[i % 7],
                   lambda i: _stereo(_ein_sandsack(sr, rng, rng.uniform(.7, 1)), .1 * (-1) ** i),
                   streuung=.012, rng=rng)
    return _hall(x, sr, .35, .9)


def _treffer(sek, sr, rng):
    """Handschuh trifft: Lederklatschen, Koerper, kurzer Raum."""
    n = int(.5 * sr)
    t = np.arange(n) / sr
    y = _satt(_gleiter(.5, sr, 260, 82, .016, .06), 2.6)
    y += _rausch(n, sr, rng, _baender((1500, .75, 1), (3400, .7, .45))) * np.exp(-t / .013) * .75
    y += _rausch(n, sr, rng, _baender((1100, .8, 1))) * np.exp(-0.5 * ((t - .012) / .005) ** 2) * .4
    return _hall(_blende(_satt(y * .7, 1.5), sr, .001, .12), sr, .4, .9)


def _ringglocke(sek, sr, rng):
    f0 = 742
    liste = []
    for v, h, d in ((.5, .25, 1.5), (1, 1, 1.25), (1.19, .45, 1.0), (1.51, .35, .8), (2.02, .7, .75),
                    (2.67, .4, .45), (3.03, .42, .4), (4.1, .3, .24), (5.4, .2, .14), (6.8, .13, .09)):
        liste += [(f0 * v, h, d), (f0 * v * 1.0016, h * .5, d)]
    y = _moden(4.0, sr, liste)
    y += _rausch(len(y), sr, rng, _baender((5000, .9, 1))) * np.exp(-np.arange(len(y)) / sr / .003) * .6
    return _hall(_blende(y, sr, .0008, .8), sr, .35, 1.4)


def _ringglocke3(sek, sr, rng):
    g = _ringglocke(None, sr, rng)
    y = np.zeros((2, g.shape[-1] + int(.8 * sr)))
    for i in range(3):
        _addiere(y, g, int(i * .34 * sr), (.9, .85, 1)[i])
    return y


def _saege(phase, dphase):
    """Saegezahn mit geglaetteter Kante (PolyBLEP), phase in Umdrehungen."""
    p = phase % 1.0
    y = 2 * p - 1
    a = p < dphase
    b = p > 1 - dphase
    q = p / dphase
    y = np.where(a, y - (2 * q - q * q - 1), y)
    q = (p - 1) / dphase
    return np.where(b, y - (q * q + 2 * q + 1), y)


def _stimmengewirr(sek, sr, rng, jubel):
    """Menge: viele kuenstliche Kehlen auf offenen Vokalen plus Hauchrauschen."""
    n = int(sek * sr)
    aus = np.zeros((2, n))
    vokale = (((750, .22, 1), (1200, .2, .6), (2600, .2, .2)), ((520, .22, 1), (950, .2, .5), (2500, .2, .12)),
              ((600, .22, 1), (1650, .2, .5), (2600, .2, .25)))
    for formanten in vokale:
        gruppe = np.zeros((2, n))
        for _ in range(14):
            f0 = rng.choice([rng.uniform(105, 190), rng.uniform(190, 330)]) * (1.35 if jubel else 1)
            f = f0 * 2 ** (_langsam(n, sr, rng, .5, -3, 4 if jubel else 2) / 12)
            ph = np.cumsum(f) / sr + rng.uniform()
            laut = _langsam(n, sr, rng, .8 if jubel else .23, -.5, 1).clip(0, 1) ** 1.3
            w = rng.uniform(.1, 1.47)
            s = _saege(ph, f / sr) * laut
            gruppe[0] += s * math.cos(w)
            gruppe[1] += s * math.sin(w)
        gruppe += _rausch(n, sr, rng, lambda f: 1 / np.maximum(f, 200) ** .5, 2) * (2.2 if jubel else 1.3)
        m = _fftlaenge(n + 4096)
        kurve = _baender(*formanten, (230, .7, .3), (4600, .6, .07))(np.fft.rfftfreq(m, 1 / sr))
        aus += np.fft.irfft(np.fft.rfft(gruppe, m) * kurve, m)[:, :n]
    aus /= np.sqrt(np.mean(aus ** 2))
    aus = _hall(aus, sr, .9, 1.8, .03, 6000)[:, :n]
    aus /= np.sqrt(np.mean(aus ** 2))
    return aus * (.75 + .35 * _langsam(n, sr, rng, 1.5))


def _applaus(sek, sr, rng):
    sek = sek or 3.5
    n = int(sek * sr)
    aus = np.zeros((2, n))
    for _ in range(40):
        d = rng.uniform(.004, .009)
        k = _rausch(int(.05 * sr), sr, rng, _baender((rng.uniform(900, 2400), .6, 1)))
        k = _blende(k * np.exp(-_t(.05, sr) / d)[:len(k)], sr, .0008, .01)
        takt = rng.uniform(.19, .29)
        orte = np.arange(rng.uniform(0, .3), sek, takt)
        orte = ((orte + rng.normal(0, .015, len(orte))).clip(0, sek - .001) * sr).astype(int)
        p = np.zeros((2, n))
        w, h = rng.uniform(.1, 1.47), rng.uniform(.3, 1)
        np.add.at(p[0], orte, h * math.cos(w))
        np.add.at(p[1], orte, h * math.sin(w))
        aus += _falte(p, k)[:, :n]
    u = np.arange(n) / sr
    return _hall(aus * np.minimum(1, .2 + u / .8) * np.minimum(1, (sek - u) / 1.2), sr, .5, 1.6, .02, 8000)


def _publikum(sek, sr, rng):
    return _stimmengewirr(sek, sr, rng, False)


def _jubel(sek, sr, rng):
    sek = sek or 4.0
    x = _stimmengewirr(sek, sr, rng, True)
    a = _applaus(sek, sr, rng)[:, :x.shape[-1]]
    u = np.arange(x.shape[-1]) / sr
    return (x + a / np.sqrt(np.mean(a * a)) * .55) * np.minimum(1, u / .5) ** 1.5 * np.minimum(1, (sek - u) / 1.5)


def _herzschlag(sek, sr, rng):
    def paar(i):
        y = np.zeros(int(.75 * sr))
        for ort, h, f in ((0, 1, 1), (.29, .7, 1.18)):
            s = _satt(_gleiter(.4, sr, 98 * f, 52 * f, .03, .065), 3.0)
            s += _satt(_gleiter(.4, sr, 290 * f, 165 * f, .02, .035), 1.5) * .55   # hoerbar auf dem Handy
            _addiere(y, _blende(_filter(s, sr, None, 600), sr, .005, .1), int(ort * sr), h * rng.uniform(.94, 1))
        return y
    return _folge(sek or 2.7, sr, .92, paar, 1, .02)[0]


def _einschlag(sek, sr, rng):
    n = int(2.2 * sr)
    t = np.arange(n) / sr
    y = _satt(_gleiter(2.2, sr, 120, 38, .09, .5), 2.4)
    y += _satt(_gleiter(2.2, sr, 240, 96, .05, .18), 2) * .5
    y += _rausch(n, sr, rng, _baender((300, 1.3, 1), (1500, 1, .2))) * np.exp(-t / .07) * .45
    return _hall(_blende(y, sr, .003, .7), sr, .6, 2.4, .015, 4000)


# name: (Funktion, Pegel in LUFS, Flaeche?). Flaechen: Dauerlautheit, sonst Spitzenmoment.
GERAEUSCHE = {
    "regen": (_regen, -29, True),
    "stadt": (_stadt, -31, True),
    "kuehlschrank": (_kuehlschrank, -35, True),
    "publikum": (_publikum, -26, True),
    "uhr": (_uhr, -30, False),
    "glas": (_glas, -22, False),
    "tuer": (_tuer, -18, False),
    "papier": (_papier, -25, False),
    "schritte": (_schritte, -23, False),
    "springseil": (_springseil, -21, False),
    "sandsack": (_sandsack, -15, False),
    "treffer": (_treffer, -12, False),
    "ringglocke": (_ringglocke, -17, False),
    "ringglocke3": (_ringglocke3, -17, False),
    "applaus": (_applaus, -21, False),
    "jubel": (_jubel, -18, False),
    "herzschlag": (_herzschlag, -21, False),
    "whoosh": (_whoosh, -20, False),
    "einschlag": (_einschlag, -13, False),
}
_ANDERS = {
    "stadt_nacht": "stadt", "stadt_nachts": "stadt", "nachtstadt": "stadt", "kuehlschrankbrummen": "kuehlschrank",
    "uhrticken": "uhr", "ticken": "uhr", "tuerschlag": "tuer", "handschuh": "treffer",
    "handschuhtreffer": "treffer", "schlag": "treffer", "glocke": "ringglocke", "menge": "publikum",
    "herz": "herzschlag", "impact": "einschlag", "tiefer_einschlag": "einschlag", "stille_effekt": "stille",
    "schritt": "schritte", "seil": "springseil", "boxsack": "sandsack", "brief": "papier",
}


def _name(name):
    s = str(name).strip().lower()
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss"), (" ", "_"), ("-", "_")):
        s = s.replace(a, b)
    return _ANDERS.get(s, s)


def geraeusch(name, laenge=None, sr=48000, nummer=0):
    """Ein Geraeusch als (2, n) auf seinem Normalpegel."""
    name = _name(name)
    funktion, pegel, flaeche = GERAEUSCHE[name]
    if flaeche:
        laenge = laenge or 4.0
    x = funktion(laenge, sr, _rng(name, nummer))
    x = np.stack([x, x]) if x.ndim == 1 else x
    x = _filter(x, sr, 28)
    ist = lautheit(x, sr) if flaeche else _spitzenlautheit(x, sr)
    if math.isfinite(ist):
        x = x * _db(pegel - ist)
    if laenge:
        aus = min(.6, laenge * .3) if flaeche else min(.12, laenge * .3)
        x = x[:, :int(laenge * sr)]
        return _blende(x, sr, min(.6, laenge * .3) if flaeche else .001, aus)
    return _blende(x, sr, .001, .05)


# ---------------------------------------------------------------- Instrumente

def _hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


@lru_cache(maxsize=512)
def _klavier(midi, staerke, sek, sr):
    """Gedaempftes Klavier: verstimmte Saiten, Steifigkeit, Filzhammer, Daempfer."""
    rng = _rng("klavier", midi, staerke)
    f0 = _hz(midi)
    nach = .22
    n = int((sek + nach) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    steif = 2.2e-4 * 2 ** ((midi - 60) / 9)
    grenze = 700 + 3300 * staerke ** 1.3 + f0 * .8
    grund = .75 * (f0 / 220) ** .55                            # Abklingrate des Grundtons
    y = np.zeros(n, dtype=np.float32)
    for k in range(1, 33):
        f = k * f0 * math.sqrt(1 + steif * k * k)
        if f > min(9500, sr * .42):
            break
        h = abs(math.sin(math.pi * k * .118)) / k ** .55 * math.exp(-f / grenze) * rng.uniform(.8, 1.2)
        rate = grund * (1 + .22 * (k - 1) + (f / 4500) ** 2)
        m = min(n, int(12 / rate * sr))                         # Rest liegt unter -60 dB
        tt = t[:m]
        huelle = .72 * np.exp(-2.6 * rate * tt) + .28 * np.exp(-.62 * rate * tt)
        if m < n:
            huelle = huelle * np.minimum(1, (m - np.arange(m, dtype=np.float32)) / (.1 * m))
        for cent, a in ((0, .6), (rng.uniform(.5, 1.3), .4)):
            y[:m] += h * a * np.sin(2 * math.pi * f * 2 ** (cent / 1200) * tt + rng.uniform(0, .6)) * huelle
    y = y.astype(float)
    auf = .0018 + .004 * (1 - staerke)                          # Filz: weicher Anschlag
    y *= 1 - np.exp(-(np.arange(n) / sr / auf) ** 1.5)
    # Hammer- und Mechanikgeraeusch: kurz, leise, gibt dem Ton den Anfang.
    kn = min(n, int(.09 * sr))
    tk = np.arange(kn) / sr
    klopf = _rausch(kn, sr, rng, _baender((420, 1, 1), (1800, .9, .25 + .4 * staerke))) * np.exp(-tk / .010)
    klopf += np.sin(2 * np.pi * 118 * tk) * np.exp(-tk / .022) * .8
    y /= np.abs(y).max() + 1e-9
    y[:kn] += _blende(klopf, sr, .0015, .02) * .035
    ende = int(sek * sr)                                        # Daempfer faellt
    y[ende:] *= np.exp(-np.arange(n - ende) / sr / .055)
    return _blende(y, sr, .0003, .03) * staerke ** 1.4


def _streicher(noten, sek, sr, rng, an=.7, ab=.9, hell=2200, spieler=5, kurve=None):
    """Streichergruppe als Flaeche: mehrere leicht verstimmte Spieler je Ton."""
    n = int((sek + ab) * sr)
    t = np.arange(n) / sr
    y = np.zeros((2, n))
    for midi in noten:
        f0 = _hz(midi)
        for _ in range(spieler):
            vib = np.sin(2 * np.pi * rng.uniform(4.6, 5.9) * t + rng.uniform(0, 6)) * np.minimum(1, t / 1.0)
            cent = rng.normal(0, 5) + vib * rng.uniform(4, 9) + _langsam(n, sr, rng, .35, -4, 4)
            f = f0 * 2 ** (cent / 1200)
            s = _saege(np.cumsum(f) / sr + rng.uniform(), f / sr)
            s *= _langsam(n, sr, rng, .3, .7, 1.0)
            w = np.clip(.785 + (60 - midi) * .012 + rng.normal(0, .28), .15, 1.42)
            y[0] += s * math.cos(w)
            y[1] += s * math.sin(w)
    # Holzkoerper und Bogenrauschen
    m = _fftlaenge(n + 4800)
    f = np.fft.rfftfreq(m, 1 / sr)
    koerper = .55 + _baender((290, .35, .5), (480, .3, .45), (1050, .5, .35), (2700, .4, .25))(f)
    y = np.fft.irfft(np.fft.rfft(y, m) * koerper, m)[:, :n]
    y = _filter(_filter(y, sr, 60, hell), sr, None, hell * 2)
    y += _rausch(n, sr, rng, _baender((2600, .9, 1)), 2) * np.sqrt(np.mean(y * y)) * .035
    h = np.minimum(1, t / an)
    h = h * h * (3 - 2 * h) * np.where(t < sek, 1, .5 + .5 * np.cos(np.pi * np.minimum(1, (t - sek) / ab)))
    if kurve is not None:
        h = h * kurve(np.minimum(1, t / sek))
    return y * h / math.sqrt(len(noten) * spieler)


@lru_cache(maxsize=128)
def _kurzstrich(midi, sr, spielart, sek=.16):
    """Kurzer, bissiger Streicherton fuer Ostinati."""
    rng = _rng("kurz", midi, spielart)
    y = _streicher((midi,), sek, sr, rng, .012, .16, 3200, 4)
    t = np.arange(y.shape[-1]) / sr
    return y * (.35 + .65 * np.exp(-t / .07))


@lru_cache(maxsize=32)
def _trommel(art, sr, spielart=0):
    rng = _rng("trommel", art, spielart)
    v = rng.uniform(.97, 1.03)
    if art == "gross":
        t = _t(1.1, sr)
        y = _satt(_gleiter(1.1, sr, 118 * v, 58 * v, .04, .24), 2.0)
        y += _gleiter(1.1, sr, 210 * v, 152 * v, .03, .10) * .4
        y += _rausch(len(t), sr, rng, _baender((700, 1.1, 1), (2500, .8, .2))) * np.exp(-t / .012) * .35
    elif art == "tom":
        t = _t(.6, sr)
        y = _satt(_gleiter(.6, sr, 215 * v, 128 * v, .03, .12), 1.6)
        y += _rausch(len(t), sr, rng, _baender((1200, 1, 1))) * np.exp(-t / .010) * .3
    else:                                                       # "rand": Stock auf Holzrand
        t = _t(.16, sr)
        y = _moden(.16, sr, [(780 * v, 1, .016), (1630 * v, .7, .010), (2900 * v, .35, .006)])
        y += _rausch(len(t), sr, rng, _baender((3800, .9, 1))) * np.exp(-t / .006) * .35
    return _blende(y, sr, .0015, .06)


# ---------------------------------------------------------------- Komposition
# Leitmotiv: ein Schritt abwaerts, dann ein Sprung nach oben - jemand sackt
# weg und richtet sich auf. In Moll faellt die Phrase danach zurueck, in Dur
# steigt sie weiter. (Schlag, Laenge in Schlaegen, MIDI)

_MOLL = (
    ((45, 52, 57, 60), ((0, 1, 72), (1, .5, 71), (1.5, 2.5, 76))),
    ((41, 48, 57, 60), ((0, 1, 74), (1, .5, 72), (1.5, 2.5, 69))),
    ((38, 50, 57, 65), ((0, 1, 74), (1, .5, 72), (1.5, 1.5, 77), (3, 1, 76))),
    ((40, 52, 57, 59), ((0, 1, 74), (1, 3, 71))),
    ((41, 48, 57, 64), ((0, 1, 72), (1, .5, 71), (1.5, 2.5, 76))),
    ((43, 50, 55, 59), ((0, 1.5, 74), (1.5, 2.5, 67))),
    ((38, 50, 53, 60), ((0, 1, 69), (1, .5, 67), (1.5, 2.5, 72))),
    ((40, 52, 56, 59), ((0, 1, 72), (1, 3, 71))),
)
_MOLL_SCHLUSS = ((45, 52, 57, 59), ((0, 1, 72), (1, 3, 69)))
_DUR = (
    ((48, 55, 60, 64), ((0, 1, 76), (1, .5, 74), (1.5, 2.5, 79))),
    ((47, 55, 59, 62), ((0, 1, 77), (1, .5, 76), (1.5, 2.5, 74))),
    ((45, 52, 60, 64), ((0, 1, 76), (1, .5, 74), (1.5, 1.5, 81), (3, 1, 79))),
    ((41, 53, 57, 60), ((0, 1, 77), (1, 1, 76), (2, 2, 72))),
    ((48, 55, 60, 64), ((0, 1, 76), (1, .5, 74), (1.5, 2.5, 79))),
    ((43, 55, 59, 62), ((0, 1, 81), (1, .5, 79), (1.5, 2.5, 83))),
    ((41, 53, 57, 60), ((0, 1, 84), (1, .5, 83), (1.5, 1.5, 81), (3, 1, 79))),
    ((43, 53, 55, 60), ((0, 1, 77), (1, 1, 76), (2, 2, 74))),
)
_DUR_SCHLUSS = ((48, 55, 60, 64), ((0, 1, 76), (1, .5, 74), (1.5, 2.5, 72)))


def _takte(dauer, tempo):
    """Taktzahl und angepasste Schlaglaenge, damit die Phrase mit der Szene endet."""
    schlag = 60 / tempo
    n = max(1, round(dauer / (4 * schlag)))
    return n, float(np.clip(dauer / n, 4 * schlag * .8, 4 * schlag * 1.25)) / 4


class _Partitur:
    def __init__(self, dauer, sr, rng):
        self.sr, self.rng, self.dauer = sr, rng, dauer
        n = int((dauer + 4) * sr)
        self.schlagwerk = 1.0
        self.klavier, self.streicher, self.trommeln = (np.zeros((2, n)) for _ in range(3))

    def taste(self, zeit, midi, sek, staerke, frei=.010):
        if not 0 <= zeit < self.dauer - .05:
            return
        zeit = max(0, zeit + self.rng.normal(0, frei) if zeit > 0 else 0)
        staerke = round(float(np.clip(staerke * self.rng.uniform(.92, 1.08), .1, 1)), 2)
        ton = _klavier(midi, staerke, round(max(.2, min(sek, 7)), 1), self.sr)
        _addiere(self.klavier, _stereo(ton, np.clip((midi - 64) / 60, -.45, .45)), int(zeit * self.sr))

    def flaeche(self, zeit, noten, sek, pegel, **art):
        _addiere(self.streicher, _streicher(noten, sek, self.sr, self.rng, **art), int(zeit * self.sr), pegel)

    def strich(self, zeit, midi, pegel):
        if 0 <= zeit < self.dauer - .04:
            zeit = max(0, zeit + self.rng.normal(0, .003))
            _addiere(self.streicher, _kurzstrich(midi, self.sr, int(self.rng.integers(3))),
                     int(zeit * self.sr), pegel * self.rng.uniform(.88, 1.05))

    def trommel(self, zeit, art, pegel, pan=0.0):
        if 0 <= zeit < self.dauer - .04:
            zeit = max(0, zeit + self.rng.normal(0, .003))
            _addiere(self.trommeln, _stereo(_trommel(art, self.sr, int(self.rng.integers(3))), pan),
                     int(zeit * self.sr), self.schlagwerk * pegel * self.rng.uniform(.9, 1.05))

    def fertig(self):
        sr = self.sr
        x = _hall(self.klavier, sr, .32, 2.3, .022, 6500)
        x[:, :self.streicher.shape[-1]] += _hall(self.streicher, sr, .40, 2.3, .022, 6500)[:, :self.streicher.shape[-1]]
        t = _hall(self.trommeln, sr, .35, 1.5, .012, 5000)
        x[:, :t.shape[-1]] += t[:, :x.shape[-1]]
        return x


def _spiele_thema(p, takte, schluss, tempo, staerke, oktave=False, begleitung=(0, 1, 2, 3, 2, 1), flaeche_ab=2):
    n, s = _takte(p.dauer, tempo)
    for i in range(n):
        akkord, melodie = schluss if n > 1 and i == n - 1 else takte[i % len(takte)]
        a = i * 4 * s
        letzter = i == n - 1
        for schlag, laenge, midi in melodie:
            gewicht = 1.0 if schlag == 1.5 else .86             # der Sprung ist das Ziel
            halten = (4 - schlag) * s if laenge >= 1.5 else laenge * s + .25
            p.taste(a + schlag * s, midi, halten + (2.5 if letzter else .1), staerke * gewicht)
            if oktave and laenge >= 1:
                p.taste(a + schlag * s, midi - 12, halten, staerke * .55)
        p.taste(a, akkord[0], 4 * s + (2 if letzter else .1), staerke * .62)
        if letzter:                                             # am Ende nur noch ausklingen
            for k, m in enumerate(akkord[1:]):
                p.taste(a + (.06 + .05 * k), m, 4 * s + 2, staerke * .45)
        else:
            schritte = 8
            for k in range(1, schritte):
                m = akkord[begleitung[k % len(begleitung)]]
                p.taste(a + k * 4 * s / schritte, m, (4 - k / 2) * s + .1, staerke * (.42 if k % 2 else .48))
        if i >= flaeche_ab or oktave or letzter:                # auch kurze Szenen verklingen getragen
            p.flaeche(a, akkord[1:], 4 * s, .20 if oktave else .11, an=1.1, ab=2.8 if letzter else 1.3,
                      hell=2600 if oktave else 1500)
    return n, s


def _melancholisch(p):
    _spiele_thema(p, _MOLL, _MOLL_SCHLUSS, 66, .5, begleitung=(0, 1, 2, 3, 2, 1), flaeche_ab=2)


def _leer(p):
    """Nur das halbe Motiv: der Schritt nach unten, der Sprung bleibt aus."""
    n, s = _takte(p.dauer, 58)
    p.flaeche(0, (45, 52), p.dauer, .07, an=min(2, p.dauer / 3), ab=1.5, hell=700, spieler=9)
    p.flaeche(0, (76,), p.dauer, .012, an=min(3, p.dauer / 2), ab=1.5, hell=2600, spieler=4)
    for i in range(n):
        a = i * 4 * s
        if i % 2 == 0:
            p.taste(a, 72, 1.1 * s, .40)
            p.taste(a + s, 71, 3.4 * s, .34)
        else:
            p.taste(a + s, 57, 3 * s, .30)
            p.taste(a + 2 * s, 64, 3 * s, .26)


def _aufbau(p):
    n, s = _takte(p.dauer, 104)
    p.schlagwerk = .55                                          # sonst verdecken sie die Streicher
    gesamt = 4 * n * s
    for i in range(n):
        akkord = (_MOLL[0], _MOLL[4], _MOLL[2], _MOLL[3])[i % 4][0]
        u = i / max(1, n - 1)
        a = i * 4 * s
        grund = akkord[0] + (12 if akkord[0] < 43 else 0)
        for k in range(8):                                      # Ostinato in Achteln
            m = grund + (0, 0, 7, 0, 12, 0, 7, 0)[k]
            p.strich(a + k * s / 2, m, (.32 if k % 4 == 0 else .2) * (.55 + .6 * u))
        for k in range(4):
            if k == 0 or u > .3:
                p.trommel(a + k * s, "gross", (.55 if k == 0 else .3) * (.45 + .65 * u))
            if u > .6:
                p.trommel(a + (k + .5) * s, "tom", .25 * u, .3 if k % 2 else -.3)
        p.flaeche(a, akkord[1:], 4 * s, .09 + .13 * u, an=.35, ab=.5, hell=1300 + 1700 * u)
        if i % 2 == 0:                                          # Motiv im Klavier
            for schlag, laenge, midi in _MOLL[i % 4][1]:
                p.taste(a + schlag * s, midi, laenge * s + .5, .45 + .25 * u)
                p.taste(a + schlag * s, midi - 12, laenge * s + .5, .35 + .2 * u)
    for k in range(8):                                          # Wirbel zum Schluss
        p.trommel(gesamt - s * 2 + k * s / 4, "tom", .15 + .05 * k, .4 * (-1) ** k)


def _kampf(p):
    n, s = _takte(p.dauer, 138)
    p.schlagwerk = .42
    for i in range(n):
        akkord = (_MOLL[0], _MOLL[4], _MOLL[2], _MOLL[7])[i // 2 % 4][0]
        a = i * 4 * s
        grund = akkord[0] + (12 if akkord[0] < 43 else 0)
        for k in range(16):
            m = grund + (0, 0, 12, 0, 0, 7, 0, 0, 12, 0, 0, 7, 0, 12, 7, 12)[k]
            p.strich(a + k * s / 4, m, .34 if k in (0, 5, 8, 11) else .19)
        for k, art, h in ((0, "gross", .85), (1.5, "gross", .6), (2.5, "tom", .5), (3, "gross", .7),
                          (3.5, "tom", .5), (.75, "tom", .3), (1, "rand", .28), (3, "rand", .3)):
            p.trommel(a + k * s, art, h, {"tom": .35, "rand": -.3}.get(art, 0))
        if i % 4 == 3:
            for k in range(6):
                p.trommel(a + (2.5 + k / 4) * s, "tom", .35 + .06 * k, .4 * (-1) ** k)
        if i % 2 == 0:
            p.flaeche(a, akkord[1:], 8 * s, .20, an=.08, ab=.3, hell=2800,
                      kurve=lambda u: .65 + .35 * u)
            motiv = _MOLL[(0, 4, 2, 3)[i // 2 % 4]][1]          # Leitmotiv, doppelt so breit
            for schlag, laenge, midi in motiv:
                zeit = a + schlag * 2 * s
                if zeit < p.dauer - .2:
                    p.flaeche(zeit, (midi, midi - 12), min(laenge * 2 * s, p.dauer - zeit), .20,
                              an=.06, ab=.2, hell=3400, spieler=5)


def _hoffnung(p):
    n, s = _spiele_thema(p, _DUR, _DUR_SCHLUSS, 74, .62, oktave=True, begleitung=(0, 1, 2, 3, 2, 3))
    for i in range(n):
        a = i * 4 * s
        akkord, melodie = _DUR_SCHLUSS if n > 1 and i == n - 1 else _DUR[i % 8]
        if i >= max(1, n // 2):                                 # Streicher uebernehmen die Melodie
            for schlag, laenge, midi in melodie:
                p.flaeche(a + schlag * s, (midi, midi - 12), laenge * s, .13, an=.18, ab=.45, hell=3000)
            p.trommel(a, "gross", .34)
            if i < n - 1:
                p.trommel(a + 2.5 * s, "gross", .2)
        p.flaeche(a, (akkord[0],), 4 * s, .14, an=.5, ab=.8, hell=900)


_STUECKE = {"melancholisch": (_melancholisch, -22), "leer": (_leer, -27), "aufbau": (_aufbau, -20),
            "kampf": (_kampf, -17.5), "hoffnung": (_hoffnung, -19)}


def musik(stimmung, sek, sr=48000, nummer=0):
    """Ein Musikabschnitt samt Ausklang (laenger als `sek`)."""
    stueck, pegel = _STUECKE[stimmung]
    p = _Partitur(sek, sr, _rng("musik", stimmung, nummer))
    stueck(p)
    x = _filter(p.fertig(), sr, 35)
    ist = lautheit(x[:, :int(sek * sr)], sr)
    return x * _db(pegel - ist) if math.isfinite(ist) else x


# ---------------------------------------------------------------- Mischung

def _mono(daten):
    x = np.asarray(daten)
    ganz = np.issubdtype(x.dtype, np.integer)
    teiler = np.iinfo(x.dtype).max if ganz else 1.0
    x = x.astype(float) / teiler
    if x.ndim == 2:
        x = x.mean(0 if x.shape[0] <= 2 else 1)
    return np.nan_to_num(x.ravel(), posinf=0, neginf=0)


def _verdichter(x, sr, schwelle, verhaeltnis=2.5):
    """Ruhiger Kompressor fuer die Stimme (10 ms hoch, 160 ms zurueck)."""
    b = sr // 200
    k = math.ceil(len(x) / b)
    e = np.sqrt((np.pad(x, (0, k * b - len(x))).reshape(k, b) ** 2).mean(1)) + 1e-9
    g, h = 0.0, np.empty(k)
    for i, w in enumerate((20 * np.log10(e)).tolist()):
        soll = -max(0.0, w - schwelle) * (1 - 1 / verhaeltnis)
        g += (soll - g) * (.4 if soll < g else .03)
        h[i] = g
    return x * _db(np.interp(np.arange(len(x)), (np.arange(k) + .5) * b, h))


def _baue_stimme(n, stimme, sr, warnungen):
    teile = []
    for start, daten, rate in stimme or []:
        x = _wandle_rate(_mono(daten), rate, sr)
        if len(x) < sr // 100 or not np.any(x):
            warnungen.append(f"Stimme bei {start:.2f} s ist leer")
            continue
        x = _filter(x - x.mean(), sr, 75)
        pos = int(round(start * sr))
        if pos + len(x) > n:
            warnungen.append(f"Stimme bei {start:.2f} s ragt {(pos + len(x) - n) / sr:.2f} s ueber das Ende")
            x = x[:max(0, n - pos)]
            if len(x) < sr // 100:
                continue
        teile.append((pos, x, lautheit(x, sr)))
    bus = np.zeros(n)
    gueltig = [l for _, _, l in teile if math.isfinite(l)]
    if gueltig:
        mitte = float(np.median(gueltig))
        for pos, x, l in teile:
            # Zwei Drittel der Unterschiede ausgleichen: Leises darf leiser bleiben.
            l = l if math.isfinite(l) else mitte
            x = x * _db(STIMME_LUFS - mitte - np.clip((l - mitte) * .67, -8, 8))
            _addiere(bus, _blende(_verdichter(x, sr, STIMME_LUFS), sr, .005, .02), pos)
        ist = lautheit(bus, sr)
        if math.isfinite(ist):
            bus *= _db(STIMME_LUFS - ist)
    return bus


def _sprechkurve(stimme, sr):
    """0..1: wie stark andere Spuren ausweichen (beginnt vor dem Wort)."""
    n = len(stimme)
    b = sr // 100
    k = math.ceil(n / b)
    e = np.sqrt((np.pad(stimme, (0, k * b - n)).reshape(k, b) ** 2).mean(1))
    aktiv = (e > _db(STIMME_LUFS - 24)).astype(float)
    vor, nach = 18, 45                                          # 180 ms vorher, 450 ms Halten
    f = np.lib.stride_tricks.sliding_window_view(np.pad(aktiv, (nach, vor)), vor + nach + 1).max(1)
    glocke = np.hanning(43)[1:-1]
    f = np.convolve(np.pad(f, 20, mode="edge"), glocke / glocke.sum(), "valid")
    return np.interp(np.arange(n), (np.arange(k) + .5) * b, f)


def _stillekurve(n, sr, stillen, ab=-1.0):
    """1 = normal, 0 = Stille; nur Stillen, die nach `ab` beginnen."""
    g = np.ones(n)
    t = np.arange(n) / sr
    for start, laenge, tiefe in stillen:
        if start > ab:
            runter = np.clip((t - start) / .12, 0, 1)
            hoch = np.clip((t - start - laenge) / .35, 0, 1)
            w = runter * runter * (3 - 2 * runter) * (1 - hoch * hoch * (3 - 2 * hoch))
            g = np.minimum(g, 1 - tiefe * w)
    return g


def _verstumme(x, sr, g):
    """In der Stille bleibt nur ein dumpfer Rest, wie unter Wasser."""
    if g.min() >= 1:
        return x
    return x * g + _filter(x, sr, None, 350) * (1 - g) * .10


def _baue_spuren(dauer, stimme, geraeusche, musikplan, sr, warnungen):
    """Stimme, Geraeusche, Musik als fertige Einzelspuren vor der Endlautheit."""
    n = int(round(dauer * sr))
    sprache = _baue_stimme(n, stimme, sr, warnungen)
    weich = _sprechkurve(sprache, sr)

    ereignisse, stillen = [], []
    for start, name, laut, laenge in geraeusche or []:
        start, laut = max(0.0, float(start)), float(np.clip(laut, 0, 4))
        s = _name(name)
        if start >= dauer or laut == 0:
            continue
        if s == "stille":
            stillen.append((start, float(laenge or 1.2), min(1.0, laut)))
        elif s in GERAEUSCHE:
            ereignisse.append((start, s, laut, laenge))
        else:
            warnungen.append(f"unbekanntes Geraeusch: {name}")

    fx = np.zeros((2, n))
    for i, (start, name, laut, laenge) in enumerate(ereignisse):
        flaeche = GERAEUSCHE[name][2]
        if flaeche or laenge:
            laenge = min(laenge or dauer, dauer - start)
            if laenge < .05:
                continue
        x = geraeusch(name, laenge, sr, i)
        pos = int(round(start * sr))
        if x.shape[-1] > n - pos:
            x = _blende(x[:, :n - pos], sr, 0, .25)
        g = _stillekurve(n, sr, stillen, start)[pos:pos + x.shape[-1]]
        x = _verstumme(x, sr, g)
        x = x * _db(-(6 if flaeche else 2.5) * weich[pos:pos + x.shape[-1]])
        _addiere(fx, x, pos, laut)

    mus = np.zeros((2, n))
    plan = sorted((max(0.0, float(a)), min(float(b), dauer), str(s).strip().lower())
                  for a, b, s in musikplan or [])
    for i, (a, b, s) in enumerate(plan):
        if s not in _STUECKE:
            warnungen.append(f"unbekannte Stimmung: {s}")
            continue
        if b - a < .3:
            continue
        am_ende = b > dauer - 1.5
        spielzeit = max(b - a - 1.2, .6 * (b - a)) if am_ende else b - a   # Platz zum Ausklingen
        x = musik(s, spielzeit, sr, i)
        folge = i + 1 < len(plan) and plan[i + 1][0] < b + 1.5
        aus = 1.0 if folge else 3.0                             # Ausklang bis in die naechste Szene
        if am_ende:
            aus = min(1.5, (dauer - a) / 2)
            x = x[:, :int((dauer - a) * sr)]
        else:
            x = x[:, :int((b - a + aus) * sr)]
        x = _blende(x, sr, .002 if s != "leer" else .3, aus)
        _addiere(mus, x, int(round(a * sr)))
    if np.any(mus):
        mus = _verstumme(mus, sr, _stillekurve(n, sr, stillen))
        # Ausweichen: im Sprachbereich 300-4500 Hz staerker als darunter und darueber.
        m = _fftlaenge(n + sr // 10)
        f = np.maximum(np.fft.rfftfreq(m, 1 / sr), 1)
        band = 1 / (1 + (300 / f) ** 4) / (1 + (f / 4500) ** 4)
        mitte = np.fft.irfft(np.fft.rfft(mus, m) * band, m)[:, :n]
        mus = (mus - mitte) * _db(-8 * weich) + mitte * _db(-12 * weich)
    return np.stack([sprache, sprache]), fx, mus


def _schreibe(pfad, x, sr):
    rauschen = _rng("dither")
    y = x * 32767 + rauschen.random(x.shape) - rauschen.random(x.shape)
    y = np.clip(np.round(y), -32768, 32767).astype("<i2")
    with wave.open(str(pfad), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(y.T.tobytes())


def mische(dauer, stimme, geraeusche, musikplan, ziel_wav, sr=48000):
    """Schreibt die fertige Tonspur (Stereo, 16 Bit) und gibt Messwerte zurueck.

    Ergebnis: {"pfad", "dauer", "lufs", "dbtp", "begrenzung_db", "warnungen"}
    """
    if not dauer or dauer <= 0:
        raise ValueError("dauer muss groesser als 0 sein")
    sr, warnungen = int(sr), []
    x = sum(_baue_spuren(dauer, stimme, geraeusche, musikplan, sr, warnungen))
    x = _blende(x, sr, .003, .03)
    ist, tiefste = lautheit(x, sr), 0.0
    if math.isfinite(ist):
        spitzen = _ueberspitzen(x, sr)
        gain = ziel = ZIEL_LUFS - ist
        for _ in range(8):
            kurve = _begrenzer(spitzen, _db(gain), _db(GRENZE_DBTP), sr)
            y = x * _db(gain) * kurve
            fehler = ZIEL_LUFS - lautheit(y, sr)
            if abs(fehler) < .05 or gain + fehler > ziel + 6:   # nicht platt druecken
                break
            gain += fehler
        x = y
        tiefste = 20 * math.log10(kurve.min())
        rest = spitze_dbtp(x, sr) - GRENZE_DBTP
        if rest > 0:
            x = x * _db(-rest)
    endwert = lautheit(x, sr)
    if math.isfinite(endwert) and abs(endwert - ZIEL_LUFS) > .5:
        warnungen.append(f"Ziellautheit verfehlt: {endwert:.1f} LUFS")
    _schreibe(ziel_wav, x, sr)
    return {"pfad": str(ziel_wav), "dauer": x.shape[-1] / sr, "lufs": endwert,
            "dbtp": spitze_dbtp(x, sr), "begrenzung_db": tiefste, "warnungen": warnungen}
