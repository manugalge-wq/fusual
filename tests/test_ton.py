import re
import shutil
import subprocess
import wave

import numpy as np
import pytest

from bot.schnitt import ton

SR = 48000


def sprache(sek, sr=24000, laut=.3):
    """Attrappe: Ton mit Silbentakt im Sprachbereich."""
    t = np.arange(int(sek * sr)) / sr
    x = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((180, 540, 1100, 2300), 1))
    return (x * np.abs(np.sin(np.pi * 4 * t)) * laut).astype(np.float32)


def lies(pfad):
    with wave.open(str(pfad)) as w:
        assert w.getnchannels() == 2 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2).T / 32768, w.getframerate()


def test_mischung_haelt_pegel_und_laenge(tmp_path):
    ziel = tmp_path / "ton.wav"
    e = ton.mische(8, [(.5, sprache(2), 24000), (4, sprache(2, laut=.05), 24000)],
                   [(0, "Regen", 1, None), (3, "Tür", 1, None), (6.5, "treffer", 1.5, None)],
                   [(0, 4, "melancholisch"), (4, 8, "hoffnung")], ziel)
    x, sr = lies(ziel)
    assert sr == SR and x.shape[1] == 8 * SR and e["warnungen"] == []
    assert abs(e["lufs"] + 14) < .3 and e["dbtp"] < -1
    assert np.abs(x[:, [0, -1]]).max() < .001
    if shutil.which("ffmpeg"):
        t = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", ziel, "-af", "ebur128=peak=true", "-f", "null", "-"],
                           capture_output=True, text=True).stderr.split("Summary:")[1]
        assert abs(float(re.search(r"I:\s+(-?[\d.]+) LUFS", t)[1]) + 14) < .4
        assert float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", t)[1]) < -1


@pytest.mark.parametrize("name", ton.GERAEUSCHE)
def test_geraeusch_sauber(name):
    x = ton.geraeusch(name, 1.5)
    assert x.shape == (2, int(1.5 * SR)) or x.shape[1] < 1.5 * SR
    assert np.isfinite(x).all() and .005 < np.abs(x).max() < 1.5
    assert np.abs(x[:, [0, -1]]).max() < 1e-3                   # weiche Raender
    assert np.abs(x.mean(1)).max() < 1e-3                       # kein Gleichanteil
    mono = np.repeat(x.mean(0, keepdims=True), 2, 0)
    assert ton.lautheit(mono, SR) > ton.lautheit(x, SR) - 4     # Handy spielt oft Mono


@pytest.mark.parametrize("stimmung", ton.STIMMUNGEN)
@pytest.mark.parametrize("sek", (.5, 5))
def test_musik_jede_laenge(stimmung, sek):
    x = ton.musik(stimmung, sek)
    assert np.isfinite(x).all() and x.shape[1] >= sek * SR and .005 < np.abs(x).max() < 1.5


@pytest.mark.parametrize("stimmung", ton.STIMMUNGEN)
@pytest.mark.parametrize("sek", (8, 12, 14))
def test_musik_traegt_bis_zum_szenenende(stimmung, sek):
    x = ton.musik(stimmung, sek)
    schluss = ton.lautheit(x[:, int((sek - 1.5) * SR):sek * SR], SR)
    assert schluss > ton.lautheit(x[:, :sek * SR], SR) - 9
    n, schlag = ton._takte(sek, 104)
    assert abs(4 * n * schlag - sek) < .01


def test_klavier_gestimmt():
    for midi in (57, 69, 76):
        x = ton._klavier(midi, .5, 2.0, SR)
        s = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 19))
        f0 = ton._hz(midi)
        f = np.fft.rfftfreq(1 << 19, 1 / SR)
        nah = (f > f0 * .97) & (f < f0 * 1.03)
        assert abs(1200 * np.log2(f[nah][s[nah].argmax()] / f0)) < 5


def test_musik_weicht_der_stimme_aus():
    plan = [(0, 9, "hoffnung")]
    _, fx0, m0 = ton._baue_spuren(9, [], [(0, "regen", 1, None)], plan, SR, [])
    _, fx1, m1 = ton._baue_spuren(9, [(3, sprache(3), 24000)], [(0, "regen", 1, None)], plan, SR, [])
    a, b = int(3.1 * SR), int(5.9 * SR)
    assert ton.lautheit(m0[:, a:b], SR) - ton.lautheit(m1[:, a:b], SR) > 7
    assert ton.lautheit(fx0[:, a:b], SR) - ton.lautheit(fx1[:, a:b], SR) > 5
    assert np.allclose(m0[:, :2 * SR], m1[:, :2 * SR], atol=1e-6)


def test_stille_daempft_vorheriges_aber_nicht_neues():
    def pegel(extra):
        fx = ton._baue_spuren(4, [], [(0, "regen", 1, None), (1, "stille", 1, 2)] + extra, [], SR, [])[1]
        return ton.lautheit(fx[:, int(1.3 * SR):int(2.8 * SR)], SR), ton.lautheit(fx[:, :SR], SR)
    leise, vorher = pegel([])
    assert leise < vorher - 20
    assert pegel([(1.4, "herzschlag", 1, 1.4)])[0] > leise + 15


def test_stimme_behaelt_zeit_und_tonhoehe():
    t = np.arange(22050) / 22050
    x = (np.sin(2 * np.pi * 440 * t) * 20000).astype(np.int16)
    bus = ton._baue_stimme(3 * SR, [(1, x, 22050)], SR, [])
    ort = np.flatnonzero(np.abs(bus) > np.abs(bus).max() * .05)
    assert abs(ort[0] / SR - 1) < .01 and abs(ort[-1] / SR - 2) < .02
    s = np.abs(np.fft.rfft(bus[SR:2 * SR]))
    assert abs(s.argmax() - 440) <= 1


def test_lautheit_eichung():
    t = np.arange(5 * SR) / SR                                  # Normsignal: 997 Hz bei -20 dBFS stereo
    x = .1 * np.sin(2 * np.pi * 997 * t)
    assert abs(ton.lautheit(np.stack([x, x]), SR) + 20) < .1


def test_spitzen_zwischen_den_werten():
    x = np.sin(2 * np.pi * SR / 4 * np.arange(SR) / SR + np.pi / 4)   # Abtastwerte nur 0.707
    assert abs(ton.spitze_dbtp(x[None, 1000:-1000], SR)) < .6


def test_sonderfaelle(tmp_path):
    z = tmp_path / "a.wav"
    leer = ton.mische(1, [], [], [], z)
    assert leer["warnungen"] == [] and np.abs(lies(z)[0]).max() < 1e-3
    e = ton.mische(1.5, [(1, sprache(1), 24000), (0, np.zeros(0, np.float32), 24000)],
                   [(0, "ufo", 1, None), (9, "glas", 1, None)], [(0, 1, "disco")], z, sr=44100)
    assert len(e["warnungen"]) >= 4 and lies(z)[0].shape[1] == 66150
    with pytest.raises(ValueError):
        ton.mische(0, [], [], [], z)


def test_wiederholbar(tmp_path):
    for n in "ab":
        ton.mische(2, [], [(0, "regen", 1, None)], [(0, 2, "kampf")], tmp_path / n)
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
