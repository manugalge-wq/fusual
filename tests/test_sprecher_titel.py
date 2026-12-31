import re
import shutil
import subprocess

import numpy as np
import pytest

from bot.schnitt import sprecher, titel

SR = 22050
braucht_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg fehlt")


def _ton(sekunden, sr=SR):
    t = np.arange(int(sekunden * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)


def _gruppe(text, start=0.0, dauer=0.3):
    return [(w, start + i * dauer, start + (i + 1) * dauer) for i, w in enumerate(text.split())]


def test_saetze():
    assert sprecher.saetze("Er fiel hin. Er stand auf!  Und dann?") == ["Er fiel hin.", "Er stand auf!", "Und dann?"]
    assert sprecher.saetze("Am 3. Mai kam Dr. Wolf. Ende") == ["Am 3. Mai kam Dr. Wolf.", "Ende"]
    assert sprecher.saetze(" … ") == []


def test_wortzeiten_folgen_der_erkennung():
    ton = np.concatenate([_ton(0.5), np.zeros(int(SR * .1), np.float32), _ton(0.9)])
    wz = sprecher._wortzeiten(["Hallo", "Boxhalle."], ton, SR, [("▁Ha", 0.0), ("llo", 0.2), ("▁Bock", 0.66), ("shalle", 0.95)])
    assert [w for w, _, _ in wz] == ["Hallo", "Boxhalle."]
    assert wz[0][1] == 0 and abs(wz[1][1] - 0.55) < 0.08 and wz[1][2] == pytest.approx(1.5, abs=0.02)


@braucht_ffmpeg
def test_erzaehle_ohne_modelle(monkeypatch):
    gesprochen = []

    def sprich(text, tempo):
        gesprochen.append((text, tempo))
        return np.pad(_ton(0.2 * len(text.split()) / tempo), 3000), SR
    monkeypatch.setattr(sprecher, "_stimme", lambda name: sprich)
    monkeypatch.setattr(sprecher, "_ohr", lambda: None)
    text = "Er fiel hin. Er stand *wieder* auf."
    ton, sr, zeiten = sprecher.erzaehle(text, "traurig")
    assert ton.dtype == np.float32 and ton.ndim == 1 and sr == 48000 and 0.1 < np.abs(ton).max() < 0.9
    assert [w for w, _, _ in zeiten] == text.replace("*", "").split()
    assert all(a < b for _, a, b in zeiten) and all(x[2] <= y[1] + 0.002 for x, y in zip(zeiten, zeiten[1:]))
    assert zeiten[-1][2] <= len(ton) / sr
    assert zeiten[3][1] - zeiten[2][2] > 0.6                       # traurig: lange Pause zwischen den Sätzen
    assert gesprochen[0][0] == "Er fiel hin." and gesprochen[1][1] < gesprochen[0][1]
    assert len(sprecher.erzaehle(text, "action")[0]) < len(ton)
    with pytest.raises(ValueError):
        sprecher.erzaehle("  ")


def test_neuer_versuch_bei_verschlucktem_wort():
    zaehler = []

    def sprich(text, tempo):
        zaehler.append(1)
        return _ton(1), SR
    ohr = lambda ton, sr: [("Er", .2), (" kam", .5)] + ([(" wieder", .8)] if len(zaehler) > 1 else [])
    sprecher._aufnahme(sprich, ohr, "Er kam wieder", 1.0)
    assert len(zaehler) == 2


def test_gruppen():
    alle = _gruppe("Seine Mutter lag seit Monaten im Krankenhaus. Und jeden Abend saß er an ihrem Bett.")
    gruppen = titel.gruppiere(alle)
    assert [w for g in gruppen for w in g] == alle
    assert max(map(len, gruppen)) <= 4
    assert gruppen[1][-1][0] == "Krankenhaus." and gruppen[0][-1][0] == "lag"


def test_keine_zeile_ueber_den_rand(tmp_path):
    texte = ["Übungsleiterinnenvereinigung überstieg Größenverhältnisse", "Donaudampfschifffahrtsgesellschaftskapitänsmütze", "WWWWWWWW MMMMMMMM WWWWWWWW"]
    ziel = titel.titel([_gruppe(t, i * 3) for i, t in enumerate(texte)], tmp_path / "a.ass", karte=("Ein wirklich sehr langer Titel im Ring", 9, 12, "Unterzeile"))
    zeilen = [z for z in ziel.read_text(encoding="utf-8").splitlines() if z.startswith("Dialogue") and r"\p1" not in z]
    assert len(zeilen) > 6
    for z in zeilen:
        groesse = int(re.findall(r"\\fs(\d+)", z)[0])
        text = re.sub(r"\{.*?\}", "", z.split(",", 4)[4])
        assert titel.textbreite(text, groesse) <= titel.BREITE
        x, y = map(int, re.search(r"\\(?:pos|move)\((\d+),(\d+)", z).groups())
        assert x == 540 and titel.OBEN <= y <= titel.UNTEN + 12


def test_gruppen_ueberlappen_nicht_und_text_ist_sicher(tmp_path):
    ziel = titel.titel([[("{\\b1}Er", 0.0, 0.1)], [("\\N", 0.2, 0.3)], [("kam.", 0.3, 0.6)], []], tmp_path / "a.ass")
    zeilen = [z.split(",", 4) for z in ziel.read_text(encoding="utf-8").splitlines() if z.startswith("Dialogue")]
    assert [re.sub(r"\{.*?\}", "", z[4]) for z in zeilen] == ["b1 Er", "N", "kam."]
    assert all(a[2] <= b[1] for a, b in zip(zeilen, zeilen[1:]))


@braucht_ffmpeg
def test_gerendert_mit_eigener_schrift(tmp_path):
    ordner = tmp_path / "a, b's: [1]"                             # heikler Pfad
    ordner.mkdir()
    ass = titel.titel([_gruppe("Größenverhältnisse überall", 0, 0.5)], ordner / "t.ass")
    p = subprocess.run(["ffmpeg", "-loglevel", "info", "-f", "lavfi", "-i", "color=0x808080:s=1080x1920:r=10:d=1", "-ss", "0.7", "-vf",
                        titel.ass_filter(ass), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
    assert "Poppins-ExtraBold" in p.stderr.decode(), p.stderr.decode()[-500:]
    bild = np.frombuffer(p.stdout, np.uint8).reshape(1920, 1080).astype(int)
    y, x = np.nonzero(np.abs(bild - bild[0, 0]) > 40)
    rand = titel.RAND - titel.KONTUR - 6
    assert len(x) and x.min() >= rand and x.max() <= 1080 - rand and y.max() <= titel.UNTEN and y.min() >= titel.OBEN


def test_s_laute_werden_leiser_vokale_nicht():
    t = np.arange(48000) / 48000
    vokal, zisch = 0.2 * np.sin(2 * np.pi * 200 * t), 0.2 * np.sin(2 * np.pi * 7000 * t)
    aus = sprecher._zisch(np.concatenate([vokal, zisch]))
    assert np.abs(aus[5000:43000]).max() == pytest.approx(0.2, abs=0.01)
    assert np.abs(aus[53000:91000]).max() < 0.08
