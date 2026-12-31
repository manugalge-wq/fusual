import json
import subprocess
import warnings

import cv2
import numpy as np
import pytest

from bot.schnitt import montage as m


def schreibe(ziel, bilder, fps):
    h, b = bilder[0].shape[:2]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{b}x{h}", "-r", str(fps), "-i", "-",
                    "-vf", "scale=flags=accurate_rnd+full_chroma_int", "-pix_fmt", "yuv420p", "-crf", "12", *(["-c:v", "libx264"] if ziel.suffix == ".mp4" else []), str(ziel)],
                   input=b"".join(x.tobytes() for x in bilder), check=True)
    return ziel


def grau(tmp, name, n, fps, b=96, h=160, ab=40, schritt=4):
    """Jedes Bild hat einen eigenen Grauwert: Daran ist das Quellbild im Ergebnis erkennbar."""
    return schreibe(tmp / name, [np.full((h, b, 3), ab + schritt * i, np.uint8) for i in range(n)], fps)


def lies(datei):
    film, bilder = cv2.VideoCapture(str(datei)), []
    while (x := film.read())[0]:
        bilder.append(cv2.resize(x[1], (108, 192), interpolation=cv2.INTER_AREA))
    return bilder


def werte(datei):
    return np.array([x.mean() for x in lies(datei)])


def clip(datei, start=0, dauer=0.5, uebergang="hart", tempo=1.0, ruck=False, **mehr):
    return {"datei": datei, "start": start, "dauer": dauer, "uebergang": uebergang, "tempo": tempo, "ruck": ruck, **mehr}


def szene(n, still=0, b=240, h=416):
    """Ein gemusterter Kasten wandert vor gemustertem Grund; die ersten Bilder steht er still."""
    zufall = np.random.default_rng(1)
    grund = cv2.resize(zufall.integers(60, 120, (52, 30, 3), np.uint8), (b, h), interpolation=cv2.INTER_NEAREST)
    kasten = cv2.resize(zufall.integers(0, 255, (12, 10, 3), np.uint8), (100, 120), interpolation=cv2.INTER_NEAREST)
    bilder = []
    for i in range(n):
        x = 10 + 2 * max(0, i - still)
        bild = grund.copy()
        bild[150:270, x:x + 100] = kasten
        bilder.append(bild)
    return bilder


def test_laenge_format_und_alle_uebergaenge(tmp_path):
    quellen = [grau(tmp_path, "a.mp4", 20, 16), grau(tmp_path, "b.mp4", 40, 60, 320, 180), grau(tmp_path, "c.webm", 20, 25, 150, 150),
               grau(tmp_path, "d.mp4", 30, "30000/1001", 200, 300)]
    clips = [clip(quellen[i % 4], 0.05, 0.31, art, ruck=i % 2 == 0) for i, art in enumerate(m.UEBERGAENGE)]
    zeiten = m.montiere(clips, tmp_path / "z.mp4")
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(tmp_path / "z.mp4")],
                                     capture_output=True, text=True).stdout)["streams"]
    assert len(info) == 1 and (info[0]["width"], info[0]["height"], info[0]["r_frame_rate"]) == (1080, 1920, "24/1")
    assert int(info[0]["nb_read_frames"]) == round(6 * 0.31 * 24)
    assert float(info[0]["duration"]) == pytest.approx(sum(d for _, d in zeiten), abs=1e-3)
    for i, (s, d) in enumerate(zeiten):   # Abweichung summiert sich nicht auf
        assert abs(s - i * 0.31) <= 0.5 / 24 + 1e-9
        assert i == 0 or s == pytest.approx(sum(zeiten[i - 1]))
    assert [(z["start"], z["dauer"]) for z in m.zeitplan(clips)] == zeiten
    assert not list(tmp_path.glob("*.teil.mp4"))


@pytest.mark.parametrize("fps", [16, 24, 60])
def test_richtiges_quellbild_und_schnitt_am_richtigen_bild(tmp_path, fps):
    a, b = grau(tmp_path, "a.mp4", 40, fps, schritt=3), grau(tmp_path, "b.mp4", 10, 24, ab=220, schritt=0)
    erstes = 10
    m.montiere([clip(a, erstes / fps, 0.25), clip(b, 0, 0.25)], tmp_path / "z.mp4")
    w = werte(tmp_path / "z.mp4")
    assert np.allclose(w[:6], [40 + 3 * (erstes + k * fps / 24) for k in range(6)], atol=2.6)
    assert np.allclose(w[6:], 220, atol=2)


def test_tempo_und_rampe(tmp_path):
    a = grau(tmp_path, "a.mp4", 48, 24)
    m.montiere([clip(a, 0, 0.5, tempo=2.0), clip(a, 0, 0.5, tempo=[(0, 0.5), (1, 3)])], tmp_path / "z.mp4")
    d = np.diff(werte(tmp_path / "z.mp4"))
    assert np.allclose(d[:11], 8, atol=2.1)
    assert d[12:15].mean() < 4 < 8 < d[-3:].mean()


def test_treffer_friert_ein_und_zeitplan_nennt_ihn(tmp_path):
    a = grau(tmp_path, "a.mp4", 48, 24)
    c = [clip(a, 0, 0.3), clip(a, 0, 1.2, treffer=0.5, einfrieren=0.25)]
    m.montiere(c, tmp_path / "z.mp4")
    k = round(m.zeitplan(c)[1]["treffer"] * 24)
    w = werte(tmp_path / "z.mp4")
    assert len(w) == 36 and np.allclose(w[k:k + 6], 40 + 4 * 12, atol=1.5)
    assert w[k - 1] < w[k] + 0.5 and w[k + 8] > w[k] + 3


def test_ruck_bewegt_das_bild_ohne_schwarze_raender(tmp_path):
    a = schreibe(tmp_path / "a.mp4", szene(1) * 24, 24)
    m.montiere([clip(a, 0, 1), clip(a, 0, 1, ruck=True)], tmp_path / "z.mp4")
    x = lies(tmp_path / "z.mp4")
    weg = [cv2.absdiff(x[0], y).mean() for y in x]
    assert max(weg[:24]) < 1 and max(weg[24:28]) > 5 and weg[-1] < 1
    assert min(y[[0, -1]].min() for y in x[24:]) > 40


def test_blende_mischt_und_schwarz_wird_schwarz(tmp_path):
    a, b = grau(tmp_path, "a.mp4", 48, 24, ab=60, schritt=0), grau(tmp_path, "b.mp4", 48, 24, ab=200, schritt=0)
    m.montiere([clip(a, 0, 1), clip(b, 0, 1, "blende"), clip(a, 0, 1, "schwarz"), clip(b, 0, 1, "weissblitz")], tmp_path / "z.mp4")
    w = werte(tmp_path / "z.mp4")
    assert np.allclose(w[:24], 60, atol=2) and (np.diff(w[23:37]) > 0).all() and np.allclose(w[36:39], 200, atol=2)
    assert w[46:50].min() < 3 and w[72] > 250 and w[80] == pytest.approx(200, abs=2)


def test_passend_legt_umrisse_uebereinander(tmp_path):
    def kreis(x, y, r):
        bild = np.full((1920, 1080, 3), 40, np.uint8)
        cv2.circle(bild, (x, y), r, (90, 200, 250), -1)
        cv2.rectangle(bild, (x - r // 2, y + r), (x + r // 2, y + 2 * r), (200, 90, 40), -1)
        return bild
    alt, neu = kreis(500, 800, 240), kreis(560, 850, 200)
    lage = m._anpassen(alt, neu)
    assert lage[2] > 1
    assert cv2.absdiff(alt, m._ausschnitt(neu, lage, 1)).mean() < 0.5 * cv2.absdiff(alt, neu).mean()
    assert m._anpassen(alt, np.zeros_like(alt)) == (0, 0, 1)
    assert m._ausschnitt(neu, lage, 0) is neu


def test_zu_kurzes_material_haelt_die_laenge_und_warnt(tmp_path):
    a = grau(tmp_path, "a.mp4", 12, 24)
    with pytest.warns(UserWarning, match="Standbild"):
        assert m.montiere([clip(a, 0, 1.5)], tmp_path / "z.mp4") == [(0, 1.5)]
    assert len(lies(tmp_path / "z.mp4")) == 36
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.zeitplan([clip(a, 0, 0.5), clip(a, 0, 0.4, "hart")])


def test_falsche_angaben(tmp_path):
    a = grau(tmp_path, "a.mp4", 12, 24)
    for c in ([], [clip(a, 5)], [clip(a, dauer=0)], [clip(a, uebergang="stern")], [clip(a, tempo=0)], [clip(tmp_path / "fehlt.mp4")],
              [clip(a, 0.3, treffer=0.1)]):
        with pytest.raises(ValueError):
            m.montiere(c, tmp_path / "z.mp4")
    assert not (tmp_path / "z.mp4").exists()


def test_bestes_stueck_meidet_traegen_anfang(tmp_path):
    a = schreibe(tmp_path / "a.mp4", szene(48, still=16), 16)
    s, e = m.bestes_stueck(a, 1.5)
    assert e - s == pytest.approx(1.5) and s >= 0.8 and e <= 3.0


def test_bestes_stueck_meidet_verwischte_und_zerfallende_bilder(tmp_path):
    unscharf, zerfall = szene(48), szene(48)
    zufall = np.random.default_rng(2)
    for i in range(26, 34):
        x = 10 + 2 * i
        unscharf[i][140:280] = cv2.GaussianBlur(unscharf[i][140:280], (0, 0), 6)
        zerfall[i][150:270, x:x + 100] = cv2.resize(zufall.integers(0, 255, (12, 10, 3), np.uint8), (100, 120))
    for name, bilder in (("u.mp4", unscharf), ("z.mp4", zerfall)):
        s, e = m.bestes_stueck(schreibe(tmp_path / name, bilder, 16), 1.2)
        assert e <= 26.5 / 16 or s >= 33.5 / 16, (name, s, e)


def test_bestes_stueck_ruhige_szene_und_kurzer_clip(tmp_path):
    a = schreibe(tmp_path / "a.mp4", szene(1) * 32, 16)
    s, e = m.bestes_stueck(a, 1)
    assert 0 <= s and e <= 2 and e - s == pytest.approx(1)
    assert m.bestes_stueck(a, 9) == (0, 2)


def test_zwischenbilder_nur_bei_klarer_bewegung(tmp_path):
    a, b = (cv2.resize(x, (m.B, m.H), interpolation=cv2.INTER_NEAREST) for x in szene(3)[1:])
    mitte = m._Zwischen().bild(0, a, b, 0.5)
    assert mitte is not a and mitte is not b
    weit = a.copy()
    cv2.circle(weit, (850, 1500), 110, (30, 30, 255), -1)   # taucht aus dem Nichts auf: darf nicht halb durchsichtig werden
    assert m._Zwischen().bild(0, a, weit, 0.4) is a
