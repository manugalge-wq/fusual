import time

import cv2
import numpy as np
import pytest

from bot.schnitt.look import B, H, STIMMUNGEN, Look, angleichen, statistik

LUMA = np.array([0.114, 0.587, 0.299])


@pytest.fixture(scope="module")
def szene():
    """Gezeichnete Testszene: Verlauf, Lampe, Figur mit Linien, leichtes Rauschen."""
    y = np.linspace(40, 95, H, dtype=np.float32)[:, None, None]
    b = np.broadcast_to(y * np.array([1.2, 1.0, 0.9], np.float32), (H, B, 3)).astype(np.uint8).copy()
    cv2.circle(b, (300, 300), 50, (245, 250, 255), -1)
    cv2.rectangle(b, (350, 900), (750, 1600), (170, 100, 50), -1)
    cv2.rectangle(b, (350, 900), (750, 1600), (15, 15, 15), 6)
    cv2.circle(b, (550, 760), 140, (50, 110, 200), -1)
    cv2.circle(b, (550, 760), 140, (15, 15, 15), 6)
    rauschen = np.random.default_rng(1).integers(-3, 4, b.shape)
    return (b + rauschen).clip(0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def looks():
    return {s: Look(s, 1) for s in STIMMUNGEN}


def test_format_und_eingabe_unveraendert(szene, looks):
    vorher = szene.copy()
    for look in looks.values():
        aus = look.frame(szene, 0.5)
        assert aus.shape == (H, B, 3) and aus.dtype == np.uint8
    assert np.array_equal(szene, vorher)


def test_falsche_eingaben(szene, looks):
    with pytest.raises(ValueError):
        Look("disco")
    with pytest.raises(ValueError):
        looks["kampf"].frame(szene[:100], 0)
    with pytest.raises(ValueError):
        looks["kampf"].frame(szene.astype(np.float32), 0)


def test_wiederholbar_und_reihenfolge_egal(szene, looks):
    a = looks["strasse"].frame(szene, 0.7)
    looks["strasse"].frame(255 - szene, 0.1)
    assert np.array_equal(a, looks["strasse"].frame(szene, 0.7))
    assert np.array_equal(a, Look("strasse", 1).frame(szene, 0.7))
    assert not np.array_equal(a, Look("strasse", 2).frame(szene, 0.7))


@pytest.mark.parametrize("stimmung", STIMMUNGEN)
def test_standbild_flackert_nicht(szene, looks, stimmung):
    bilder = [cv2.resize(looks[stimmung].frame(szene, k / 12), (27, 48), interpolation=cv2.INTER_AREA).astype(float)
              for k in range(5)]
    assert np.ptp([b.mean() for b in bilder]) < 0.1            # ganzes Bild
    assert np.ptp(bilder, axis=0).max() < 1.5                  # jedes 40-Pixel-Feld


def test_kleine_helligkeitsaenderung_wird_nicht_verstaerkt(szene, looks):
    heller = cv2.add(szene, (2, 2, 2, 0))
    for look in looks.values():
        assert abs(look.frame(heller, 0).mean() - look.frame(szene, 0).mean()) < 3.2


def test_stimmungen_haben_ihre_farbe(szene, looks):
    m = {s: k.frame(szene, 0).reshape(-1, 3).mean(0) for s, k in looks.items()}
    waerme = {s: v[2] - v[0] for s, v in m.items()}
    assert min(waerme["hoffnung"], waerme["training"]) > waerme["kampf"] > max(waerme["zuhause"], waerme["strasse"])
    assert m["hoffnung"] @ LUMA > m["strasse"] @ LUMA
    # über Blau UND Orange messen: eine warme Tönung macht Blau allein schon blasser
    satt = {}
    for s, k in looks.items():
        aus = k.frame(szene, 0)
        satt[s] = statistik(aus[1000:1500, 450:650]).satt + statistik(aus[720:800, 500:600]).satt
    assert satt["zuhause"] == min(satt.values())


def test_pulli_bleibt_blau_und_fell_orange(szene, looks):
    for s, look in looks.items():
        aus = look.frame(szene, 0)
        b, g, r = aus[1000:1500, 450:650].reshape(-1, 3).mean(0)
        assert b > r + 25 and b > g + 10, s
        b, g, r = aus[720:800, 500:600].reshape(-1, 3).mean(0)
        assert r > g > b and r > b + 40, s


def test_linien_bleiben_flaechen_werden_ruhiger(szene, looks):
    look = looks["arbeit"]
    glatt = look._glaetten(szene)
    assert glatt[1000:1500, 450:650].std((0, 1)).mean() < 0.6 * szene[1000:1500, 450:650].std((0, 1)).mean()
    for aus in (k.frame(szene, 0) for k in looks.values()):
        linie = aus[1100:1400, 349:352].mean()
        assert aus[1100:1400, 380:400].mean() - linie > 60


def test_schein_nur_um_lampen(szene, looks):
    s = looks["strasse"]._licht(szene)
    assert s[300, 370].max() > 5 and s[1700, 900].max() == 0
    assert looks["strasse"]._licht(np.full_like(szene, 250)).max() == 0


def test_angleichen_naehert_an(szene):
    fremd = ((szene / 255.0) ** 0.75 * 255 * [0.9, 1, 1.08]).clip(0, 255).astype(np.uint8)
    r, vor, nach = statistik(szene), statistik(fremd), statistik(angleichen(fremd, statistik(szene)))
    assert abs(nach.hell - r.hell) < 0.5 * abs(vor.hell - r.hell)
    assert np.abs(np.subtract(nach.stich, r.stich)).max() < 0.7 * np.abs(np.subtract(vor.stich, r.stich)).max()


def test_angleichen_gleiche_statistik_aendert_nichts(szene):
    s = statistik([szene, szene])
    assert np.abs(angleichen(szene, s, s).astype(int) - szene).max() <= 1


def test_angleichen_begrenzt_und_ohne_absturz(szene):
    schwarz, weiss = np.zeros_like(szene), np.full_like(szene, 255)
    for a in (schwarz, weiss, szene):
        for r in (schwarz, weiss, szene):
            aus = angleichen(a, statistik(r))
            assert aus.dtype == np.uint8 and aus.shape == a.shape
    assert angleichen(szene, statistik(weiss)).mean() < 160      # Nacht wird nicht zu Tag
    with pytest.raises(ValueError):
        statistik([])


def test_tempo(szene, looks):
    s, zeiten = statistik(szene), []
    for k in range(12):
        a = time.perf_counter()
        looks["kampf"].frame(angleichen(szene, s, s), k / 30)
        zeiten.append(time.perf_counter() - a)
    assert min(zeiten) < 0.060     # bestes Bild, weil andere Prozesse die Kerne mitbenutzen
