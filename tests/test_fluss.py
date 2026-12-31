import subprocess

import cv2
import numpy as np
import pytest

from bot.schnitt import fluss


@pytest.fixture(scope="module")
def rife():
    pytest.importorskip("ncnn")
    try:
        fluss._modell("param"), fluss._modell("bin")
    except OSError as e:
        pytest.skip(f"RIFE-Modell nicht ladbar: {e}")


def clip(pfad, bilder, rate=16):
    h, b = bilder[0].shape[:2]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{b}x{h}", "-r", str(rate), "-i", "-",
                    "-crf", "8", "-pix_fmt", "yuv420p", str(pfad)], input=b"".join(x.tobytes() for x in bilder), check=True)
    return pfad


def grund(h=208, b=116):
    z = np.random.default_rng(1).integers(40, 160, (h // 13, b // 13, 3), np.uint8)
    return cv2.resize(z, (b, h), interpolation=cv2.INTER_CUBIC)


def ball(x):
    return cv2.circle(grund(), (int(x), 100), 14, (30, 30, 230), -1, cv2.LINE_AA)


def lies(pfad):
    film, liste = cv2.VideoCapture(str(pfad)), []
    while True:
        da, bild = film.read()
        if not da:
            return film.get(cv2.CAP_PROP_FPS), liste
        liste.append(bild)


def mitte(bild):
    b = bild.astype(int)
    return np.argwhere((b[..., 2] > 180) & (b[..., 1] < 90))[:, 1].mean() * 116 / 1080


def test_format_laenge_und_gleichmaessige_bewegung(tmp_path, rife):
    bericht = {}
    laenge = fluss.fluessig(clip(tmp_path / "a.mp4", [ball(30 + 6 * k) for k in range(5)]), tmp_path / "b.mp4", bericht=bericht)
    rate, bilder = lies(tmp_path / "b.mp4")
    assert laenge == pytest.approx(5 / 16) and rate == 48 and len(bilder) == 15
    assert bilder[0].shape == (1920, 1080, 3)
    assert bericht["gehalten"] == []
    weg = np.array([mitte(x) for x in bilder[:13]])
    assert np.allclose(np.diff(weg), 2, atol=1.0)          # 6 Punkte je Original, also 2 je Ausgabebild


def test_harter_schnitt_wird_nicht_ueberblendet(tmp_path, rife):
    hell = 255 - grund()[::-1]
    bericht = {}
    fluss.fluessig(clip(tmp_path / "a.mp4", [ball(40), ball(40), hell, hell]), tmp_path / "b.mp4", bericht=bericht)
    _, bilder = lies(tmp_path / "b.mp4")
    assert bericht["gehalten"] == [1]
    for x in bilder:
        abstand = [np.abs(x.astype(int) - bilder[k]).mean() for k in (0, -1)]
        assert min(abstand) < 4


def test_standbild_flimmert_nicht_und_spart_rechenzeit(tmp_path, rife):
    z, bericht = np.random.default_rng(2), {}
    rausch = [np.clip(ball(50) + z.normal(0, 1.5, (208, 116, 3)), 0, 255).astype(np.uint8) for _ in range(6)]
    fluss.fluessig(clip(tmp_path / "a.mp4", rausch), tmp_path / "b.mp4", bericht=bericht)
    _, bilder = lies(tmp_path / "b.mp4")
    assert bericht["vergroessert"] < 0.35
    assert np.abs(bilder[0].astype(int) - bilder[-1]).mean() < 1.5


def test_rechtecke_decken_genau_die_kacheln():
    neu = np.random.default_rng(3).random((16, 9)) > 0.5
    deckung = np.zeros_like(neu, int)
    for y0, y1, x0, x1 in fluss._rechtecke(neu):
        deckung[y0:y1, x0:x1] += 1
    assert (deckung == neu).all()


def test_falsche_pruefsumme_wird_abgelehnt(tmp_path, monkeypatch):
    quelle = tmp_path / "x.param"
    quelle.write_bytes(b"kaputt")
    monkeypatch.setattr(fluss, "RIFE_URL", (tmp_path / "x.").as_uri())
    monkeypatch.setattr(fluss.bild3d, "MODELLE", tmp_path / "m")
    with pytest.raises(RuntimeError, match="Prüfsumme"):
        fluss._modell("param")
    assert not list((tmp_path / "m").iterdir())


def test_unlesbarer_clip(tmp_path):
    with pytest.raises(RuntimeError, match="nicht lesbar"):
        fluss.fluessig(tmp_path / "fehlt.mp4", tmp_path / "b.mp4")
