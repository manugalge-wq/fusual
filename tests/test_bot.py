import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import pytest
import yaml

from bot import __main__ as haupt
from bot import bild3d, buffer, film, ki, story, strategie

CFG = yaml.safe_load((Path(__file__).parent.parent / "config.yaml").read_text("utf-8"))
JETZT = datetime(2027, 1, 10, 2, 0, tzinfo=timezone.utc)


def mach(n, status="test", tage=3, folgen=1):
    return {"id": str(n), "titel": f"S{n}", "idee": "x", "chance": 80, "status": status, "figuren": {},
            "folgen": [{"titel": "t", "zusammenfassung": "z", "geplant": (JETZT - timedelta(days=tage)).isoformat(),
                        "posts": {"tiktok": f"{n}-{k}"}, "aufrufe": {}, "punkte": None} for k in range(folgen)]}


def test_virale_weiter_rest_papierkorb():
    s = [mach(n) for n in range(7)]
    strategie.bewerte(s, {f"{n}-0": 200 for n in range(6)} | {"6-0": 5000}, CFG, JETZT)
    assert [x["status"] for x in s] == ["papierkorb"] * 6 + ["serie"]
    assert strategie.serien_heute(s, CFG) == [s[6]]


@pytest.mark.parametrize("anzahl,tage,wert", [(3, 3, 100), (8, 1, 100), (8, 3, None), (8, 3, 0)])
def test_ohne_genug_daten_keine_entscheidung(anzahl, tage, wert):
    s = [mach(n, tage=tage) for n in range(anzahl)]
    strategie.bewerte(s, {f"{n}-0": wert for n in range(anzahl)}, CFG, JETZT)
    assert {x["status"] for x in s} == {"test"}


def test_serie_endet_nach_zwei_schwachen_folgen():
    s = [mach(n) for n in range(6)] + [mach(9, "serie", folgen=2)]
    strategie.bewerte(s, {f"{n}-0": 1000 for n in range(6)} | {"9-0": 10, "9-1": 10}, CFG, JETZT)
    assert s[-1]["status"] == "papierkorb"


def test_termine():
    z = haupt.termine(CFG, JETZT, 5)
    assert z[0] == datetime(2027, 1, 10, 6, 30, tzinfo=timezone.utc)
    spaet = JETZT.replace(hour=21)
    z = haupt.termine(CFG, spaet, 3)
    assert len(set(z)) == 3 and min(z) > spaet


def test_json_aus():
    assert ki._json_aus('```json\n{"a": 1}\n```') == {"a": 1}
    assert ki._json_aus('Hier: {"a": [1]} fertig') == {"a": [1]}


DREHBUCH = {"titel": "Der Hund am Bahnhof", "beschreibung": "Was hättest du getan?", "hashtags": ["geschichte", "#hund"],
            "figuren": {"Bruno": "small brown dog"}, "zusammenfassung": "Bruno findet heim.",
            "szenen": [{"text": "Jeden Abend wartete Bruno allein am Bahnhof, und niemand wusste, warum er dort saß.",
                        "bild": "Bruno waits", "stimmung": "action"}] * 7}


def test_ganzer_tageslauf(monkeypatch, tmp_path):
    """Alles echt außer den Internetdiensten: Stimme, Schnitt, Ablauf, Speichern."""
    def frage(cfg, prompt, pruefen=lambda d: d, **_):
        if '"ideen"' in prompt:
            return pruefen({"ideen": [{"titel": f"I{n}", "idee": "x", "chance": 90 - 8 * n} for n in range(12)]})
        return pruefen({"regelverstoss": False, "gut": True} if "Prüfe" in prompt else json.loads(json.dumps(DREHBUCH)))

    def bild(cfg, prompt, ziel, referenz=None, **_):
        assert "small brown dog" in prompt
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=1024x1024", "-frames:v", "1", ziel], check=True)
    monkeypatch.setattr(ki, "frage", frage)
    monkeypatch.setattr(ki, "bild", bild)
    monkeypatch.setattr(haupt, "STAND", tmp_path / "state" / "s.json")
    monkeypatch.setattr(haupt, "AUSGABE", tmp_path / "aus")
    # Tempo: weniger Bilder pro Sekunde und einfache statt KI-Vergrößerung
    monkeypatch.setattr(film, "FPS", 6)
    monkeypatch.setattr(bild3d, "vierfach", lambda b: cv2.resize(b, None, fx=2, fy=2))
    laengen = []

    def hochladen(datei):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,duration", "-of", "json", datei],
                           capture_output=True, text=True, check=True)
        v, a = json.loads(r.stdout)["streams"]
        assert (v["codec_name"], v["width"], v["height"], a["codec_name"]) == ("h264", 1080, 1920, "aac")
        assert abs(float(v["duration"]) - float(a["duration"])) < 0.3
        laengen.append(float(v["duration"]))
        return "https://example.com/v.mp4"
    monkeypatch.setattr(haupt.ablage, "hochladen", hochladen)
    monkeypatch.setattr(haupt.ablage, "aufraeumen", lambda *_: None)
    monkeypatch.setattr(buffer, "asset", lambda url, org: {"video": {"url": url}})
    monkeypatch.setattr(buffer, "kanaele", lambda p: ("org", {x: x for x in p}))
    monkeypatch.setattr(buffer, "aufrufe", lambda *_: {})
    monkeypatch.setattr(buffer, "fehlgeschlagen", lambda *_: {})
    posts = []

    def plane(p, kanal, asset, titel, text, wann):
        if p == "youtube":
            raise buffer.BufferFehler("Testfehler")
        posts.append((p, wann))
        return f"id{len(posts)}"
    monkeypatch.setattr(buffer, "plane", plane)
    probleme = haupt.tageslauf()
    assert len(probleme) == 3 and all("youtube" in p for p in probleme)
    assert len(posts) == 6 and all(15 < x < 70 for x in laengen)
    assert len(haupt.laden()["stories"]) == 3
    assert haupt.tageslauf() == [] and len(posts) == 6   # zweiter Lauf postet nichts doppelt


def test_buffer_anfrage(monkeypatch):
    monkeypatch.setenv("BUFFER_API_KEY", "x")
    gesendet = []

    class R:
        status_code, ok = 200, True
        def json(self): return {"data": {"createPost": {"__typename": "InvalidInputError", "message": "nein"}}}
    monkeypatch.setattr(buffer.requests, "post", lambda *a, **k: gesendet.append(k["json"]) or R())
    with pytest.raises(buffer.BufferFehler, match="nein"):
        buffer.plane("tiktok", "k", {"video": {"url": "u"}}, "t", "x", JETZT)
    assert len(gesendet) == 1
    assert gesendet[0]["variables"]["i"]["metadata"] == {"tiktok": {"isAiGenerated": True}}


def test_schluessel_saeubern(monkeypatch):
    for n in ("GEMINI_API_KEY", "BUFFER_API_KEY", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.setenv(n, "")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a1" * 16 + "\n")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", " geheim\n")
    haupt.schluessel_saeubern()
    assert haupt.os.environ["CLOUDFLARE_API_TOKEN"] == "geheim"
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "curl geheim")
    with pytest.raises(ki.KIFehler) as e:
        haupt.schluessel_saeubern()
    assert "geheim" not in str(e.value)


def test_bildanfrage_nur_erlaubte_felder(monkeypatch, tmp_path):
    gesendet = []
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "b")
    monkeypatch.setattr(ki, "_cloudflare", lambda m, d: gesendet.append(d) or {"image": "aGk="})
    cfg = {"ki": {"cloudflare_bildmodelle": ["@cf/black-forest-labs/flux-1-schnell"]}}
    ki.bild(cfg, "cat", tmp_path / "b.jpg")
    assert set(gesendet[0]) == {"prompt", "steps"} and (tmp_path / "b.jpg").read_bytes() == b"hi"


def test_ki_bekommt_grund_und_bessert_nach(monkeypatch):
    for n in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.setenv(n, "x")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fragen = []

    def antwort(modell, prompt):
        fragen.append(prompt)
        d = json.loads(json.dumps(DREHBUCH))
        if len(fragen) == 1:
            d["szenen"] = d["szenen"][:2]
        return json.dumps(d)
    monkeypatch.setattr(ki, "_cf_text", antwort)
    assert ki.frage(CFG, "los", lambda x: story._pruefe_drehbuch(CFG, x))["titel"]
    assert len(fragen) == 2 and "2 Szenen statt 8" in fragen[1]


@pytest.mark.parametrize("verstoss,klappt", [(False, True), (True, False)])
def test_stilkritik_blockiert_nicht_regelverstoss_schon(monkeypatch, verstoss, klappt):
    def frage(cfg, prompt, pruefen):
        if "Prüfe" in prompt:
            return pruefen({"regelverstoss": verstoss, "gut": False, "mangel": "m"})
        return pruefen(json.loads(json.dumps(DREHBUCH)))
    monkeypatch.setattr(ki, "frage", frage)
    if klappt:
        assert story.drehbuch(CFG, mach(1, folgen=0))["titel"]
    else:
        with pytest.raises(ki.KIFehler):
            story.drehbuch(CFG, mach(1, folgen=0))


def test_flux2_formular_mit_referenz(monkeypatch, tmp_path):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "b")
    gesendet = []

    class R:
        def raise_for_status(self): pass
        def json(self): return {"result": {"image": "aGk="}}
    monkeypatch.setattr(ki.requests, "post", lambda *a, **k: gesendet.append(k["files"]) or R())
    ki.bild(CFG, "cat", tmp_path / "b.jpg", b"jpg")
    assert set(gesendet[0]) == {"prompt", "width", "height", "input_image_0"}


def test_zwei_saetze_werden_ein_szenentext():
    d = json.loads(json.dumps(DREHBUCH))
    d["szenen"] = [{"satz1": "Jede Nacht schleicht Mio heimlich in die kalte Backstube",
                    "satz2": "Denn ohne sein Brot muss die Schwester hungern.", "bild": "x"} for _ in range(8)]
    erste = story._pruefe_drehbuch(CFG, d)["szenen"][0]
    assert erste["text"] == "Jede Nacht schleicht Mio heimlich in die kalte Backstube. Denn ohne sein Brot muss die Schwester hungern."
    assert erste["stimmung"] == "spannend"


@pytest.mark.parametrize("x", ["a.mp4", ("a.mp4", 42), ({"video": "a.mp4", "subtitles": None}, 42), ({"video": {"path": "a.mp4"}}, 1)])
def test_animation_pfad(x):
    from bot import animation
    assert animation._pfad(x) == Path("a.mp4")
