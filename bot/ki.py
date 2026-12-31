"""Text- und Bild-KI (nur Gratis-Kontingente)."""
import base64
import json
import os
import re
import time

import requests


class KIFehler(RuntimeError):
    pass


def _grund(antwort):
    """Fehlercode plus Begründung des Anbieters."""
    try:
        d = antwort.json()
        text = "; ".join(str(f.get("message")) for f in d["errors"]) if d.get("errors") else d["error"]["message"]
    except (ValueError, KeyError, TypeError, AttributeError):
        text = ""
    return f"HTTP {antwort.status_code} {text[:200]}".strip()


def _json_aus(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("keine JSON-Antwort")
    return json.JSONDecoder(strict=False).raw_decode(text[start:])[0]


def _gemini(modell, prompt):
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{modell}:generateContent",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        json={"contents": [{"role": "user", "parts": [{"text": prompt}]}],
              "generationConfig": {"responseMimeType": "application/json", "temperature": 1.0}},
        timeout=180)
    r.raise_for_status()
    teile = r.json()["candidates"][0]["content"]["parts"]
    return "".join(t.get("text", "") for t in teile if not t.get("thought"))


def _cloudflare(modell, daten):
    r = requests.post(
        f"https://api.cloudflare.com/client/v4/accounts/{os.environ['CLOUDFLARE_ACCOUNT_ID']}/ai/run/{modell}",
        headers={"Authorization": f"Bearer {os.environ['CLOUDFLARE_API_TOKEN']}"},
        json=daten, timeout=180)
    r.raise_for_status()
    return r.json()["result"]


def _cf_text(modell, prompt):
    antwort = _cloudflare(modell, {"messages": [{"role": "user", "content": prompt}], "max_tokens": 4000})["response"]
    return antwort if isinstance(antwort, str) else json.dumps(antwort)


def _hat_cloudflare():
    return os.environ.get("CLOUDFLARE_ACCOUNT_ID") and os.environ.get("CLOUDFLARE_API_TOKEN")


def frage(cfg, prompt, pruefen=lambda d: d, warten=time.sleep):
    """Fragt die Modelle der Reihe nach, bis eine gültige JSON-Antwort kommt.
    `pruefen` wirft ValueError/KeyError/TypeError, wenn der Inhalt nicht passt."""
    wege = []
    if os.environ.get("GEMINI_API_KEY"):
        wege += [(_gemini, m) for m in cfg["ki"]["gemini_modelle"]]
    if _hat_cloudflare():
        wege += [(_cf_text, m) for m in cfg["ki"]["cloudflare_textmodelle"]]
    if not wege:
        raise KIFehler("Kein KI-Zugang: GEMINI_API_KEY oder die Cloudflare-Schlüssel fehlen.")
    fehler = []
    for funktion, modell in wege:
        hinweis = ""
        for versuch in range(3):
            try:
                ergebnis = pruefen(_json_aus(funktion(modell, prompt + hinweis)))
                print(f"  Text-KI: {modell}" + (f" (vorher: {'; '.join(fehler)})" if fehler else ""))
                return ergebnis
            except requests.HTTPError as e:
                code = e.response.status_code
                fehler.append(f"{modell}: {_grund(e.response)}")
                if code not in (429, 500, 502, 503, 504):
                    break
                if versuch < 2:
                    warten(30)
            except requests.RequestException as e:   # vor ValueError: manche Netzfehler sind beides
                fehler.append(f"{modell}: {type(e).__name__}")
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
                grund = f"{type(e).__name__}: {e}"[:200]
                fehler.append(f"{modell}: {grund}")
                print(f"  Antwort von {modell} abgelehnt ({grund})")
                hinweis = (f"\n\nDeine letzte Antwort war unbrauchbar ({grund}). "
                           "Halte dich genau an die Vorgaben und antworte nur mit gültigem, vollständigem JSON.")
    raise KIFehler("Keine Text-KI hat brauchbar geantwortet: " + "; ".join(fehler))


def _bild_flux2(modell, prompt, referenz):
    """FLUX.2 nimmt Formulardaten, Hochformat und ein Referenzbild für gleichbleibende Figuren."""
    felder = {"prompt": (None, prompt), "width": (None, "768"), "height": (None, "1344")}
    for i, r in enumerate([referenz] if isinstance(referenz, bytes) else referenz or []):
        felder[f"input_image_{i}"] = (f"referenz{i}.jpg", r, "image/jpeg")
    r = requests.post(
        f"https://api.cloudflare.com/client/v4/accounts/{os.environ['CLOUDFLARE_ACCOUNT_ID']}/ai/run/{modell}",
        headers={"Authorization": f"Bearer {os.environ['CLOUDFLARE_API_TOKEN']}"}, files=felder, timeout=180)
    r.raise_for_status()
    return r.json()["result"]


def bild(cfg, prompt, ziel, referenz=None, warten=time.sleep):
    """referenz: JPEG-Bytes, eine Liste davon (höchstens 4) oder None."""
    if not _hat_cloudflare():
        raise KIFehler("CLOUDFLARE_ACCOUNT_ID oder CLOUDFLARE_API_TOKEN fehlt.")
    fehler = []
    for modell in cfg["ki"]["cloudflare_bildmodelle"]:
        for versuch in range(3):
            try:
                if "flux-2" in modell:
                    res = _bild_flux2(modell, prompt[:2000], referenz)
                else:
                    res = _cloudflare(modell, {"prompt": prompt[:2000], "steps": 4})   # weitere Felder lehnt es ab
                ziel.write_bytes(base64.b64decode(res["image"]))
                return
            except requests.HTTPError as e:
                fehler.append(f"{modell}: {_grund(e.response)}")
            except (requests.RequestException, KeyError, TypeError, ValueError) as e:
                fehler.append(f"{modell}: {type(e).__name__}")
            if versuch < 2:
                warten(8)
        print(f"  Bildmodell übersprungen ({fehler[-1]})")
    raise KIFehler("Bild konnte nicht erstellt werden: " + "; ".join(dict.fromkeys(fehler)))
