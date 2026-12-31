"""Buffer: planen, Klickzahlen und Fehler lesen."""
import os
import time

import requests

API = "https://api.buffer.com"
UPLOAD = "https://uploads.buffer.com/uploads/url"


class BufferFehler(RuntimeError):
    pass


def _kopf():
    if not os.environ.get("BUFFER_API_KEY"):
        raise BufferFehler("BUFFER_API_KEY fehlt.")
    return {"Authorization": f"Bearer {os.environ['BUFFER_API_KEY']}"}


def _gql(query, variablen=None, wiederholen=True):
    """Lesen darf wiederholt werden, Posten nicht: sonst droht ein doppelter Post."""
    for versuch in range(3 if wiederholen else 1):
        if versuch:
            time.sleep(10 * versuch)
        try:
            r = requests.post(API, headers=_kopf(), json={"query": query, "variables": variablen or {}}, timeout=60)
        except requests.RequestException as e:
            fehler = type(e).__name__
            continue
        if r.status_code == 429 or r.status_code >= 500:
            fehler = f"HTTP {r.status_code}"
            continue
        if r.status_code >= 400:
            raise BufferFehler(f"HTTP {r.status_code}: {r.text[:300]}")
        d = r.json()
        if d.get("errors"):
            raise BufferFehler("; ".join(e.get("message", "?") for e in d["errors"]))
        return d["data"]
    raise BufferFehler(f"nicht erreichbar ({fehler})")


def kanaele(plattformen):
    """-> (organisation, {plattform: kanal_id})"""
    beste = (None, {})
    for org in _gql("query { account { organizations { id } } }")["account"]["organizations"]:
        liste = _gql("query($i: ChannelsInput!) { channels(input: $i) { id service isDisconnected } }",
                     {"i": {"organizationId": org["id"]}})["channels"]
        da = {}
        for k in liste:
            if k["service"] in plattformen and not k.get("isDisconnected"):
                da.setdefault(k["service"], k["id"])
        if len(da) > len(beste[1]):
            beste = (org["id"], da)
    if not beste[1]:
        raise BufferFehler("In Buffer ist keiner der gewünschten Kanäle verbunden.")
    return beste


def asset(url, org):
    """Neuer Weg: Buffer lädt die Datei und gibt eine ID zurück. Klappt das nicht,
    wird die Adresse direkt angehängt (laut Buffer nur noch bis 14. April 2027 möglich)."""
    try:
        r = requests.post(UPLOAD, headers={**_kopf(), "Prefer": "wait=30"},
                          json={"url": url, "metadata": {"organizationId": org}}, timeout=90)
        d = r.json()
        if r.ok and d.get("status") == "ready" and d.get("id"):
            return {"video": {"id": d["id"]}}
        print(f"  Hinweis: Buffer-Upload nicht bereit (HTTP {r.status_code}), nutze direkte Adresse.")
    except (requests.RequestException, ValueError, AttributeError) as e:
        print(f"  Hinweis: Buffer-Upload nicht möglich ({type(e).__name__}), nutze direkte Adresse.")
    return {"video": {"url": url}}


def plane(plattform, kanal, asset, titel, text, wann):
    meta = {"instagram": {"type": "reel", "shouldShareToFeed": True},
            "tiktok": {"isAiGenerated": True},
            "youtube": {"title": titel[:100], "categoryId": "24", "type": "short",
                        "privacy": "public", "madeForKids": False}}[plattform]
    res = _gql("""mutation($i: CreatePostInput!) { createPost(input: $i) {
        __typename ... on PostActionSuccess { post { id } } ... on MutationError { message } } }""",
               {"i": {"channelId": kanal, "text": text, "assets": [asset], "schedulingType": "automatic",
                      "mode": "customScheduled", "dueAt": wann.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                      "needsApproval": False, "metadata": {plattform: meta}}}, wiederholen=False)["createPost"]
    if not (res.get("post") or {}).get("id"):
        raise BufferFehler(f"{plattform}: {res.get('message') or res.get('__typename')}")
    return res["post"]["id"]


def aufrufe(org, kanal_ids):
    """-> {post_id: aufrufe oder None}"""
    aus, weiter = {}, None
    for _ in range(10):
        p = _gql("""query($i: PostsInput!, $n: Int, $a: String) { posts(input: $i, first: $n, after: $a) {
            pageInfo { hasNextPage endCursor } edges { node { id metrics { type value } } } } }""",
                 {"i": {"organizationId": org, "filter": {"channelIds": kanal_ids, "status": ["sent"]}},
                  "n": 100, "a": weiter})["posts"]
        for e in p["edges"]:
            werte = {m["type"].lower(): m["value"] for m in e["node"].get("metrics") or [] if m.get("value") is not None}
            aus[e["node"]["id"]] = next((int(werte[k]) for k in ("views", "plays", "impressions", "reach") if k in werte), None)
        if not p["pageInfo"]["hasNextPage"]:
            break
        weiter = p["pageInfo"]["endCursor"]
    return aus


def fehlgeschlagen(org, kanal_ids):
    p = _gql("""query($i: PostsInput!) { posts(input: $i, first: 50) {
        edges { node { id error { message } } } } }""",
             {"i": {"organizationId": org, "filter": {"channelIds": kanal_ids, "status": ["error"]}}})["posts"]
    return {e["node"]["id"]: (e["node"].get("error") or {}).get("message") or "unbekannt" for e in p["edges"]}
