"""Stellt fertige Videos kurz öffentlich bereit (GitHub-Release), damit Buffer sie abholen kann."""
import json
import os
import subprocess
from datetime import datetime, timedelta

TAG = "videos"


def _gh(*args, pruefen=True):
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if pruefen and r.returncode:
        raise RuntimeError(f"GitHub: {r.stderr[-300:]}")
    return r


def hochladen(datei):
    repo = os.environ["GITHUB_REPOSITORY"]
    if _gh("release", "view", TAG, "-R", repo, pruefen=False).returncode:
        _gh("release", "create", TAG, "-R", repo, "--title", "Videos", "--notes", "Zwischenablage des Bots")
    _gh("release", "upload", TAG, str(datei), "-R", repo, "--clobber")
    return f"https://github.com/{repo}/releases/download/{TAG}/{datei.name}"


def aufraeumen(jetzt, tage=7):
    repo = os.environ["GITHUB_REPOSITORY"]
    r = _gh("release", "view", TAG, "-R", repo, "--json", "assets", pruefen=False)
    if r.returncode:
        return
    for a in json.loads(r.stdout)["assets"]:
        if a["name"].startswith("film-"):      # Rohclips eines Films, der über mehrere Tage entsteht
            continue
        if datetime.fromisoformat(a["createdAt"].replace("Z", "+00:00")) < jetzt - timedelta(days=tage):
            _gh("release", "delete-asset", TAG, a["name"], "-R", repo, "-y", pruefen=False)
