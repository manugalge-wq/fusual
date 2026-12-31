# Story-Bot

Dreht jeden Tag 3 bis 5 kurze Geschichten mit gutem Ende und plant sie auf Instagram, TikTok und YouTube.

## So arbeitet er
1. **Auswerten:** holt die Aufrufe aller Videos, die mindestens 48 Stunden alt sind.
2. **Entscheiden:** Geschichten mit mindestens 1,3-mal so vielen Aufrufen wie der Kanalschnitt (und mindestens 300)
   werden als Serie fortgesetzt. Alle anderen kommen in den Papierkorb. Zwei schwache Folgen beenden eine Serie.
   Die ersten Tage wird nur getestet, bis genug Vergleichswerte da sind.
3. **Vorauswahl:** denkt sich 12 neue Ideen aus, schätzt ihre Chancen und dreht nur die besten.
4. **Drehen und planen:** Drehbuch, Prüfung, Bilder, Stimme, Untertitel, Musik, Termin.

„Papierkorb“ heißt: Die Geschichte wird nicht fortgesetzt. Schon veröffentlichte Videos bleiben online.

## Einmalige Einrichtung
1. **GitHub:** erledigt, der Bot liegt hier. Das Repository muss **öffentlich** bleiben, damit Buffer die Videos
   abholen kann. Einstellungen und Ergebnisse sind also öffentlich, die Schlüssel nicht.
2. **Konten:** auf Instagram, TikTok und YouTube je ein neues Konto anlegen (nur du kannst das, wegen Telefon-
   und E-Mail-Bestätigung). Instagram danach auf Creator oder Business umstellen.
3. **Buffer** (buffer.com, Gratis-Tarif): die drei neuen Konten verbinden,
   dann in den Einstellungen einen API-Schlüssel erstellen.
4. **Cloudflare** (cloudflare.com, Gratis-Tarif): Account-ID kopieren und einen API-Token für „Workers AI“ erstellen.
5. **Gemini** (aistudio.google.com): API-Schlüssel erstellen, ohne Zahlungsdaten zu hinterlegen.
6. Im Repository unter *Settings → Secrets and variables → Actions* diese vier Secrets anlegen:
   `BUFFER_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `GEMINI_API_KEY`
7. Unter *Actions → Story-Bot → Run workflow* nacheinander: `pruefen`, dann `probe` (Video zum Herunterladen,
   nichts wird gepostet), dann `veroeffentlichen`.

**Wichtig:** Sobald alle Schlüssel eingetragen sind, postet der Bot jede Nacht von selbst.
Anhalten: *Actions → Story-Bot → ⋯ → Disable workflow*. Bei Problemen schlägt der Lauf fehl, GitHub schickt dann eine E-Mail.

Stil, Uhrzeiten und Grenzwerte stehen in `config.yaml`, der aktuelle Stand in `state/stories.json`.

## Bekannte Grenzen
- Die Videos bestehen aus KI-Bildern mit 3D-Kamerafahrt, Schnitten und Effekten, nicht aus voll animierten KI-Filmszenen.
- Gratis-Kontingente können sich ändern. Reichen sie nicht, entstehen weniger Videos, es entstehen keine Kosten.
- GitHub Actions ist für Software-Projekte gedacht. GitHub könnte einen reinen Posting-Bot einschränken.
- Buffer schafft das direkte Anhängen von Videoadressen zum 14. April 2027 ab. Der neue Weg ist eingebaut,
  aber noch nicht mit einem echten Konto getestet.

## Verwendete freie Modelle
Real-ESRGAN animevideov3 (BSD-3, Xintao Wang), Depth Anything V2 Small (Apache-2.0), Piper-Stimme Thorsten (CC0).
