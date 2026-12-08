"""
Shorty Barbara – przetwarzanie na GitHub Actions.
Długi film z Dysku → transkrypcja (faster-whisper) → wybór fragmentów (Claude) →
montaż 9:16 z kadrem za twarzą i napisami słowo po słowie → Shorty na Dysk → wynik do arkusza.

Zmienne środowiskowe: FILE_ID, JOB_ID, WEBAPP_URL, SHORTY_SECRET, CLAUDE_API_KEY, WORKDIR (opcjonalnie)
"""
import json
import os
import re
import subprocess
import sys
import time
import traceback

import requests

WORK = os.environ.get("WORKDIR", "/tmp/shorty")
MODEL_WHISPER = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
MODEL_CLAUDE = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
OUT_W, OUT_H = 1080, 1920


# ───────────────────────── Komunikacja z arkuszem ─────────────────────────

def api(akcja, **dane):
    body = {"secret": os.environ["SHORTY_SECRET"], "akcja": akcja, "job_id": os.environ.get("JOB_ID", "")}
    body.update(dane)
    for proba in range(4):
        try:
            r = requests.post(os.environ["WEBAPP_URL"], data=json.dumps(body),
                              headers={"Content-Type": "application/json"}, timeout=120)
            j = r.json()
            if not j.get("ok"):
                raise RuntimeError("Arkusz odpowiedział: " + str(j.get("blad")))
            return j
        except (requests.RequestException, ValueError) as e:
            if proba == 3:
                raise RuntimeError(f"Brak połączenia z arkuszem ({akcja}): {e}")
            time.sleep(5 * (proba + 1))


def etap(tekst):
    print(f"[etap] {tekst}", flush=True)
    try:
        api("status", etap=tekst)
    except Exception as e:  # status nie może przerwać pracy
        print(f"[ostrzeżenie] status: {e}", flush=True)


def token():
    return api("token")["token"]


# ───────────────────────── Dysk Google ─────────────────────────

def pobierz_z_dysku(file_id, cel):
    url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media&supportsAllDrives=true"
    pobrane = 0
    for proba in range(5):
        naglowki = {"Authorization": "Bearer " + token()}
        if pobrane:
            naglowki["Range"] = f"bytes={pobrane}-"
        try:
            with requests.get(url, headers=naglowki, stream=True, timeout=120) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"Dysk {r.status_code}: {r.text[:200]}")
                if pobrane and r.status_code == 200:
                    pobrane = 0  # serwer zignorował Range – od nowa
                with open(cel, "ab" if pobrane else "wb") as f:
                    for kawalek in r.iter_content(8 * 1024 * 1024):
                        f.write(kawalek)
                        pobrane += len(kawalek)
            return pobrane
        except (requests.RequestException, RuntimeError) as e:
            print(f"[pobieranie] próba {proba + 1}: {e}", flush=True)
            if proba == 4:
                raise
            time.sleep(10)


def wyslij_na_dysk(sciezka, nazwa, folder_id):
    rozmiar = os.path.getsize(sciezka)
    for proba in range(4):
        try:
            tk = token()
            r = requests.post(
                "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true",
                headers={"Authorization": "Bearer " + tk, "Content-Type": "application/json; charset=UTF-8",
                         "X-Upload-Content-Type": "video/mp4", "X-Upload-Content-Length": str(rozmiar)},
                data=json.dumps({"name": nazwa, "parents": [folder_id]}), timeout=60)
            if r.status_code != 200:
                raise RuntimeError(f"Dysk {r.status_code}: {r.text[:200]}")
            with open(sciezka, "rb") as f:
                r2 = requests.put(r.headers["Location"], data=f,
                                  headers={"Content-Type": "video/mp4", "Content-Length": str(rozmiar)}, timeout=600)
            if r2.status_code not in (200, 201):
                raise RuntimeError(f"Dysk {r2.status_code}: {r2.text[:200]}")
            return r2.json()["id"]
        except (requests.RequestException, RuntimeError) as e:
            print(f"[wysyłanie] próba {proba + 1}: {e}", flush=True)
            if proba == 3:
                raise
            time.sleep(10)


# ───────────────────────── Wideo: informacje i audio ─────────────────────────

def ffprobe(sciezka):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", sciezka],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def wyciagnij_audio(src, cel):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", cel],
                   check=True)


# ───────────────────────── Transkrypcja ─────────────────────────

def transkrybuj(audio, jezyk, dlugosc):
    import wave
    import numpy as np
    from faster_whisper import WhisperModel
    # WAV 16 kHz mono wczytany samodzielnie (omija dekoder PyAV, niezgodny z nowszymi wersjami)
    with wave.open(audio, "rb") as w:
        probki = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    model = WhisperModel(MODEL_WHISPER, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
    segmenty, _ = model.transcribe(probki, language=jezyk or None, word_timestamps=True, vad_filter=True,
                                   beam_size=5, condition_on_previous_text=False)
    wynik, ostatni_proc = [], -1
    for s in segmenty:
        slowa = [{"s": round(w.start, 2), "e": round(w.end, 2), "w": w.word.strip()} for w in (s.words or []) if w.word.strip()]
        wynik.append({"s": round(s.start, 2), "e": round(s.end, 2), "t": s.text.strip(), "slowa": slowa})
        proc = int(100 * s.end / max(dlugosc, 1)) // 10 * 10
        if proc > ostatni_proc:
            ostatni_proc = proc
            etap(f"Transkrypcja {min(proc, 100)}%")
    return wynik


# ───────────────────────── Wybór fragmentów (Claude) ─────────────────────────

PROMPT = """Jesteś montażystą krótkich pionowych filmów (YouTube Shorts, Instagram Reels, Facebook Reels).
Masz transkrypcję długiego nagrania: jedna osoba mówi do kamery. Kanał: {opis_kanalu}

Wybierz od {ile_min} do {ile_max} najlepszych fragmentów na osobne Shorty. Zasady:
- każdy fragment trwa od {dl_min} do {dl_max} sekund;
- pierwsze 2–3 sekundy to mocny haczyk (pytanie, zaskakujące stwierdzenie, konkretna obietnica) – nie zaczynaj od wstępu, powitania ani „i…”, „więc…”;
- fragment jest zrozumiały bez reszty filmu i kończy się domkniętą myślą (pełne zdanie);
- fragmenty się nie nakładają; wybieraj z różnych części nagrania i różne tematy;
- pomijaj powitania, zapowiedzi, prośby o subskrypcję, przejęzyczenia i dygresje;
- początek i koniec podawaj w sekundach, dokładnie na granicy zdań z transkrypcji.

Do każdego fragmentu napisz (język: {jezyk}):
- "tytul": chwytliwy, max 60 znaków, bez clickbaitu sprzecznego z treścią;
- "opis": 1–3 zdania zachęcające do obejrzenia, naturalnym językiem autorki;
- "hashtagi": 3–5 hashtagów oddzielonych spacjami;
- "uzasadnienie": jedno zdanie, dlaczego ten fragment się sprawdzi.

Wynik zapisz WYŁĄCZNIE wywołując narzędzie zapisz_shorty (bez odpowiedzi tekstowej).

TRANSKRYPCJA (czasy w sekundach):
{transkrypcja}"""


NARZEDZIE = {
    "name": "zapisz_shorty",
    "description": "Zapisuje wybrane fragmenty na Shorty.",
    "input_schema": {
        "type": "object",
        "properties": {"shorty": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "start": {"type": "number", "description": "początek w sekundach"},
                "end": {"type": "number", "description": "koniec w sekundach"},
                "tytul": {"type": "string"}, "opis": {"type": "string"},
                "hashtagi": {"type": "string"}, "uzasadnienie": {"type": "string"}},
            "required": ["start", "end", "tytul", "opis", "hashtagi", "uzasadnienie"]}}},
        "required": ["shorty"]}}


def wybierz_fragmenty(segmenty, ust):
    dl_nagrania = segmenty[-1]["e"] if segmenty else 0
    ust = dict(ust)
    # krótkie nagranie: mniej Shortów (każdy Short to ok. 1,5 × minimalna długość nagrania)
    mozliwe = max(1, int(dl_nagrania // (float(ust["dl_min"]) * 1.5)))
    ust["ile_max"] = max(1, min(int(ust["ile_max"]), mozliwe))
    ust["ile_min"] = max(1, min(int(ust["ile_min"]), ust["ile_max"]))
    print(f"[info] nagranie {dl_nagrania:.0f} s, segmentów {len(segmenty)}, Shortów {ust['ile_min']}–{ust['ile_max']}", flush=True)
    tekst = "\n".join(f"[{s['s']:.1f}–{s['e']:.1f}] {s['t']}" for s in segmenty)
    prompt = PROMPT.format(transkrypcja=tekst, **ust) + (
        "\n\nZawsze zwróć co najmniej jeden fragment. Jeśli trudno o idealny fragment, wybierz najlepszy możliwy.")
    for proba in range(3):
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=600, headers={
            "x-api-key": os.environ["CLAUDE_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"},
            data=json.dumps({"model": MODEL_CLAUDE, "max_tokens": 8000,
                             "tools": [NARZEDZIE], "tool_choice": {"type": "auto"},
                             "messages": [{"role": "user", "content": prompt}]}))
        if r.status_code in (429, 500, 502, 503, 529):
            time.sleep(30 * (proba + 1))
            continue
        if r.status_code != 200:
            raise RuntimeError(f"Claude {r.status_code}: {r.text[:300]}")
        odp = r.json()
        wejscie = next((b.get("input") or {} for b in odp.get("content", []) if b.get("type") == "tool_use"), None)
        if wejscie is None:  # model odpowiedział tekstem zamiast narzędziem – spróbuj odczytać JSON z tekstu
            tekst_odp = "".join(b.get("text", "") for b in odp.get("content", []) if b.get("type") == "text")
            m = re.search(r"\{.*\}", tekst_odp, re.S)
            try:
                wejscie = json.loads(m.group(0)) if m else {}
            except ValueError:
                wejscie = {}
        propozycje = wejscie.get("shorty") or []
        print(f"[info] propozycji AI: {len(propozycje)} (stop: {odp.get('stop_reason')})", flush=True)
        if propozycje:
            return propozycje
    raise RuntimeError("Claude nie zaproponował żadnego fragmentu")


def dopasuj_do_slow(frag, slowa, dl_min, dl_max, dlugosc):
    """Dopasowuje fragment do granic słów i zdań: za krótki wydłuża, za długi przycina. Zwraca (start, koniec, słowa) albo None."""
    s, e = float(frag["start"]), float(frag["end"])
    idx = [i for i, w in enumerate(slowa) if w["s"] >= s - 0.6 and w["e"] <= e + 0.6]
    if not idx:
        print(f"[fragment] {s:.0f}-{e:.0f} s: brak słów w tym zakresie", flush=True)
        return None
    a, b = idx[0], idx[-1]
    limit = min(dl_max, 90)
    koniec_zdania = lambda i: re.search(r"[.!?…]$", slowa[i]["w"])
    while slowa[b]["e"] - slowa[a]["s"] < dl_min and b + 1 < len(slowa) and slowa[b + 1]["e"] - slowa[a]["s"] <= limit:
        b += 1
    while not koniec_zdania(b) and b + 1 < len(slowa) and slowa[b + 1]["e"] - slowa[a]["s"] <= limit:
        b += 1
    if slowa[b]["e"] - slowa[a]["s"] > limit:
        ok = [i for i in range(a, b + 1) if slowa[i]["e"] - slowa[a]["s"] <= limit and koniec_zdania(i)] or \
             [i for i in range(a, b + 1) if slowa[i]["e"] - slowa[a]["s"] <= limit]
        b = ok[-1]
    start = max(0.0, slowa[a]["s"] - 0.15)
    koniec = min(dlugosc, slowa[b]["e"] + 0.35)
    print(f"[fragment] AI {s:.0f}-{e:.0f} s ({e - s:.0f} s) -> {start:.0f}-{koniec:.0f} s ({koniec - start:.0f} s)", flush=True)
    if koniec - start < max(12, dl_min * 0.6):
        return None
    return start, koniec, slowa[a:b + 1]


# ───────────────────────── Napisy (ASS) ─────────────────────────

def _t(sek):
    sek = max(0.0, sek)
    h = int(sek // 3600); m = int(sek % 3600 // 60); s = sek % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _esc(t):
    return t.replace("\\", "").replace("{", "(").replace("}", ")")


def napisy_ass(slowa, start, koniec, sciezka):
    """slowa: czasy bezwzględne; grupy do 3 słów / 22 znaków; aktywne słowo na żółto."""
    grupy, g = [], []
    for i, w in enumerate(slowa):
        if g and (len(g) >= 3 or len(" ".join(x["w"] for x in g + [w])) > 22 or w["s"] - g[-1]["e"] > 0.6):
            grupy.append(g); g = []
        g.append(w)
        if re.search(r"[.,!?…:;]$", w["w"]):
            grupy.append(g); g = []
    if g:
        grupy.append(g)

    linie = []
    for gi, g in enumerate(grupy):
        nast = grupy[gi + 1][0]["s"] if gi + 1 < len(grupy) else koniec
        koniec_g = min(nast, g[-1]["e"] + 0.5) if nast - g[-1]["e"] < 1.0 else g[-1]["e"] + 0.3
        for wi, w in enumerate(g):
            od = w["s"] if wi else g[0]["s"]
            do = g[wi + 1]["s"] if wi + 1 < len(g) else koniec_g
            tekst = " ".join(
                ("{\\c&H0000D7FF&}" + _esc(x["w"]) + "{\\c&H00FFFFFF&}") if xi == wi else _esc(x["w"])
                for xi, x in enumerate(g))
            linie.append(f"Dialogue: 0,{_t(od - start)},{_t(do - start)},Napis,,0,0,0,,{tekst}")

    naglowek = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Napis,Montserrat,84,&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,7,3,2,60,60,560,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(sciezka, "w", encoding="utf-8") as f:
        f.write(naglowek + "\n".join(linie) + "\n")


# ───────────────────────── Kadr 9:16 za twarzą ─────────────────────────

def pozycje_twarzy(sciezka, krok_s=0.2):
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(sciezka)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    kaskada = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    co_ile = max(1, int(round(fps * krok_s)))
    skala = 640 / W if W > 640 else 1.0
    probki, i = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % co_ile == 0:
            _, kl = cap.retrieve()
            male = cv2.resize(kl, None, fx=skala, fy=skala) if skala != 1.0 else kl
            szary = cv2.equalizeHist(cv2.cvtColor(male, cv2.COLOR_BGR2GRAY))
            twarze = kaskada.detectMultiScale(szary, 1.1, 6, minSize=(40, 40))
            if len(twarze):
                x, y, w, h = max(twarze, key=lambda t: t[2] * t[3])
                probki.append((i, (x + w / 2) / skala))
            else:
                probki.append((i, None))
        i += 1
    cap.release()
    return probki, i, fps, W, H


def trasa_kamery(probki, n_klatek, W, szer_kadru):
    import numpy as np
    if n_klatek == 0:
        return []
    srodek = W / 2
    xs, ostatnia = [], None
    for _, x in probki:
        if x is not None:
            ostatnia = x
        xs.append(ostatnia)
    pierwsza = next((x for x in xs if x is not None), srodek)
    xs = np.array([pierwsza if x is None else x for x in xs], dtype=float)
    # mediana krocząca usuwa pojedyncze błędne wykrycia
    k = 5
    pad = np.pad(xs, (k // 2, k // 2), mode="edge")
    xs = np.array([np.median(pad[j:j + k]) for j in range(len(xs))])

    if xs.max() - xs.min() < 0.06 * W:
        cam = np.full(len(xs), float(np.median(xs)))
    else:  # kamera stoi, dopóki twarz nie wyjdzie poza strefę martwą; potem płynnie dojeżdża
        cam, c, dz = [], float(xs[0]), 0.05 * W
        for t in xs:
            roz = t - c
            if abs(roz) > dz:
                c += (roz - np.sign(roz) * dz) * 0.25
            cam.append(c)
        cam = np.array(cam)
    klatki = np.array([p[0] for p in probki], dtype=float)
    calosc = np.interp(np.arange(n_klatek), klatki, cam)
    lewa = np.clip(calosc - szer_kadru / 2, 0, W - szer_kadru)
    return lewa.round().astype(int)


def wytnij_segment(src, start, koniec, cel):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", src, "-t", f"{koniec - start:.3f}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", cel], check=True)


def zmontuj(segment, ass, cel):
    import cv2
    probki, n, fps, W, H = pozycje_twarzy(segment)
    pionowe = W * 16 < H * 9
    szer_kadru = W if pionowe else (int(H * 9 / 16) // 2 * 2)
    wys_kadru = int(W * 16 / 9) // 2 * 2 if pionowe else H
    lewe = trasa_kamery(probki, n, W, szer_kadru) if not pionowe else None
    gora = (H - wys_kadru) // 2 if pionowe else 0

    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", f"{fps:.5f}", "-i", "-",
        "-i", segment, "-map", "0:v", "-map", "1:a?",
        "-vf", f"ass={ass}", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", "-shortest", cel],
        stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(segment)
    i = 0
    while True:
        ok, kl = cap.read()
        if not ok:
            break
        if pionowe:
            wyc = kl[gora:gora + wys_kadru, :]
        else:
            l = lewe[min(i, len(lewe) - 1)]
            wyc = kl[:, l:l + szer_kadru]
        ff.stdin.write(cv2.resize(wyc, (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC).tobytes())
        i += 1
    cap.release()
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg: błąd montażu")


# ───────────────────────── Główny przebieg ─────────────────────────

def nazwa_pliku(job, nr, tytul):
    czysty = re.sub(r"[^\w .-]", "", tytul, flags=re.U).strip()[:60] or "short"
    return f"{job}-{nr:02d} {czysty}.mp4"


def main():
    job, file_id = os.environ["JOB_ID"], os.environ["FILE_ID"]

    etap("Pobieranie ustawień")
    ust = api("token")["ustawienia"]

    etap("Pobieranie filmu z Dysku")
    src = os.path.join(WORK, "zrodlo.mp4")
    mb = pobierz_z_dysku(file_id, src) / 1048576
    print(f"[info] pobrano {mb:.0f} MB", flush=True)
    dlugosc = float(ffprobe(src)["format"]["duration"])

    plik_tr = os.path.join(WORK, "transkrypcja.json")
    if os.path.exists(plik_tr):
        etap("Transkrypcja z pamięci podręcznej")
        with open(plik_tr, encoding="utf-8") as f:
            segmenty = json.load(f)
    else:
        etap("Wyciąganie dźwięku")
        audio = os.path.join(WORK, "audio.wav")
        wyciagnij_audio(src, audio)
        etap("Transkrypcja 0%")
        segmenty = transkrybuj(audio, ust.get("jezyk", "pl"), dlugosc)
        with open(plik_tr, "w", encoding="utf-8") as f:
            json.dump(segmenty, f, ensure_ascii=False)
    slowa = [w for s in segmenty for w in s["slowa"]]
    if len(slowa) < 50:
        raise RuntimeError("W nagraniu prawie nie ma mowy – nie ma z czego zrobić Shortów.")

    etap("Wybór fragmentów (AI)")
    propozycje = wybierz_fragmenty(segmenty, ust)
    fragmenty = []
    for p in sorted(propozycje, key=lambda x: float(x["start"])):
        d = dopasuj_do_slow(p, slowa, int(ust["dl_min"]), int(ust["dl_max"]), dlugosc)
        if d and not any(d[0] < f["koniec"] and d[1] > f["start"] for f in fragmenty):
            fragmenty.append({**p, "start": d[0], "koniec": d[1], "slowa": d[2]})
    fragmenty = fragmenty[: int(ust["ile_max"])]
    if not fragmenty:
        raise RuntimeError("AI nie znalazło fragmentów spełniających warunki długości.")
    print(f"[info] fragmentów: {len(fragmenty)}", flush=True)

    wyniki = []
    for nr, f in enumerate(fragmenty, 1):
        etap(f"Montaż {nr}/{len(fragmenty)}")
        seg = os.path.join(WORK, f"seg{nr}.mp4")
        ass = os.path.join(WORK, f"napisy{nr}.ass")
        out = os.path.join(WORK, f"short{nr}.mp4")
        wytnij_segment(src, f["start"], f["koniec"], seg)
        napisy_ass(f["slowa"], f["start"], f["koniec"], ass)
        zmontuj(seg, ass, out)
        os.remove(seg)

        etap(f"Wysyłanie na Dysk {nr}/{len(fragmenty)}")
        plik_id = wyslij_na_dysk(out, nazwa_pliku(job, nr, f.get("tytul", "")), ust["folder_shorty"])
        os.remove(out)
        wyniki.append({"plik_id": plik_id, "od": round(f["start"], 2), "do": round(f["koniec"], 2),
                       "tytul": f.get("tytul", ""), "opis": f.get("opis", ""), "hashtagi": f.get("hashtagi", ""),
                       "uzasadnienie": f.get("uzasadnienie", "")})

    etap("Zapisywanie w arkuszu")
    api("wynik", shorty=wyniki)
    print("[info] gotowe", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--blad":
        api("blad", komunikat=" ".join(sys.argv[2:]) or "Zadanie przerwane na GitHubie.")
        sys.exit(0)
    os.makedirs(WORK, exist_ok=True)
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        try:
            api("blad", komunikat=f"{type(e).__name__}: {e}"[-500:])
            open(os.path.join(WORK, "zgloszono"), "w").close()
        except Exception:
            pass
        sys.exit(1)
