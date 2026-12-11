"""
Shorty Barbara – przetwarzanie na GitHub Actions.
Długi film z Dysku → transkrypcja (faster-whisper) → wybór fragmentów (Claude) →
montaż 9:16 z kadrem za twarzą w stylu marki (haczyk, napisy frazami, grafiki, okładka) → Shorty na Dysk → wynik do arkusza.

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
- KONIEC = PUENTA: fragment musi kończyć się puentą – mocnym, zamykającym zdaniem (wniosek, zaskakujące
  podsumowanie, rada, żart); widz ma poczuć „aha”; jeśli w wątku nie ma puenty, wybierz inny fragment;
- POCZĄTEK: pierwsze zdanie rozpoczyna myśl i jest zrozumiałe bez wcześniejszych zdań (żadnych odniesień wstecz:
  „to”, „tego”, „właśnie”, „i”, „a”, „ale”, „więc”, „no i”, „czyli”, „jak mówiłam”); najlepiej mocne zdanie
  (pytanie, zaskakujące stwierdzenie, teza); start dokładnie na początku tego zdania;
- fragment jest zrozumiały bez reszty filmu i KOŃCZY SIĘ DOMKNIĘTYM WĄTKIEM: ostatnie zdanie to wniosek, puenta albo rada;
  nie kończ w środku wyliczenia, przykładu, historii ani na zapowiedzi kolejnej myśli („i druga rzecz…”, „ale…”, „bo…”);
  lepiej krócej, ale domknięte, niż dłużej i urwane – długość jest mniej ważna niż dobry początek i koniec;
- fragmenty się nie nakładają; wybieraj z różnych części nagrania i różne tematy;
- pomijaj powitania, zapowiedzi, prośby o subskrypcję, przejęzyczenia i dygresje;
- początek i koniec podawaj w sekundach, dokładnie na granicy zdań z transkrypcji.

Do każdego fragmentu napisz (język: {jezyk}):
- "tytul": chwytliwy, max 60 znaków, bez clickbaitu sprzecznego z treścią;
- "opis": 1–3 zdania zachęcające do obejrzenia, naturalnym językiem autorki;
- "hashtagi": 3–5 hashtagów oddzielonych spacjami;
- "uzasadnienie": jedno zdanie, dlaczego ten fragment się sprawdzi;
- "haczyk": JEDNO zdanie widoczne przez pierwsze 3 sekundy na pasach pędzla – pytanie albo odważna teza, która budzi ciekawość
  i na którą fragment odpowiada. Zasady haczyka:
  • razem 4–8 słów; "linie" (1–3) to kolejne części zdania, a "akcent" to jego zakończenie (1–3 słowa, najmocniejsze słowo,
    pokazane na pomarańczowym pasku) – linie + akcent czytane razem dają jedno poprawne, naturalne zdanie;
  • dziel tylko w naturalnych miejscach frazy (nie rozdzielaj przyimka od rzeczownika ani przymiotnika od rzeczownika),
    każda linia do 18 znaków, bez przecinków i kropek na końcu linii, bez wielokropka;
  • akcent nie powtarza słów z linii; bez „ale…”, „czyli”, „i”, bez cytowania pierwszego zdania nagrania;
  • zwracaj się do widza („Ty”, „Twoja”) albo nazwij paradoks; konkret zamiast ogólników;
  • dobrze: linie ["Dlaczego", "cudza metoda", "nie daje Ci cudzych"], akcent "efektów?";
    linie ["Czy logo", "naprawdę buduje"], akcent "Twoją markę?"; linie ["Tej rzeczy", "nie rób"], akcent "na początku";
  • źle: linie ["Logo marki", "osobistej? Rób,", "ale…"], akcent "ale nie licz na cuda" (urwane, powtórzenia, przecinki);
- "okladka": tytuł na okładkę w stylu miniatur Hannah Fry – krótki, intrygujący, 2–5 słów; "linie" (1–2) i "akcent" (1–2 słowa);
- "grafiki": 3–5 grafik w całym fragmencie; co najmniej 2 z nich to "ilustracja" (rysunki kreską – główny styl
  grafik), do tego postać Chico przy emocjach i inne typy tam, gdzie pasują. Typy:
  • "liczba" – pada konkretna liczba/kwota/procent: "etykieta" (np. „JEJ WYNIK MIESIĘCZNIE”), "tekst" (np. „47 000 zł”);
  • "kroki" – wyliczenie etapów: "etykieta", "punkty" (2–4 elementy po 1–2 słowa), opcjonalnie "akcent" (wynik, np. „70 000?”);
  • "porownanie" – zestawienie dwóch rzeczy (na cały ekran): "etykieta" (np. „TA SAMA METODA”), "punkty" dokładnie 4:
    [lewa góra, lewa dół, prawa góra, prawa dół], np. ["Jej marka", "Jej odbiorca", "Twoja marka", "Twój odbiorca"] (po 1–3 słowa);
  • "haslo" – kluczowe hasło lub dla kogo to jest: "etykieta" (mały nagłówek), "tekst" (do 30 znaków), opcjonalnie "akcent";
  • "kontrast" – puenta typu „A ≠ B”: "tekst" (np. „Ten sam przepis”), "akcent" (np. „Ten sam wynik”);
  • "ilustracja" – rysunek kreską przedstawiający to, o czym mowa (jak slajd z prostym schematem): marki, firmy,
    przedmioty, miejsca, ludzie, procesy, porównania; "rysunek": 1–2 zdania, co narysować (proste symbole, strzałki,
    schemat; marki pokazujemy symbolem branży + nazwą, nigdy prawdziwym logotypem), "elementy": podpisy na rysunku
    (1–3, "nazwa" do 14 znaków, "ikona" = jedno emoji jako zapas), opcjonalnie "etykieta" (nagłówek);
    np. „logo IKEI, Coca-Coli” → rysunek „dwa znaki firmowe: symbol mebla i symbol butelki, pod nimi nazwy”,
    elementy [{{"nazwa": "IKEA", "ikona": "🛋️"}}, {{"nazwa": "Coca-Cola", "ikona": "🥤"}}];
    używaj zawsze, gdy w wypowiedzi padają konkretne nazwy lub rzeczy, które da się pokazać;
  • "chico" – maskotka kanału reaguje na emocję w wypowiedzi: "emocja" (jedna z: strach, lek, zaskoczenie, radosc,
    podskok, ucieczka, smutek, zlosc, zamyslenie, pewnosc), "tekst" – krótki dymek (do 22 znaków, np. „Serio?!”);
  • "mozg" – gdy mowa o myśleniu, psychologii, pamięci, decyzjach, emocjach w głowie: "etykieta", "tekst" (do 30 znaków);
  każda grafika ma "kotwica": 2–5 kolejnych słów DOSŁOWNIE z transkrypcji, w chwili których grafika ma się pojawić;
  PIERWSZA grafika ma się pojawić między 4. a 9. sekundą Shorta (wybierz do niej pierwszą pasującą myśl, np. hasło
  lub liczbę), kolejne co 5–10 s; nie w ostatnich 4 s; co najmniej 2 s odstępu; teksty krótkie, po polsku, bez emotek;
- "kolaze": propozycje rzeczy, które pokażemy jako zdjęcie wydarte z gazety w chwili, gdy o nich mowa – OBOWIĄZKOWO
  każdy konkretny przedmiot/marka/obiekt nazwany wprost ("wprost": true, każdy osobno), a do tego symbole
  ("wprost": false), tak by średnio była JEDNA NA KAŻDE 10 s fragmentu (np. 5–6 przy 50 s); TYLKO pojedynczy, konkretny
  przedmiot, zwierzę, jedzenie, postać albo znany obiekt (np. świnka-skarbonka, megafon, smartfon, sofa, piłka,
  Statua Wolności, butelka Coca-Coli), rozpoznawalny od razu po samym kształcie – NIGDY sceny, pomieszczenia,
  krajobrazy, tłum, abstrakcje (marka → jej najbardziej znany produkt); każda ma "kotwica" (1–4 kolejne słowa
  DOSŁOWNIE z transkrypcji) i "prompt_en"
  (krótki angielski opis JEDNEGO obiektu, np. "a pink piggy bank"); rozłóż je równo w całym fragmencie,
  nie w pierwszych 2 s;
- "zblizenia": 1–2 propozycje (użyte zostanie jedno) najważniejszego momentu na płynne zbliżenie kamery na twarz:
  najmocniejsze stwierdzenie albo zaskoczenie w środku fragmentu; każde to "kotwica": 1–4 kolejne słowa DOSŁOWNIE
  z transkrypcji; moment BEZ grafiki (zbliżenie i grafika nigdy jednocześnie).

Wynik zapisz WYŁĄCZNIE wywołując narzędzie zapisz_shorty (bez odpowiedzi tekstowej).

TRANSKRYPCJA (czasy w sekundach):
{transkrypcja}"""


TYTUL_SCHEMAT = {"type": "object", "properties": {
    "linie": {"type": "array", "items": {"type": "string"}}, "akcent": {"type": "string"}}, "required": ["linie"]}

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
                "hashtagi": {"type": "string"}, "uzasadnienie": {"type": "string"},
                "haczyk": TYTUL_SCHEMAT, "okladka": TYTUL_SCHEMAT,
                "grafiki": {"type": "array", "items": {"type": "object", "properties": {
                    "typ": {"type": "string", "enum": ["liczba", "kroki", "porownanie", "haslo", "kontrast", "ilustracja", "chico", "mozg"]},
                    "kotwica": {"type": "string"}, "etykieta": {"type": "string"}, "tekst": {"type": "string"},
                    "akcent": {"type": "string"}, "punkty": {"type": "array", "items": {"type": "string"}},
                    "rysunek": {"type": "string"}, "emocja": {"type": "string"},
                    "elementy": {"type": "array", "items": {"type": "object", "properties": {
                        "nazwa": {"type": "string"}, "ikona": {"type": "string"}}, "required": ["nazwa"]}}},
                    "required": ["typ", "kotwica"]}},
                "kolaze": {"type": "array", "items": {"type": "object", "properties": {
                    "kotwica": {"type": "string"}, "prompt_en": {"type": "string"}, "wprost": {"type": "boolean"}},
                    "required": ["kotwica", "prompt_en"]}},
                "zblizenia": {"type": "array", "items": {"type": "object", "properties": {
                    "kotwica": {"type": "string"}}, "required": ["kotwica"]}}},
            "required": ["start", "end", "tytul", "opis", "hashtagi", "uzasadnienie", "haczyk", "okladka", "grafiki",
                         "zblizenia"]}}},
        "required": ["shorty"]}}


def wybierz_fragmenty(segmenty, ust, dopisek=""):
    dl_nagrania = segmenty[-1]["e"] if segmenty else 0
    ust = dict(ust)
    # krótkie nagranie: mniej Shortów (każdy Short to ok. 1,5 × minimalna długość nagrania)
    mozliwe = max(1, int(dl_nagrania // (float(ust["dl_min"]) * 1.5)))
    ust["ile_max"] = max(1, min(int(ust["ile_max"]), mozliwe))
    ust["ile_min"] = max(1, min(int(ust["ile_min"]), ust["ile_max"]))
    print(f"[info] nagranie {dl_nagrania:.0f} s, segmentów {len(segmenty)}, Shortów {ust['ile_min']}–{ust['ile_max']}", flush=True)
    tekst = "\n".join(f"[{s['s']:.1f}–{s['e']:.1f}] {s['t']}" for s in segmenty)
    prompt = PROMPT.format(transkrypcja=tekst, **ust) + dopisek + (
        "\n\nZawsze zwróć co najmniej jeden fragment. Jeśli trudno o idealny fragment, wybierz najlepszy możliwy.")
    for proba in range(3):
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=600, headers={
            "x-api-key": os.environ["CLAUDE_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"},
            data=json.dumps({"model": MODEL_CLAUDE, "max_tokens": 16000,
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
        if isinstance(propozycje, str):  # model czasem oddaje listę jako tekst JSON
            try:
                propozycje = json.loads(propozycje)
            except ValueError:
                m = re.search(r"\[.*\]", propozycje, re.S)
                try:
                    propozycje = json.loads(m.group(0)) if m else []
                except ValueError:
                    propozycje = []
        if isinstance(propozycje, dict):
            propozycje = [propozycje]
        propozycje = [p for p in propozycje if isinstance(p, dict) and "start" in p and "end" in p]
        print(f"[info] propozycji AI: {len(propozycje)} (stop: {odp.get('stop_reason')})", flush=True)
        if propozycje:
            return propozycje
    raise RuntimeError("Claude nie zaproponował żadnego fragmentu")


def dopasuj_do_slow(frag, slowa, dl_min, dl_max, dlugosc):
    """Dopasowuje fragment do granic słów i zdań. Koniec wybrany przez AI jest zachowany i tylko dociągany
    do najbliższego końca zdania; za długi fragment jest przycinany na końcu zdania. Zwraca (start, koniec, słowa) albo None."""
    s, e = float(frag["start"]), float(frag["end"])
    idx = [i for i, w in enumerate(slowa) if w["s"] >= s - 0.6 and w["e"] <= e + 0.6]
    if not idx:
        print(f"[fragment] {s:.0f}-{e:.0f} s: brak słów w tym zakresie", flush=True)
        return None
    a, b = idx[0], idx[-1]
    limit = min(dl_max + 8, 90)
    # początek na początku zdania: cofnij do najbliższego początku zdania (≤ 8 s) albo przesuń do przodu (≤ 3 s)
    pocz = lambda i: i == 0 or re.search(r"[.!?…]$", slowa[i - 1]["w"]) or slowa[i]["s"] - slowa[i - 1]["e"] > 0.8
    kand = [i for i in range(max(0, a - 60), min(b, a + 30)) if pocz(i) and -8 <= slowa[i]["s"] - s <= 3]
    if kand:  # najbliższy początek zdania (przesunięcie do przodu liczone półtora raza)
        a = min(kand, key=lambda i: (s - slowa[i]["s"]) if slowa[i]["s"] <= s else 1.5 * (slowa[i]["s"] - s))
    koniec_zdania = lambda i: re.search(r"[.!?…]$", slowa[i]["w"])
    dl = lambda i: slowa[i]["e"] - slowa[a]["s"]
    # koniec zdania tuż przed końcem AI (≤ 1,2 s) – utnij tam, zamiast zaczynać nowe zdanie
    wstecz = [i for i in range(max(a, b - 4), b + 1) if koniec_zdania(i) and slowa[b]["e"] - slowa[i]["e"] <= 1.2]
    if wstecz:
        b = wstecz[-1]
    # domknij zdanie, jeśli AI skończyło w jego środku (maks. 6 s dalej)
    j = b
    while not koniec_zdania(j) and j + 1 < len(slowa) and slowa[j + 1]["e"] - slowa[b]["e"] <= 6 and dl(j + 1) <= limit:
        j += 1
    if koniec_zdania(j):
        b = j
    # bardzo krótki – dociągnij do kolejnego końca zdania
    while dl(b) < 12 and b + 1 < len(slowa) and dl(b + 1) <= limit:
        b += 1
        while not koniec_zdania(b) and b + 1 < len(slowa) and dl(b + 1) <= limit:
            b += 1
    # za długi – przytnij na ostatnim końcu zdania w limicie
    if dl(b) > limit:
        ok = [i for i in range(a, b + 1) if dl(i) <= limit and koniec_zdania(i)] or \
             [i for i in range(a, b + 1) if dl(i) <= limit]
        b = ok[-1]
    poprz_e = slowa[a - 1]["e"] if a > 0 else 0.0
    start = max(0.0, poprz_e + 0.05, slowa[a]["s"] - 0.3) if a > 0 else max(0.0, slowa[a]["s"] - 0.3)
    koniec = min(dlugosc, slowa[b]["e"] + 0.4)
    print(f"[fragment] AI {s:.0f}-{e:.0f} s ({e - s:.0f} s) -> {start:.0f}-{koniec:.0f} s ({koniec - start:.0f} s)", flush=True)
    if koniec - start < 12:
        return None
    return start, koniec, slowa[a:b + 1]


GRANICE = {
    "name": "zapisz_granice",
    "description": "Zapisuje numer pierwszego i ostatniego zdania Shorta.",
    "input_schema": {"type": "object", "properties": {
        "pierwsze": {"type": "integer"}, "ostatnie": {"type": "integer"}, "uzasadnienie": {"type": "string"}},
        "required": ["pierwsze", "ostatnie"]}}


def zdania(slowa):
    """Podział słów na zdania (koniec: . ! ? … albo pauza > 0,8 s). Zwraca listy indeksów słów."""
    out, akt = [], []
    for i, w in enumerate(slowa):
        if akt and w["s"] - slowa[akt[-1]]["e"] > 0.8:
            out.append(akt)
            akt = []
        akt.append(i)
        if re.search(r"[.!?…]$", w["w"]):
            out.append(akt)
            akt = []
    if akt:
        out.append(akt)
    return out


def weryfikuj_granice(f, slowa, ust, dlugosc):
    """Druga, uważna decyzja AI o pierwszym i ostatnim zdaniu Shorta na tle sąsiednich zdań."""
    try:
        okno = [i for i, w in enumerate(slowa) if f["start"] - 35 <= w["s"] <= f["koniec"] + 30]
        if not okno:
            return None
        lok = [slowa[i] for i in okno]
        zd = zdania(lok)
        w_srodku = lambda z: lok[z[0]]["s"] >= f["start"] - 0.2 and lok[z[-1]]["e"] <= f["koniec"] + 0.5
        linie = [f"[{n}] {lok[z[0]]['s'] - f['start']:+.1f} s{' *' if w_srodku(z) else ''}: "
                 + " ".join(lok[i]["w"] for i in z) for n, z in enumerate(zd)]
        prompt = (f"Montuję pionowy Short z nagrania (kanał: {ust.get('opis_kanalu', '')}). Poniżej zdania z okolicy "
                  f"wybranego fragmentu; gwiazdką (*) oznaczone zdania obecnie w Shorcie, czasy względem jego początku.\n"
                  f"Wybierz NAJLEPSZE pierwsze i ostatnie zdanie, tak aby:\n"
                  f"- pierwsze zdanie otwierało myśl i było zrozumiałe bez wcześniejszych (bez „to”, „tego”, „i”, „a”, "
                  f"„ale”, „więc”, „czyli”, „właśnie” na początku i bez odniesień do czegoś, czego widz nie słyszał), "
                  f"najlepiej mocne: pytanie, teza, zaskoczenie;\n"
                  f"- ostatnie zdanie MUSI być puentą domykającą myśl: wniosek, zaskakujące podsumowanie albo rada; nie zapowiedź, nie „ale…”, nie środek "
                  f"wyliczenia; po nim w nagraniu zaczyna się nowy wątek albo dygresja;\n"
                  f"- całość trwała od 12 do {int(ust['dl_max']) + 8} s (najlepiej {ust['dl_min']}–{ust['dl_max']} s); "
                  f"dobry początek i koniec są ważniejsze niż długość;\n"
                  f"- temat pozostał ten sam co w zdaniach z gwiazdką.\n"
                  + (f"UWAGI OSOBY AKCEPTUJĄCEJ (najważniejsze – jeśli dotyczą początku, końca lub długości, zastosuj je "
                     f"dokładnie): {f['uwagi']}\n" if f.get("uwagi") else "") +
                  f"Odpowiedz wywołując narzędzie zapisz_granice.\n\nZDANIA:\n" + "\n".join(linie))
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=300, headers={
            "x-api-key": os.environ["CLAUDE_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"},
            data=json.dumps({"model": MODEL_CLAUDE, "max_tokens": 4000, "tools": [GRANICE],
                             "tool_choice": {"type": "auto"}, "messages": [{"role": "user", "content": prompt}]}))
        if r.status_code != 200:
            print(f"[granice] Claude {r.status_code}: {r.text[:200]}", flush=True)
            return None
        wej = next((b.get("input") for b in r.json().get("content", []) if b.get("type") == "tool_use"), None)
        if not wej:
            return None
        p, o = int(wej["pierwsze"]), int(wej["ostatnie"])
        if not (0 <= p <= o < len(zd)):
            return None
        a, b = okno[zd[p][0]], okno[zd[o][-1]]
        dl = slowa[b]["e"] - slowa[a]["s"]
        if dl < 10 or dl > int(ust["dl_max"]) + 12:
            print(f"[granice] odrzucone ({dl:.0f} s)", flush=True)
            return None
        poprz_e = slowa[a - 1]["e"] if a > 0 else 0.0
        start = max(0.0, poprz_e + 0.05, slowa[a]["s"] - 0.3) if a > 0 else max(0.0, slowa[a]["s"] - 0.3)
        koniec = min(dlugosc, slowa[b]["e"] + 0.4)
        print(f"[granice] {f['start']:.1f}–{f['koniec']:.1f} -> {start:.1f}–{koniec:.1f} s ({koniec - start:.0f} s): "
              f"{wej.get('uzasadnienie', '')[:160]}", flush=True)
        return start, koniec, slowa[a:b + 1]
    except Exception as e:
        print(f"[granice] błąd: {e}", flush=True)
        return None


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
                probki.append((i, (x + w / 2) / skala, (y + h / 2) / skala, h / skala))
            else:
                probki.append((i, None, None, None))
        i += 1
    cap.release()
    return probki, i, fps, W, H


def trasa_kamery(probki, n_klatek, W, szer_kadru):
    import numpy as np
    if n_klatek == 0:
        return []
    srodek = W / 2
    xs, ostatnia = [], None
    for p in probki:
        x = p[1]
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


def _sciezka_twarzy(probki, n, indeks, zastepcza):
    """Wartości z próbek (indeks 1..3) rozciągnięte na wszystkie klatki."""
    import numpy as np
    pk = [(p[0], p[indeks]) for p in probki if p[indeks] is not None]
    if not pk:
        return np.full(n, float(zastepcza))
    return np.interp(np.arange(n), [p[0] for p in pk], [p[1] for p in pk])


_kaskady = {}


def ocena_usmiechu(klatka):
    """Ocena kadru na okładkę: uśmiech (siła wykrycia), otwarte oczy, ostrość, wielkość twarzy. 0 = brak twarzy."""
    import cv2
    if not _kaskady:
        for k, plik in (("twarz", "haarcascade_frontalface_default.xml"), ("usmiech", "haarcascade_smile.xml"),
                        ("oko", "haarcascade_eye.xml")):
            _kaskady[k] = cv2.CascadeClassifier(cv2.data.haarcascades + plik)
    szary = cv2.cvtColor(cv2.resize(klatka, (540, 960)), cv2.COLOR_BGR2GRAY)
    szary = cv2.equalizeHist(szary)
    twarze = _kaskady["twarz"].detectMultiScale(szary, 1.1, 6, minSize=(110, 110))
    if len(twarze) == 0:
        return 0.0
    x, y, w, h = max(twarze, key=lambda t: t[2] * t[3])
    dol = szary[y + h // 2:y + h, x:x + w]
    sila = 0
    for prog in (15, 25, 35, 45):
        if len(_kaskady["usmiech"].detectMultiScale(dol, 1.6, prog, minSize=(w // 4, h // 10))):
            sila += 1
    oczy = len(_kaskady["oko"].detectMultiScale(szary[y:y + h // 2, x:x + w], 1.1, 8, minSize=(w // 8, w // 8)))
    ostrosc = cv2.Laplacian(szary[y:y + h, x:x + w], cv2.CV_64F).var()
    return 0.1 + sila * 1.0 + (0.6 if oczy >= 2 else 0) + min(ostrosc / 400, 0.5) + w / 540 * 0.3


def _uklad_tytulu(slowa_t, duze_r, male_r, szer_max):
    linie, akt = [], []
    for s, duze in slowa_t:
        t = re.sub(r"[^\w%+\-–?!]", "", s).upper() or s.upper()
        if duze:
            if akt:
                linie.append(akt)
                akt = []
            r = duze_r
            while r > 80 and _szer(t, czcionka(DRUK_FONT, r)) > szer_max:
                r -= 4
            if linie and linie[-1][0][1] >= 80 and linie[-1][0][1] == r and \
                    _szer(" ".join(x[0] for x in linie[-1]) + " " + t, czcionka(DRUK_FONT, r)) <= szer_max:
                linie[-1].append((t, r))
            else:
                linie.append([(t, r)])
        else:
            if akt and _szer(" ".join(x[0] for x in akt) + " " + t, czcionka(DRUK_FONT, male_r)) > szer_max:
                linie.append(akt)
                akt = []
            akt.append((t, male_r))
    if akt:
        linie.append(akt)
    wys = sum(int((_bbox("ĄŻ", czcionka(DRUK_FONT, l[0][1]))[3] - _bbox("ĄŻ", czcionka(DRUK_FONT, l[0][1]))[1]) *
                  (1.12 if l[0][1] > male_r else 1.3)) + 8 for l in linie)
    return linie, wys


def okladka_druk(baza_bgr, tytul):
    """Okładka: kadr z Shorta + tytuł w stylu napisów (Montserrat Black, wersaliki, słowo kluczowe duże),
    kolor dobrany do tła jak w napisach."""
    import numpy as np
    from PIL import Image
    im = Image.fromarray(baza_bgr[..., ::-1]).convert("RGBA")
    linie_t = [l for l in (tytul.get("linie") or []) if l]
    akcent = (tytul.get("akcent") or "").strip()
    slowa_t = [(s, False) for l in linie_t for s in l.split()] + [(s, True) for s in akcent.split()]
    if not slowa_t:
        return im.convert("RGB")
    szer_max, margines = 700, 50
    for skala in (1.0, 0.92, 0.84, 0.76, 0.68, 0.6):  # tytuł mieści się nad mikrofonem
        duze_r, male_r = int(170 * skala), int(84 * skala)
        linie, wys = _uklad_tytulu(slowa_t, duze_r, male_r, szer_max)
        if DRUK_Y - 40 + wys <= DRUK_DOL + 30:
            break
    y = int(max(min(DRUK_Y - 40, DRUK_DOL + 30 - wys), OUT_H * 0.3))
    x0 = margines if DRUK_STRONA == "lewa" else OUT_W - margines - szer_max
    obszar = np.asarray(im.convert("L"))[y:y + wys, x0:x0 + szer_max]
    ciemne = obszar.size and float((obszar > 150).mean()) > 0.2
    for l in linie:
        r = l[0][1]
        f = czcionka(DRUK_FONT, r)
        asc = _bbox("ĄŻ", f)
        x = margines if DRUK_STRONA == "lewa" else OUT_W - margines - _szer(" ".join(t for t, _ in l), f)
        for t, _ in l:
            obraz, m = _slowo_druk(t, r, ciemne)
            b = _bbox(t, f)
            im.alpha_composite(obraz, (int(x - m), int(y - m + (b[1] - asc[1]))))
            x += _szer(t, f) + _szer(" ", f)
        y += int((asc[3] - asc[1]) * (1.12 if r > male_r else 1.3)) + 8
    return im.convert("RGB")


def zmontuj(segment, warstwy, cel, zblizenia=(), zamrozenie=0.0, koniec_mowy=None):
    """Kadr 9:16 za twarzą + warstwy stylu (haczyk, grafiki, napisy). Zwraca czystą klatkę na okładkę (BGR)."""
    import cv2
    import numpy as np
    probki, n, fps, W, H = pozycje_twarzy(segment)
    pionowe = W * 16 < H * 9
    szer_kadru = W if pionowe else (int(H * 9 / 16) // 2 * 2)
    wys_kadru = int(W * 16 / 9) // 2 * 2 if pionowe else H
    if not pionowe:  # kamera stoi: jeden kadr ustawiony na medianę położenia twarzy w całym fragmencie
        import numpy as np
        xs = [p[1] for p in probki if p[1] is not None]
        srodek = float(np.median(xs)) if xs else W / 2
        lewe = [int(min(max(srodek - szer_kadru / 2, 0), W - szer_kadru))] * max(1, n)
    else:
        lewe = None
    gora = (H - wys_kadru) // 2 if pionowe else 0
    skala = OUT_W / szer_kadru
    fx = _sciezka_twarzy(probki, n, 1, W / 2)
    fy = _sciezka_twarzy(probki, n, 2, H * 0.35)
    fh = _sciezka_twarzy(probki, n, 3, H * 0.2)
    # klatka na okładkę: największa twarz między 15% a 85% filmu
    kandydaci = [p for p in probki if p[3] and 0.15 * n <= p[0] <= 0.85 * n]
    i_okl = max(kandydaci, key=lambda p: p[3])[0] if kandydaci else n // 3
    _przygotuj(warstwy)
    odsun_od_twarzy(warstwy, fy, fh, gora, skala, fps)
    n_zam = int(round(zamrozenie * fps))
    D = (n + n_zam) / fps
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{OUT_H}", "-r", f"{fps:.5f}", "-i", "-",
        "-i", segment, "-map", "0:v", "-map", "1:a?",
        "-af", f"loudnorm=I=-14:TP=-1.5:LRA=11,apad,afade=t=out:st={max(0, min(D - 0.8, koniec_mowy if koniec_mowy else D)):.3f}:d=0.3",
        "-t", f"{D:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", cel],
        stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(segment)
    i, baza_okl = 0, None
    najlepsza_ocena, baza_usm = 0.0, None
    while True:
        ok, kl = cap.read()
        if not ok:
            break
        if pionowe:
            wyc = kl[gora:gora + wys_kadru, :]
            l = 0
        else:
            l = lewe[min(i, len(lewe) - 1)]
            wyc = kl[:, l:l + szer_kadru]
        klatka = cv2.resize(wyc, (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
        j = min(i, n - 1)
        twarz = ((fx[j] - l) * skala, (fy[j] - gora) * skala, fh[j] * skala)
        if i == i_okl:
            baza_okl = klatka.copy()
        if i % max(1, int(fps / 2)) == 0 and 0.08 * n <= i <= 0.92 * n:  # co 0,5 s: szukanie uśmiechu na okładkę
            ocena = ocena_usmiechu(klatka)
            if ocena > najlepsza_ocena:
                najlepsza_ocena, baza_usm = ocena, klatka.copy()
        z = _zoom(zblizenia, i / fps)
        if z > 1.001:  # zbliżenie z twarzą w górnej części kadru
            cw, ch = OUT_W / z, OUT_H / z
            x0 = min(max(twarz[0] - cw / 2, 0), OUT_W - cw)
            y0 = min(max(twarz[1] - ch * 0.38, 0), OUT_H - ch)
            klatka = cv2.resize(klatka[int(y0):int(y0 + ch), int(x0):int(x0 + cw)], (OUT_W, OUT_H),
                                interpolation=cv2.INTER_LINEAR)
            twarz = ((twarz[0] - x0) * z, (twarz[1] - y0) * z, twarz[2] * z)
        ost = nalozenia(klatka, i / fps, warstwy, twarz)
        ff.stdin.write(ost.tobytes())
        i += 1
    for _ in range(n_zam if i else 0):  # zatrzymana ostatnia klatka – spokojne zakończenie po puencie
        ff.stdin.write(ost.tobytes())
    cap.release()
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg: błąd montażu")
    if baza_usm is not None:
        print(f"[okładka] kadr z uśmiechem (ocena {najlepsza_ocena:.2f})", flush=True)
        return baza_usm
    return baza_okl


# ───────────────────────── Pliki marki z Dysku ─────────────────────────

def pobierz_plik_dysku(file_id, cel):
    r = requests.get(f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media&supportsAllDrives=true",
                     headers={"Authorization": "Bearer " + token()}, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"Dysk {r.status_code} przy pobieraniu brandingu: {r.text[:150]}")
    with open(cel, "wb") as f:
        f.write(r.content)
    return cel


# ───────────────────────── Styl marki: haczyk, napisy frazami, grafiki, okładka ─────────────────────────
# Wzorce: rolki referencyjne A i B („3 Branding”) + Shorty Hannah Fry. Kolory i kroje marki „Marka osobista pod lupą”.

GRANAT = (11, 36, 48)
TURKUS = (12, 84, 108)
POMARANCZ = (240, 150, 12)
KREM = (252, 246, 232)
BIALY = (255, 255, 255)

GRAFIKI = False       # grafiki, haczyk i maskotka – na razie wyłączone (decyzja z 10.12)
ZBLIZENIA = False     # kamera stoi, bez zbliżeń
KOLAZE = True         # wycinanki jak z gazety u dołu ekranu (zdjęcia z Gemini)
MODELE_OBRAZOW = [m for m in [os.environ.get("GEMINI_IMAGE_MODEL", "")] if m] + [
    "gemini-3.1-flash-image", "gemini-3.1-flash-lite-image", "gemini-2.5-flash-image"]
HOOK_S = 3.0          # jak długo widać tytuł-haczyk na początku
NAPISY_Y = 1300       # środek etykiety z napisem (ok. 68% wysokości, jak w rolkach referencyjnych)
NAPIS_ROZMIAR = 116
NAPIS_MAX_ZN = 24     # maks. znaków we frazie (2 linie)

ASSETY = {  # pliki z folderu „3 Branding”
    "logo": "1l62_tRiknL23yUalWVDZafp1Uc4e9q_1",
    "tlo_turkus": "1hg2tcxv87BdeJQR9RmmVMxQ2FTkiKJKp",
    "tlo_bez": "1DdjWo3EUcSQXgrRjh-x9VRtPR5XHsEt8",
    "lupa": "1oNqL_9BJfG9Jp_XOxr__VM4_IWNYZUOq",
    "mozg": "1Ckz9XgjlTXucHqr12LZkz20HyP2An_TV",
    "chico_strach": "1ZbzP6gD9oNcSy_DJXwaDUByMOrNRj4mT",
    "chico_lek": "1b7XtNBfBmTHmcKmwOLv_xe-o88M6LotW",
    "chico_zaskoczenie": "1GA8du4bjaC7C0wXdAS3r5KB8lFCGa_-P",
    "chico_radosc": "1FLA2Mg9a5gxLdQSEhGgUDvdW1-aiNoMZ",
    "chico_podskok": "1M5jm7XQ3bQzB1g3ga_L3K0zkY3-ypvmr",
    "chico_ucieczka": "1BGB665CI1JVbs0p9OErjZ0Nhcwre2nln",
    "chico_smutek": "1H0TJmwPQqZG4yUSsFvKn9Wvtb-aiW3tq",
    "chico_zlosc": "1WMVu0fTYQTOxckruwSu3SpUrFTgsHfIK",
    "chico_zamyslenie": "1rLs3I5ZqdynhoDKIN59ZOPDF3bVW-khq",
    "chico_pewnosc": "19GkK_bjQpqPnjJmzrQHmrAhwZVJ-NMv2",
}
EMOCJE_CHICO = ["strach", "lek", "zaskoczenie", "radosc", "podskok", "ucieczka", "smutek", "zlosc", "zamyslenie", "pewnosc"]
FONTY = {
    "serif": "dmserifdisplay/DMSerifDisplay-Regular.ttf",
    "serif_i": "dmserifdisplay/DMSerifDisplay-Italic.ttf",
    "black": "lato/Lato-Black.ttf",
    "bold": "lato/Lato-Bold.ttf",
    "oswald": "oswald/Oswald%5Bwght%5D.ttf",
    "gruby": "montserrat/Montserrat%5Bwght%5D.ttf",
}
_cache_fontow, _cache_assetow = {}, {}


def czcionka(rodzaj, rozmiar):
    from PIL import ImageFont
    klucz = (rodzaj, int(rozmiar))
    if klucz in _cache_fontow:
        return _cache_fontow[klucz]
    kat = os.path.join(WORK, "czcionki")
    os.makedirs(kat, exist_ok=True)
    sciezka = os.path.join(kat, os.path.basename(FONTY[rodzaj]).replace("%5B", "[").replace("%5D", "]"))
    if not os.path.exists(sciezka) or os.path.getsize(sciezka) < 10000:
        for baza in ("https://raw.githubusercontent.com/google/fonts/main/ofl/", "https://github.com/google/fonts/raw/main/ofl/"):
            try:
                r = requests.get(baza + FONTY[rodzaj], timeout=60)
                if r.status_code == 200 and len(r.content) > 10000:
                    with open(sciezka, "wb") as f:
                        f.write(r.content)
                    break
            except requests.RequestException:
                pass
    f = ImageFont.truetype(sciezka, int(rozmiar))
    if rodzaj in ("oswald", "gruby"):
        try:
            f.set_variation_by_axes([700 if rodzaj == "oswald" else 900])
        except Exception:
            pass
    _cache_fontow[klucz] = f
    return f


def asset(nazwa):
    """Grafika z folderu „3 Branding” (RGBA) albo None, gdy nie da się pobrać."""
    from PIL import Image
    if nazwa in _cache_assetow:
        return _cache_assetow[nazwa]
    sciezka = os.path.join(WORK, f"asset_{nazwa}.png")
    try:
        if not os.path.exists(sciezka):
            pobierz_plik_dysku(ASSETY[nazwa], sciezka)
        im = Image.open(sciezka).convert("RGBA")
    except Exception as e:
        print(f"[ostrzeżenie] grafika {nazwa}: {e}", flush=True)
        im = None
    _cache_assetow[nazwa] = im
    return im


def _bbox(tekst, f):
    from PIL import Image, ImageDraw
    return ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), tekst, font=f)


def _szer(tekst, f):
    b = _bbox(tekst, f)
    return b[2] - b[0]


def _dopasuj(tekst, rodzaj, max_w, rozmiar, minimum=28):
    while rozmiar > minimum and _szer(tekst, czcionka(rodzaj, rozmiar)) > max_w:
        rozmiar -= 2
    return czcionka(rodzaj, rozmiar)


def _zawin(tekst, f, max_w):
    linie, akt = [], ""
    for slowo in tekst.split():
        prob = (akt + " " + slowo).strip()
        if akt and _szer(prob, f) > max_w:
            linie.append(akt)
            akt = slowo
        else:
            akt = prob
    if akt:
        linie.append(akt)
    return linie


def _tekst_srodek(d, cx, cy, tekst, f, kolor):
    x0, y0, x1, y1 = d.textbbox((0, 0), tekst, font=f)
    d.text((cx - (x0 + x1) / 2, cy - (y0 + y1) / 2), tekst, font=f, fill=kolor)


def pedzel(w, h, kolor, ziarno=0):
    """Pociągnięcie pędzlem (postrzępione końce, suche smugi) jak paski w logo i miniaturach."""
    import numpy as np
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(ziarno + 7)
    W, H = int(w), int(h)
    ys = np.arange(H)[:, None]
    xs = np.arange(W)[None, :]
    # górna i dolna krawędź lekko falują
    gora = (rng.normal(0, 1, W // 8 + 2).cumsum() * 0.8)
    dol = (rng.normal(0, 1, W // 8 + 2).cumsum() * 0.8)
    gora = np.interp(np.arange(W), np.linspace(0, W, len(gora)), gora - gora.mean()) + H * 0.06
    dol = np.interp(np.arange(W), np.linspace(0, W, len(dol)), dol - dol.mean()) + H * 0.94
    maska = (ys >= gora[None, :]) & (ys <= dol[None, :])
    # końce: każda „nitka” włosia kończy się gdzie indziej
    nitki = np.interp(np.arange(H), np.linspace(0, H, H // 3 + 2), rng.uniform(0, 1, H // 3 + 2))
    lewy = (0.02 + 0.07 * nitki + 0.03 * rng.uniform(0, 1, H)) * W
    nitki2 = np.interp(np.arange(H), np.linspace(0, H, H // 3 + 2), rng.uniform(0, 1, H // 3 + 2))
    prawy = W - (0.02 + 0.07 * nitki2 + 0.03 * rng.uniform(0, 1, H)) * W
    maska &= (xs >= lewy[:, None]) & (xs <= prawy[:, None])
    alfa = maska.astype(np.float32)
    # suche smugi przy krawędziach
    smugi = rng.uniform(0.75, 1.0, (H, 1)) * np.ones((1, W), np.float32)
    brzeg = np.minimum(xs - lewy[:, None], prawy[:, None] - xs) / (0.12 * W)
    alfa *= np.where(brzeg < 1, np.clip(smugi + brzeg * 0.3, 0, 1), 1.0)
    ziarnko = rng.uniform(0.9, 1.0, (H, W)).astype(np.float32)
    alfa = np.clip(alfa * ziarnko, 0, 1)
    im = Image.fromarray((alfa * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(0.8))
    kol = Image.new("RGBA", (W, H), kolor + (255,))
    kol.putalpha(im)
    # delikatna faktura farby
    tekstura = (rng.uniform(-10, 10, (H // 4 + 1, W // 4 + 1))).repeat(4, 0).repeat(4, 1)[:H, :W]
    arr = np.array(kol).astype(np.float32)
    arr[..., :3] = np.clip(arr[..., :3] + tekstura[..., None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def pasek(tekst, rodzaj, rozmiar, kolor_tekstu, kolor_pedzla, max_w=980, ziarno=0, pad_x=70, pad_y=26):
    """Tekst na pasku pędzla."""
    from PIL import ImageDraw
    f = _dopasuj(tekst, rodzaj, max_w - 2 * pad_x, rozmiar)
    x0, y0, x1, y1 = _bbox(tekst, f)
    w, h = (x1 - x0) + 2 * pad_x, (y1 - y0) + 2 * pad_y
    im = pedzel(w, h, kolor_pedzla, ziarno)
    _tekst_srodek(ImageDraw.Draw(im), w / 2, h / 2, tekst, f, kolor_tekstu)
    return im


def zaokraglony(w, h, kolor, alfa=235, r=24):
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=kolor + (alfa,))
    return im


def pigulka(tekst, wypelniona, max_w=440, h=104):
    """Owalny przycisk jak w infografice z rolki B: kontur biały albo pędzel."""
    from PIL import Image, ImageDraw
    f = _dopasuj(tekst.upper(), "black", max_w - 60, 40, 24)
    if wypelniona:
        im = pedzel(max_w, h, wypelniona[0], hash(tekst) % 97)
        _tekst_srodek(ImageDraw.Draw(im), max_w / 2, h / 2, tekst.upper(), f, wypelniona[1])
        return im
    im = Image.new("RGBA", (max_w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((3, 3, max_w - 4, h - 4), h // 2, fill=GRANAT + (255,), outline=BIALY + (255,), width=5)
    _tekst_srodek(d, max_w / 2, h / 2, tekst.upper(), f, BIALY)
    return im


# ── Warstwy: obraz RGBA z czasem i animacją; składane w zmontuj() klatka po klatce ──

def warstwa(img, x, y, od, do, anim="fade", zaslania=False, **dod):
    return {"img": img, "x": int(x), "y": int(y), "od": od, "do": do, "anim": anim, "zaslania": zaslania, **dod}


def haczyk_warstwy(haczyk, D):
    """Tytuł-pytanie na pasach pędzla na przyciemnionym obrazie (pierwsze ~3 s)."""
    from PIL import Image
    linie = [re.sub(r"[\s,;:…]+$|\.\.\.$", "", l.strip()).strip() for l in (haczyk or {}).get("linie", []) if l and l.strip()][:3]
    linie = [l for l in linie if l]
    akcent = re.sub(r"…|\.\.\.", "", ((haczyk or {}).get("akcent") or "")).strip()
    if not linie and not akcent:
        return []
    koniec = min(HOOK_S, max(1.5, D - 1))
    # linie granatowym szeryfem na jednym kremowym pędzlu; najdłuższa linia największa
    najdl = max(linie, key=len) if linie else ""
    obrazy = []
    for l in linie:
        rozm = 92 if l == najdl else 70
        obrazy.append((l, _dopasuj(l, "serif", 820, rozm)))
    out = []
    if obrazy:
        wys = sum(_bbox(l, f)[3] - _bbox(l, f)[1] + 22 for l, f in obrazy) + 70
        szer = max(_szer(l, f) for l, f in obrazy) + 150
        blok = pedzel(szer, wys, KREM, 3)
        from PIL import ImageDraw
        d = ImageDraw.Draw(blok)
        y = 35
        for l, f in obrazy:
            h = _bbox(l, f)[3] - _bbox(l, f)[1]
            _tekst_srodek(d, szer / 2, y + h / 2, l, f, GRANAT)
            y += h + 22
        blok = blok.rotate(3, expand=True, resample=Image.BICUBIC)
        y0 = int(OUT_H * 0.47 - blok.height / 2)
        out.append(warstwa(blok, (OUT_W - blok.width) / 2, y0, 0.0, koniec, "brak_wejscia", True, ciemno=True))
        y_ak = y0 + blok.height - 40
    else:
        y_ak = int(OUT_H * 0.5)
    if akcent:
        p = pasek(akcent, "serif", 84, KREM, POMARANCZ, 860, 5).rotate(2, expand=True, resample=Image.BICUBIC)
        out.append(warstwa(p, (OUT_W - p.width) / 2 + 30, y_ak, 0.55 if obrazy else 0.0, koniec, "wipe", True,
                           ciemno=not obrazy))
    lupa = asset("lupa")
    if lupa and out:  # lupa serii „pod lupą” przy tytule, jak na miniaturach
        lp = lupa.resize((150, int(150 * lupa.height / lupa.width)), Image.LANCZOS).rotate(-28, expand=True,
                                                                                        resample=Image.BICUBIC)
        x_b = out[0]["x"] + out[0]["img"].width  # nad prawym górnym rogiem tytułu
        out.append(warstwa(lp, min(OUT_W - lp.width - 10, x_b - lp.width // 2), out[0]["y"] - lp.height + 50,
                           0.3, koniec, "pop", True))
    return out


def frazy(slowa, start, koniec):
    """Napisy frazami (do ~24 znaków, 1–2 linie). Zwraca (od, do, słowa) – czasy względem początku Shorta."""
    grupy, g = [], []
    for w in slowa:
        dl = len(" ".join(x["w"] for x in g + [w]))
        if g and (dl > NAPIS_MAX_ZN or w["s"] - g[-1]["e"] > 0.5):
            grupy.append(g)
            g = []
        g.append(w)
        if re.search(r"[.!?…]$", w["w"]) or (re.search(r"[,:;]$", w["w"]) and dl > 10):
            grupy.append(g)
            g = []
    if g:
        grupy.append(g)
    out = []
    for i, g in enumerate(grupy):
        nast = grupy[i + 1][0]["s"] if i + 1 < len(grupy) else koniec
        do = nast if nast - g[-1]["e"] < 0.6 else g[-1]["e"] + 0.25
        out.append((max(0.0, g[0]["s"] - start), max(0.1, do - start), g))
    return out


ZOLTY = (255, 212, 38)

# Napisy drukowane (jak w Shortach Hannah Fry): białe grube wersaliki z cieniem, słowo pojawia się w chwili
# wymówienia, słowa układają się w pionowy blok wyrównany do lewej (na prawo od środka kadru); w każdej grupie
# jedno słowo kluczowe jest duże, reszta mała; po grupie 3–5 słów blok znika i zaczyna się następny.
DRUK_STRONA = "lewa"   # blok po lewej stronie kadru, wyrównany do lewej (po prawej są przyciski YT/IG); albo "prawa"
DRUK_MARGINES = 50    # odstęp od krawędzi kadru
DRUK_Y = 880          # górna krawędź bloku (pod brodą)
DRUK_DOL = 1215       # dolna granica bloku – nad głowicą mikrofonu
DRUK_SZER = 600       # maks. szerokość bloku (słowa nigdy nie wychodzą poza kadr)
DRUK_DUZE = 132
DRUK_MALE = 66
DRUK_FONT = "gruby"   # Montserrat Black – gruby krój
STOP = set("""a aby ale albo ani bo by być był była było co czy dla do go i ich im ja jak jako je jego jej jest
już ją ma mi mnie może mu na nam nas nawet nie nim no o od on ona one oni po pod przez przy się są ta tak także
tam te tego tej ten to tu tutaj tym tę u w we wie z za ze że żeby czyli więc też jeszcze tylko bardzo mam masz""".split())


KOLAZ_PROMPT = ("A single {opis}, cut out from an old printed colour magazine: the photo of it was roughly torn out "
                "of the page by hand closely following the object's own silhouette, so only a VERY THIN, hairline border of "
                "cream-coloured paper (about 1–2 mm, barely visible) with frayed, fibrous, slightly grey torn edges hugs the "
                "object tightly – the cutout has exactly the shape of the object, never a wide margin, rectangle, card, page "
                "or sheet of paper; visible halftone print dots, "
                "slightly faded vintage colours, a few fine paper creases; the object is instantly recognizable in its most "
                "typical view. The torn paper cutout is centered and fully visible with a wide margin, lying flat on a plain "
                "pure white (#FFFFFF) background, no shadow, no other objects, no added captions or headlines.")
KOLAZ_STYL = "gemini"  # "gemini": Gemini rysuje gotowy wydarty wycinek (jak w przykładach Tomka); "obrys": "obrys": przedmiot wydarty z gazety wzdłuż swojego kształtu; "magazyn": prostokątny kawałek; "wycinanka": cięty nożyczkami


def obraz_gemini(opis):
    """Zdjęcie obiektu na białym tle z Gemini (PNG w bajtach) albo None."""
    import base64
    klucz = os.environ.get("GEMINI_API_KEY")
    if not klucz:
        print("[kolaż] brak GEMINI_API_KEY – wycinanki pominięte", flush=True)
        return None
    for model in MODELE_OBRAZOW:
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                              headers={"x-goog-api-key": klucz, "content-type": "application/json"}, timeout=180,
                              data=json.dumps({"contents": [{"parts": [{"text": KOLAZ_PROMPT.format(opis=opis)}]}],
                                               "generationConfig": {"responseModalities": ["IMAGE"],
                                                                    "imageConfig": {"aspectRatio": "1:1"}}}))
            if r.status_code != 200:
                print(f"[kolaż] {model}: {r.status_code} {r.text[:160]}", flush=True)
                continue
            for c in r.json().get("candidates", []):
                for p in (c.get("content") or {}).get("parts", []):
                    d = p.get("inlineData") or p.get("inline_data")
                    if d and d.get("data"):
                        return base64.b64decode(d["data"])
            print(f"[kolaż] {model}: brak obrazu w odpowiedzi", flush=True)
        except Exception as e:
            print(f"[kolaż] {model}: {e}", flush=True)
    return None


def wycinanka(png, ziarno=0, max_w=760, max_h=680):
    """Obiekt wycięty z białego tła, z białym postrzępionym brzegiem papieru, cieniem i lekkim obrotem (RGBA)."""
    import io
    import numpy as np
    import cv2
    from PIL import Image
    rng = np.random.default_rng(ziarno)
    im = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
    h, w = im.shape[:2]
    jasne = (im.min(axis=2) > 232).astype(np.uint8)
    tlo = np.zeros((h + 2, w + 2), np.uint8)
    zalew = jasne.copy()
    for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)]:
        if zalew[y, x] == 1:
            cv2.floodFill(zalew, tlo, (x, y), 2)
    obiekt = (zalew != 2).astype(np.uint8)
    obiekt = cv2.morphologyEx(obiekt, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(obiekt)
    if n <= 1:
        return None
    duze = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.02 * h * w]
    obiekt = np.isin(lab, duze).astype(np.uint8) if duze else (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
    if obiekt.sum() < 0.03 * h * w or obiekt.sum() > 0.8 * h * w:  # pusto albo scena bez tła – nierozpoznawalne
        return None
    # postrzępiony brzeg papieru: odległość od obiektu + szum
    pad = 40
    obiekt = np.pad(obiekt, pad)
    im = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
    H, W = obiekt.shape
    odl = cv2.distanceTransform((1 - obiekt).astype(np.uint8), cv2.DIST_L2, 5)
    szum = cv2.GaussianBlur(rng.uniform(0, 1, (H // 6 + 1, W // 6 + 1)).astype(np.float32), (0, 0), 1.2)
    szum = cv2.resize(szum, (W, H))
    drobny = rng.uniform(0, 1, (H, W)).astype(np.float32)
    brzeg = (odl < 16 + 12 * szum + 3 * drobny).astype(np.float32)  # wyraźny biały brzeg odcina obiekt od tła
    papier = np.dstack([np.full((H, W), c, np.float32) for c in (250, 248, 243)])
    rgb = np.where(obiekt[..., None] == 1, im.astype(np.float32), papier)
    alfa = np.clip(brzeg + obiekt, 0, 1)
    ys, xs = np.where(alfa > 0)
    rgb, alfa = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1], alfa[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    wyc = Image.fromarray(np.dstack([rgb, alfa * 255]).astype(np.uint8), "RGBA")
    skala = min(max_w / wyc.width, max_h / wyc.height)
    wyc = wyc.resize((int(wyc.width * skala), int(wyc.height * skala)), Image.LANCZOS)
    wyc = wyc.rotate(float(rng.uniform(-7, 7)), expand=True, resample=Image.BICUBIC)
    # cień pod wycinanką
    from PIL import ImageFilter
    cien = Image.new("RGBA", (wyc.width + 60, wyc.height + 60), (0, 0, 0, 0))
    a = wyc.getchannel("A").point(lambda v: int(v * 0.6))
    cien.paste(Image.new("RGBA", wyc.size, (0, 0, 0, 255)), (34, 38), a)
    cien = cien.filter(ImageFilter.GaussianBlur(12))
    cien.alpha_composite(wyc, (20, 20))
    return cien


def _poszarpana_linia(rng, n, amp):
    """1D profil darcia: kilka oktaw szumu (px)."""
    import numpy as np
    x = np.zeros(n)
    for okt, a in ((max(4, n // 60), 1.0), (max(8, n // 18), 0.45), (max(16, n // 5), 0.2)):
        k = rng.uniform(-1, 1, okt + 1)
        x += a * np.interp(np.linspace(0, okt, n), np.arange(okt + 1), k)
    return x * amp


def wydarta(png, ziarno=0, max_w=640, max_h=600):
    """Kawałek zdjęcia wydarty z kolorowego magazynu: nieregularne, postrzępione brzegi z białym włóknem
    papieru, raster druku, lekko wyblakłe kolory, czasem pasek taśmy, obrót i cień (RGBA)."""
    import io
    import numpy as np
    import cv2
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(ziarno + 7)
    im = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
    h0, w0 = im.shape[:2]
    if h0 < 200 or w0 < 200:
        return None
    # wycinek zdjęcia: obcinamy losowo 3–12% z każdej strony (przedmiot jest w środku)
    l, r = int(w0 * rng.uniform(0.03, 0.12)), int(w0 * (1 - rng.uniform(0.03, 0.12)))
    t, b = int(h0 * rng.uniform(0.03, 0.12)), int(h0 * (1 - rng.uniform(0.03, 0.12)))
    im = im[t:b, l:r]
    skala = min(max_w / im.shape[1], max_h / im.shape[0])
    im = cv2.resize(im, (int(im.shape[1] * skala), int(im.shape[0] * skala)), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    # druk: lekko wyblakłe, ciepłe kolory + raster + ziarno
    f = im.astype(np.float32)
    szary = f.mean(axis=2, keepdims=True)
    f = 0.85 * f + 0.15 * szary
    f = f * 0.92 + np.array([18, 14, 6], np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    raster = (np.sin(xx * 0.85 + yy * 0.85) * np.sin(xx * 0.85 - yy * 0.85))[..., None]
    f = f * (1 - 0.045 + 0.045 * raster) + rng.normal(0, 5, (h, w, 1)).astype(np.float32)
    foto = np.clip(f, 0, 255).astype(np.uint8)
    # kształt: czworobok z lekko przesuniętymi narożnikami + postrzępione krawędzie
    pad = 40
    H, W = h + 2 * pad, w + 2 * pad
    rogi = np.array([[pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]], np.float32)
    rogi += rng.uniform(-1, 1, (4, 2)).astype(np.float32) * [w * 0.035, h * 0.035]
    rogi[:, 0] = np.clip(rogi[:, 0], pad, pad + w)
    rogi[:, 1] = np.clip(rogi[:, 1], pad, pad + h)

    rant_w = rng.uniform(4, 20, 4)  # szerokość białego rantu różna na każdej krawędzi

    def obrys(rozrzut, przes):
        pkt = []
        for i in range(4):
            a, c = rogi[i], rogi[(i + 1) % 4]
            n = int(np.hypot(*(c - a))) // 3 + 2
            nrm = np.array([-(c - a)[1], (c - a)[0]]) / (np.hypot(*(c - a)) + 1e-6)
            prof = _poszarpana_linia(rng, n, rozrzut) + (przes * rant_w[i] if przes else 0)
            for j in range(n):
                pkt.append(a + (c - a) * j / n + nrm * prof[j])
        return np.array(pkt, np.int32)
    maska_f = np.zeros((H, W), np.uint8)
    cv2.fillPoly(maska_f, [obrys(9, 0)], 255, cv2.LINE_AA)       # zadrukowana część
    maska_p = np.zeros((H, W), np.uint8)
    cv2.fillPoly(maska_p, [obrys(11, -1)], 255, cv2.LINE_AA)     # biały rant wydartego papieru (wystaje)
    maska_p = np.maximum(maska_p, maska_f)
    wlokna = (rng.uniform(0, 1, (H, W)) > 0.55).astype(np.uint8) * 255
    rant = cv2.subtract(maska_p, maska_f)
    rant_k = cv2.erode(rant, np.ones((2, 2), np.uint8))
    maska_p = np.where((rant > 0) & (rant_k == 0), np.minimum(maska_p, wlokna), maska_p)  # włókna na zewnątrz
    maska_p = cv2.GaussianBlur(maska_p, (3, 3), 0)
    papier = np.empty((H, W, 3), np.uint8)
    papier[:] = (247, 244, 236)
    papier = np.clip(papier.astype(np.int16) - rng.integers(0, 10, (H, W, 1)), 0, 255).astype(np.uint8)
    pelne = papier.copy()
    pelne[pad:pad + h, pad:pad + w] = foto
    a = (maska_f.astype(np.float32) / 255)[..., None]
    rgb = (pelne * a + papier * (1 - a)).astype(np.uint8)
    wyc = Image.fromarray(np.dstack([rgb, maska_p]), "RGBA")
    # taśma (w co drugim): półprzezroczysty pasek na górnej krawędzi
    if rng.uniform() < 0.6:
        tw_, th_ = int(w * rng.uniform(0.28, 0.4)), 46
        tas = Image.new("RGBA", (tw_, th_), (236, 228, 205, 150))
        ta = np.array(tas)
        for x0 in (0, tw_ - 1):  # ząbkowane końce
            for yy_ in range(th_):
                d = int(abs(_poszarpana_linia(rng, 1, 1)[0]) * 5)
                if x0 == 0:
                    ta[yy_, :d, 3] = 0
                else:
                    ta[yy_, tw_ - d:, 3] = 0
        tas = Image.fromarray(ta).rotate(float(rng.uniform(-12, 12)), expand=True, resample=Image.BICUBIC)
        wyc.alpha_composite(tas, (int(pad + w * rng.uniform(0.2, 0.5)), max(0, pad - tas.height // 2)))
    ys, xs = np.where(np.array(wyc.getchannel("A")) > 0)
    wyc = wyc.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    wyc = wyc.rotate(float(rng.uniform(-6, 6)), expand=True, resample=Image.BICUBIC)
    cien = Image.new("RGBA", (wyc.width + 60, wyc.height + 60), (0, 0, 0, 0))
    a_ = wyc.getchannel("A").point(lambda v: int(v * 0.55))
    cien.paste(Image.new("RGBA", wyc.size, (0, 0, 0, 255)), (30, 36), a_)
    cien = cien.filter(ImageFilter.GaussianBlur(11))
    cien.alpha_composite(wyc, (20, 20))
    return cien


def _maska_obiektu(im):
    """Maska przedmiotu na białym tle (uint8 0/1) albo None, gdy pusto lub to cała scena."""
    import numpy as np
    import cv2
    h, w = im.shape[:2]
    zalew = (im.min(axis=2) > 232).astype(np.uint8)
    tlo = np.zeros((h + 2, w + 2), np.uint8)
    for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)]:
        if zalew[y, x] == 1:
            cv2.floodFill(zalew, tlo, (x, y), 2)
    obiekt = (zalew != 2).astype(np.uint8)
    obiekt = cv2.morphologyEx(obiekt, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(obiekt)
    if n <= 1:
        return None
    duze = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.02 * h * w]
    obiekt = np.isin(lab, duze).astype(np.uint8) if duze else (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
    if obiekt.sum() < 0.03 * h * w or obiekt.sum() > 0.8 * h * w:
        return None
    return obiekt


def wydarta_obrys(png, ziarno=0, max_bok=1000):
    """Przedmiot wydarty z gazety wzdłuż swojego kształtu: zdjęcie z rastrem druku, wokół nieregularny biały
    rant papieru z szarym, włóknistym brzegiem darcia (piłka – okrągły, sofa – w kształcie sofy), cień (RGBA)."""
    import io
    import numpy as np
    import cv2
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(ziarno + 11)
    im = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
    obiekt = _maska_obiektu(im)
    if obiekt is None:
        return None
    ys, xs = np.where(obiekt)
    pad = 90
    y0, y1 = max(0, ys.min() - pad), min(im.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(im.shape[1], xs.max() + pad)
    im, obiekt = im[y0:y1, x0:x1], obiekt[y0:y1, x0:x1]
    im = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
    obiekt = np.pad(obiekt, pad)
    sk = min(1.0, max_bok / max(im.shape[:2]))
    if sk < 1:
        im = cv2.resize(im, (int(im.shape[1] * sk), int(im.shape[0] * sk)), interpolation=cv2.INTER_AREA)
        obiekt = cv2.resize(obiekt, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    H, W = obiekt.shape
    # druk: lekko wyblakłe ciepłe kolory + delikatny raster + ziarno
    f = im.astype(np.float32)
    f = 0.88 * f + 0.12 * f.mean(axis=2, keepdims=True)
    f = f * 0.94 + np.array([12, 9, 4], np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    raster = (np.sin(xx * 0.85 + yy * 0.85) * np.sin(xx * 0.85 - yy * 0.85))[..., None]
    f = f * (1 - 0.035 + 0.035 * raster) + rng.normal(0, 4, (H, W, 1)).astype(np.float32)
    foto = np.clip(f, 0, 255).astype(np.uint8)
    # rant: obrys domknięty (mostki w zagłębieniach, np. między nogami sofy), szerokość zmienna wzdłuż brzegu
    k = max(15, int(min(H, W) * 0.08)) | 1
    zamk = cv2.morphologyEx(obiekt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    odl = cv2.distanceTransform((1 - zamk).astype(np.uint8), cv2.DIST_L2, 5)
    sz = cv2.resize(cv2.GaussianBlur(rng.uniform(0, 1, (H // 40 + 2, W // 40 + 2)).astype(np.float32), (0, 0), 1.0),
                    (W, H), interpolation=cv2.INTER_CUBIC)
    sr = cv2.resize(rng.uniform(0, 1, (H // 5 + 2, W // 5 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    sm = cv2.resize(rng.uniform(0, 1, (H // 14 + 2, W // 14 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    dr = rng.uniform(0, 1, (H, W)).astype(np.float32)
    baza = max(10.0, min(H, W) * 0.025)
    R = baza * 0.8 + baza * 2.6 * sz + baza * 0.9 * sm + 10 * sr + 2 * dr  # promień rantu: nierówny, poszarpany
    papier_m = (odl < R).astype(np.float32)
    brzeg = ((odl < R) & (odl > R - 3 - 9 * sr * sm)).astype(np.float32)  # szary, włóknisty pasek darcia
    wlokna = ((odl >= R) & (odl < R + 3) & (dr > 0.6)).astype(np.float32)
    alfa = np.clip(papier_m + wlokna * 0.7 + obiekt, 0, 1)
    alfa = cv2.GaussianBlur(alfa, (3, 3), 0)
    papier = np.dstack([np.full((H, W), c, np.float32) for c in (249, 247, 241)]) - (dr * 8)[..., None]
    szary = np.dstack([np.full((H, W), c, np.float32) for c in (196, 194, 188)]) + (dr * 30 - 15)[..., None]
    rgb = papier * (1 - np.maximum(brzeg, wlokna)[..., None]) + szary * np.maximum(brzeg, wlokna)[..., None]
    mo = cv2.GaussianBlur(obiekt.astype(np.float32), (3, 3), 0)[..., None]
    rgb = foto * mo + rgb * (1 - mo)
    wyc = np.dstack([np.clip(rgb, 0, 255), alfa * 255]).astype(np.uint8)
    ys, xs = np.where(alfa > 0.02)
    wyc = Image.fromarray(wyc[ys.min():ys.max() + 1, xs.min():xs.max() + 1], "RGBA")
    wyc = wyc.rotate(float(rng.uniform(-6, 6)), expand=True, resample=Image.BICUBIC)
    cien = Image.new("RGBA", (wyc.width + 60, wyc.height + 60), (0, 0, 0, 0))
    a_ = wyc.getchannel("A").point(lambda v: int(v * 0.5))
    cien.paste(Image.new("RGBA", wyc.size, (0, 0, 0, 255)), (30, 36), a_)
    cien = cien.filter(ImageFilter.GaussianBlur(11))
    cien.alpha_composite(wyc, (20, 20))
    return cien


def wycinek_gemini(png, ziarno=0):
    """Gotowy wycinek z Gemini (wydarty z gazety, na białym tle): usuwa białe tło od brzegów obrazu (rant papieru jest
    kremowy/szary, więc zostaje), dodaje lekki obrót i cień (RGBA). Obraz z przezroczystością bierze tak, jak jest."""
    import io
    import numpy as np
    import cv2
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(ziarno + 3)
    src = Image.open(io.BytesIO(png))
    if src.mode in ("RGBA", "LA") and np.array(src.getchannel("A")).min() < 10:
        rgba = np.array(src.convert("RGBA"))
        rgb, alfa = rgba[..., :3], rgba[..., 3].astype(np.float32) / 255
    else:
        rgb = np.array(src.convert("RGB"))
        h, w = rgb.shape[:2]
        mn, mx = rgb.min(axis=2).astype(np.int16), rgb.max(axis=2).astype(np.int16)
        zalew = ((mn > 244) & (mx - mn < 10)).astype(np.uint8)
        m = np.zeros((h + 2, w + 2), np.uint8)
        brzegi = [(x, y) for x in range(0, w, max(1, w // 16)) for y in (0, h - 1)] + \
                 [(x, y) for y in range(0, h, max(1, h // 16)) for x in (0, w - 1)]
        for x, y in brzegi:
            if zalew[y, x] == 1:
                cv2.floodFill(zalew, m, (x, y), 2)
        obiekt = cv2.morphologyEx((zalew != 2).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(obiekt)
        if n <= 1:
            return None
        duze = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.01 * h * w]
        alfa = cv2.GaussianBlur(np.isin(lab, duze).astype(np.float32), (3, 3), 0)
    h, w = alfa.shape
    if not (0.03 * h * w < (alfa > 0.5).sum() < 0.85 * h * w):  # pusto albo cały obraz (brak białego tła)
        return None
    # odrzuć „kartkę”: prostokątny kawałek papieru z dużym białym marginesem zamiast darcia po kształcie
    mb = (alfa > 0.5).astype(np.uint8)
    kont, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if kont:
        rr = cv2.minAreaRect(max(kont, key=cv2.contourArea))
        wypeln = mb.sum() / max(1.0, rr[1][0] * rr[1][1])
        mn_, mx_ = rgb.min(axis=2).astype(np.int16), rgb.max(axis=2).astype(np.int16)
        papier = float(((mn_ > 205) & (mx_ - mn_ < 30) & (mb > 0)).sum()) / mb.sum()
        if (wypeln > 0.85 and papier > 0.3) or papier > 0.45:
            print(f"[kolaż] odrzucony wycinek-kartka (wypełnienie {wypeln:.2f}, papier {papier:.2f})", flush=True)
            return None
    ys, xs = np.where(alfa > 0.05)
    rgb, alfa = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1], alfa[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    wyc = Image.fromarray(np.dstack([rgb, (alfa * 255).astype(np.uint8)]), "RGBA")
    if max(wyc.size) > 1400:
        sk = 1400 / max(wyc.size)
        wyc = wyc.resize((int(wyc.width * sk), int(wyc.height * sk)), Image.LANCZOS)
    # grubość rantu papieru: papier połączony z brzegiem wycinka / obwód (w % dłuższego boku)
    grub = 0.0
    mb = (alfa > 0.5).astype(np.uint8)
    kont, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if kont:
        mn_, mx_ = rgb.min(axis=2).astype(np.int16), rgb.max(axis=2).astype(np.int16)
        pap = ((mn_ > 200) & (mx_ - mn_ < 40) & (mb > 0)).astype(np.uint8)
        kraw = (mb - cv2.erode(mb, np.ones((3, 3), np.uint8))) > 0
        _, lab = cv2.connectedComponents(pap)
        ids = [i for i in np.unique(lab[kraw & (pap > 0)]) if i]
        obw = cv2.arcLength(max(kont, key=cv2.contourArea), True)
        grub = float(np.isin(lab, ids).sum()) / max(1.0, obw) / max(mb.shape) * 100
    wyc = wyc.rotate(float(rng.uniform(-10, 10)), expand=True, resample=Image.BICUBIC)
    cien = Image.new("RGBA", (wyc.width + 60, wyc.height + 60), (0, 0, 0, 0))
    cien.info["grub"] = grub
    a_ = wyc.getchannel("A").point(lambda v: int(v * 0.45))
    cien.paste(Image.new("RGBA", wyc.size, (0, 0, 0, 255)), (30, 36), a_)
    cien = cien.filter(ImageFilter.GaussianBlur(12))
    cien.alpha_composite(wyc, (20, 20))
    return cien


def _miejsce_kolazu(wyc, rnd, unikaj=()):
    """Losowe miejsce u dołu kadru (lewa / środek / prawa) i wielkość 30–40% powierzchni ekranu, ale bez zasłaniania
    twarzy (nad DRUK_Y) i napisów (lewa kolumna DRUK_Y–DRUK_DOL): gdy przedmiot się nie mieści, jest tak duży,
    jak pozwala wolne miejsce. Zwraca (obraz, x, y, poz)."""
    from PIL import Image
    poz = rnd.choice([p for p in ["lewa", "srodek", "prawa"] if p not in unikaj] or ["lewa", "srodek", "prawa"])
    cel = rnd.uniform(0.30, 0.40) * OUT_W * OUT_H
    sk_cel = (cel / (wyc.width * wyc.height)) ** 0.5
    nizej = DRUK_DOL - 40                                   # pod napisami: cała szerokość
    sk_dol = min((OUT_W + 50) / wyc.width, (OUT_H + 60 - nizej) / wyc.height)
    obok_x = DRUK_MARGINES + DRUK_SZER + 10                 # z prawej obok napisów: wyżej, do brody
    sk_bok = min((OUT_W + 25 - obok_x) / wyc.width, (OUT_H + 60 - DRUK_Y - 10) / wyc.height)
    if poz == "prawa" and sk_bok > sk_dol:
        gora, skala = DRUK_Y + 10, min(sk_cel, sk_bok)
    else:
        gora, skala = nizej, min(sk_cel, sk_dol)
    wyc = wyc.resize((max(1, int(wyc.width * skala)), max(1, int(wyc.height * skala))), Image.LANCZOS)
    if poz == "lewa":
        x = -25
    elif poz == "prawa":
        x = OUT_W - wyc.width + 25
    else:
        x = (OUT_W - wyc.width) // 2
    x = int(min(max(x, -25), OUT_W - wyc.width + 25)) if wyc.width <= OUT_W + 50 else (OUT_W - wyc.width) // 2
    y = max(gora, OUT_H - wyc.height + 60)
    return wyc, x, y, poz


KOLAZE_DOD = {
    "name": "zapisz_kolaze",
    "description": "Propozycje wycinków z gazety do Shorta.",
    "input_schema": {"type": "object", "properties": {"kolaze": {"type": "array", "items": {"type": "object", "properties": {
        "kotwica": {"type": "string"}, "prompt_en": {"type": "string"}, "wprost": {"type": "boolean"}},
        "required": ["kotwica", "prompt_en", "wprost"]}}},
        "required": ["kolaze"]}}


def dobierz_kolaze(f, D, ile):
    """Dodatkowe propozycje wycinków dla gotowego fragmentu, gdy z wyboru fragmentów jest ich za mało."""
    try:
        zd = zdania(f["slowa"])
        linie = [f"{f['slowa'][z[0]]['s'] - f['start']:5.1f} s: " + " ".join(f["slowa"][i]["w"] for i in z) for z in zd]
        prompt = (f"Short trwa {D:.0f} s. Wypisz rzeczy, które pokażemy jako zdjęcie wydarte z gazety w chwili, gdy o "
                  f"nich mowa.\n1) OBOWIĄZKOWO każdy konkretny przedmiot, markę, produkt, zwierzę, jedzenie albo znany "
                  f"obiekt NAZWANY WPROST w tekście – każdy osobno, także gdy kilka pada w jednym zdaniu (np. „Ikea, "
                  f"Coca-Cola” → sofa z Ikei i butelka Coca-Coli) – z \"wprost\": true; marka → jej najbardziej znany "
                  f"produkt.\n2) Dodatkowo przedmioty-symbole (\"wprost\": false) tam, gdzie przez ok. 10 s nic nie pada "
                  f"wprost (np. czas → stoper, pieniądze → monety, pomysł → żarówka), tak by średnio była jedna grafika "
                  f"na 10 s (łącznie ok. {ile}).\nTYLKO pojedyncze, konkretne rzeczy rozpoznawalne po kształcie; NIGDY "
                  f"sceny, krajobrazy, tłum, abstrakcje. \"kotwica\": 1–4 kolejne słowa DOSŁOWNIE z tekstu (to słowo, "
                  f"które nazywa rzecz), \"prompt_en\": krótki angielski opis jednego obiektu. Odpowiedz narzędziem "
                  f"zapisz_kolaze.\n"
                  + (f"\nUWAGI OSOBY AKCEPTUJĄCEJ (najważniejsze – jeśli dotyczą grafik, zastosuj je dokładnie: dodaj, "
                     f"usuń albo zamień wskazane rzeczy; gdy każą zrezygnować z grafik, zwróć pustą listę): {f['uwagi']}\n"
                     if f.get("uwagi") else "") + "\n" + "\n".join(linie))
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=180, headers={
            "x-api-key": os.environ["CLAUDE_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"},
            data=json.dumps({"model": MODEL_CLAUDE, "max_tokens": 3000, "tools": [KOLAZE_DOD],
                             "tool_choice": {"type": "auto"}, "messages": [{"role": "user", "content": prompt}]}))
        if r.status_code != 200:
            print(f"[kolaż] Claude {r.status_code}: {r.text[:160]}", flush=True)
            return []
        wej = next((b.get("input") for b in r.json().get("content", []) if b.get("type") == "tool_use"), None) or {}
        lista = wej.get("kolaze") or []
        if isinstance(lista, str):
            lista = json.loads(lista)
        return [k for k in lista if isinstance(k, dict)]
    except Exception as e:
        print(f"[kolaż] dobieranie: {e}", flush=True)
        return []


def kolaze_warstwy(f, D):
    """Wycinanki w chwili, gdy pada słowo-kotwica: średnio jedna na 10 s, rozłożone równo;
    wjeżdżają losowo z lewej, z prawej, od dołu albo opadają z góry; stają u dołu z lewej, na środku lub z prawej."""
    import random
    ile = max(1, int(round(D / 10)))  # średnio jedna grafika na 10 s
    kand = []  # (od, k)

    def dodaj(lista):
        for k in lista:
            t = czas_kotwicy(k.get("kotwica"), f["slowa"])
            if t is None or not (k.get("prompt_en") or "").strip():
                print(f"[kolaż] pominięty (nie znaleziono cytatu): {k.get('kotwica')}", flush=True)
                continue
            od = max(t - f["start"] - 0.1, 1.0)
            if od > D - 2.5:
                continue
            norm = lambda x: re.sub(r"\W+", " ", (x or "").lower()).strip()
            podobny = [c for c in kand if abs(od - c[0]) < 0.6 and (norm(c[1].get("kotwica")) == norm(k.get("kotwica"))
                       or norm(c[1].get("prompt_en")) == norm(k.get("prompt_en")))]
            if podobny:  # ta sama rzecz w tej samej chwili – zostaw wersję „wprost”
                if k.get("wprost") and not podobny[0][1].get("wprost"):
                    kand[kand.index(podobny[0])] = (od, k)
                continue
            kand.append((od, k))
    dodaj(f.get("kolaze") or [])
    dodaj(dobierz_kolaze(f, D, ile + 1))  # zawsze: wszystkie rzeczy nazwane wprost w ostatecznym fragmencie
    kand.sort(key=lambda x: x[0])
    rnd = random.Random(sum(map(ord, f.get("tytul", ""))))
    styl = {"gemini": wycinek_gemini, "obrys": wydarta_obrys, "magazyn": wydarta}.get(KOLAZ_STYL, wycinanka)
    WIDOKI = ["front view", "three-quarter view from the left", "three-quarter view from the right",
              "seen slightly from above", "slightly tilted side view"]

    def obraz(k, nr):
        """Do 3 prób Gemini; bierze wycinek z cienkim rantem (≤1,8%), inaczej najcieńszy z prób (≤2,6%)."""
        najl = None
        for proba in range(3):
            opis = k["prompt_en"].strip() + ", " + rnd.choice(WIDOKI)
            png = obraz_gemini(opis if proba < 2 else "a simple iconic " + opis)
            wyc = styl(png, nr * 7 + proba) if png else None
            if wyc is None:
                continue
            g = wyc.info.get("grub", 0.0)
            if g <= 1.8:
                return wyc
            print(f"[kolaż] za gruby margines ({g:.1f}%), ponawiam: {k['prompt_en']}", flush=True)
            if najl is None or g < najl[0]:
                najl = (g, wyc)
        return najl[1] if najl and najl[0] <= 2.6 else None

    # 1) obowiązkowo wszystko, co pada wprost (kolejne co najmniej 1 s po sobie – mogą na siebie nachodzić)
    plan = []
    for od, k in kand:
        if k.get("wprost"):
            if plan and od - plan[-1][0] < 1.0:
                od = plan[-1][0] + 1.0
            if od <= D - 2.5:
                plan.append((od, k))
    # 2) symbole w lukach, tak by średnio była jedna grafika na 10 s
    for n in range(ile):
        cel = D * (n + 1) / (ile + 1)
        if any(abs(p[0] - cel) < 4.0 for p in plan):
            continue
        wolne = sorted([c for c in kand if not c[1].get("wprost") and all(abs(c[0] - p[0]) >= 4.0 for p in plan)],
                       key=lambda c: abs(c[0] - cel))
        if wolne and abs(wolne[0][0] - cel) < 5.0:
            plan.append(wolne[0])
    plan.sort(key=lambda x: x[0])
    gotowe = []
    for od, k in plan:
        wyc = obraz(k, len(gotowe))
        if wyc is None:
            print(f"[kolaż] pominięty (brak dobrego obrazu): {k['prompt_en']}", flush=True)
            continue
        gotowe.append((od, k, wyc))
    strony = [rnd.choice(["dol", "lewa", "prawa", "gora"]) for _ in gotowe]
    out = []
    for nr, (od, k, wyc) in enumerate(gotowe):
        do = min(od + 3.6, D - 0.3)
        strona = strony[nr]
        if KOLAZ_STYL in ("gemini", "obrys"):
            zajete = {o["poz"] for o in out if o["do"] > od}  # nachodzące grafiki – w innym miejscu
            wyc, x, y, poz = _miejsce_kolazu(wyc, rnd, zajete)
        else:
            poz = "srodek"
            x = {"dol": int((OUT_W - wyc.width) / 2 - 60), "lewa": -30}.get(strona, OUT_W - wyc.width + 30)
            y = max(DRUK_DOL - 40, OUT_H - wyc.height + 60)
        anim = {"dol": "z_dolu", "gora": "z_gory"}.get(strona, "z_boku")
        lay = warstwa(wyc, x, y, od, do, anim)
        lay["strona"] = strona
        lay["poz"] = poz
        lay["bez_wej"] = lay["bez_wyj"] = True
        out.append(lay)
        print(f"[kolaż] {od:.1f}–{do:.1f} s (wjazd {strona}, {poz}, {wyc.width}x{wyc.height}): {k['prompt_en']}", flush=True)
    return out


def _slowo_druk(tekst, rozmiar, ciemne=False):
    """Słowo wersalikami: białe z miękkim cieniem (na ciemne tło) albo granatowe z jasną poświatą (na jasne tło)."""
    from PIL import Image, ImageDraw, ImageFilter
    f = czcionka(DRUK_FONT, rozmiar)
    b = _bbox(tekst, f)
    m = 20
    im = Image.new("RGBA", (b[2] - b[0] + 2 * m, b[3] - b[1] + 2 * m), (0, 0, 0, 0))
    if ciemne:
        ImageDraw.Draw(im).text((m - b[0], m - b[1]), tekst, font=f, fill=(255, 255, 255, 90))
        im = im.filter(ImageFilter.GaussianBlur(7))
        ImageDraw.Draw(im).text((m - b[0], m - b[1]), tekst, font=f, fill=GRANAT + (255,))
    else:
        ImageDraw.Draw(im).text((m - b[0] + 2, m - b[1] + 4), tekst, font=f, fill=(0, 0, 0, 120))
        im = im.filter(ImageFilter.GaussianBlur(6))
        ImageDraw.Draw(im).text((m - b[0], m - b[1]), tekst, font=f, fill=BIALY + (255,))
    return im, m


def _uklad_druk(g):
    """Układ grupy słów: lista linii [(indeks, TEKST, rozmiar)] i wysokość bloku w px."""
    teksty = [re.sub(r"[^\w%+\-–?!]", "", w["w"]).upper() or w["w"].upper() for w in g]
    czyste = [re.sub(r"[^\w]", "", w["w"]).lower() for w in g]
    # słowo kluczowe: liczba albo pierwsze słowo treściowe (≥ 4 litery, spoza listy krótkich słów)
    duze = next((i for i, c in enumerate(czyste) if any(ch.isdigit() for ch in c)), None)
    if duze is None:
        duze = next((i for i, c in enumerate(czyste) if len(c) >= 4 and c not in STOP), None)
    if duze is None:
        duze = max(range(len(g)), key=lambda i: len(czyste[i]))
    linie, akt = [], []
    for i, t in enumerate(teksty):
        if i == duze:
            if akt:
                linie.append(akt)
                akt = []
            rozm = DRUK_DUZE
            while rozm > 70 and _szer(t, czcionka(DRUK_FONT, rozm)) > DRUK_SZER:
                rozm -= 4
            linie.append([(i, t, rozm)])
        else:
            prob = " ".join(x[1] for x in akt + [(i, t, 0)])
            if akt and _szer(prob, czcionka(DRUK_FONT, DRUK_MALE)) > DRUK_SZER:
                linie.append(akt)
                akt = []
            rozm_m = DRUK_MALE
            while rozm_m > 40 and _szer(t, czcionka(DRUK_FONT, rozm_m)) > DRUK_SZER:
                rozm_m -= 4
            akt.append((i, t, rozm_m))
    if akt:
        linie.append(akt)
    wys = 0
    for l in linie:
        rozm = min(r for _, _, r in l)
        asc = _bbox("ĄŻ", czcionka(DRUK_FONT, rozm))
        wys += int((asc[3] - asc[1]) * (1.12 if rozm > DRUK_MALE else 1.3)) + 6
    return linie, wys


def napisy_druk(slowa, start, koniec, D):
    grupy, g = [], []
    for i, w in enumerate(slowa):
        if g and (len(g) >= 5 or w["s"] - g[-1]["e"] > 0.45 or re.search(r"[.!?…]$", g[-1]["w"])
                  or (re.search(r"[,:;]$", g[-1]["w"]) and len(g) >= 2)):
            grupy.append(g)
            g = []
        g.append(w)
    if g:
        grupy.append(g)
    # blok musi się zmieścić między brodą a mikrofonem – za wysoką grupę dzielimy na kolejne bloki
    podzielone = []
    for g in grupy:
        while g:
            k = len(g)
            while k > 1 and _uklad_druk(g[:k])[1] > DRUK_DOL - DRUK_Y:
                k -= 1
            podzielone.append(g[:k])
            g = g[k:]
    grupy = podzielone
    out = []
    for gi, g in enumerate(grupy):
        linie, _ = _uklad_druk(g)
        koniec_g = grupy[gi + 1][0]["s"] if gi + 1 < len(grupy) else koniec
        koniec_g = min(koniec_g if koniec_g - g[-1]["e"] < 0.7 else g[-1]["e"] + 0.5, koniec) - start
        y = DRUK_Y
        stan = {"boxy": []}  # wspólny dla grupy: kolor dobierany do jasności tła pod słowami
        for l in linie:
            rozm = min(r for _, _, r in l)  # jedna wielkość w linii
            f = czcionka(DRUK_FONT, rozm)
            asc = _bbox("ĄŻ", f)
            wys_l = asc[3] - asc[1]
            szer_l = _szer(" ".join(t for _, t, _ in l), f)
            x = OUT_W - DRUK_MARGINES - szer_l if DRUK_STRONA == "prawa" else DRUK_MARGINES
            for i, t, _ in l:
                im, m = _slowo_druk(t, rozm)
                b = _bbox(t, f)
                od = max(0.0, g[i]["s"] - start)
                lay = warstwa(im, x - m, y - m + (b[1] - asc[1]), od, max(od + 0.1, min(koniec_g, D)), "druk")
                lay["bez_wej"] = True
                lay["img_ciemne"] = _slowo_druk(t, rozm, True)[0]
                lay["stan"] = stan
                stan["boxy"].append((lay["x"] + m, lay["y"] + m, lay["x"] + im.width - m, lay["y"] + im.height - m))
                out.append(lay)
                x += _szer(t, f) + _szer(" ", f)
            y += int(wys_l * (1.12 if rozm > DRUK_MALE else 1.3)) + 6
    return out


def napis_warstwy(slowa, od, do, start):
    """Fraza na granatowej etykiecie; wymawiane słowo żółte (osobna warstwa na każde słowo)."""
    from PIL import ImageDraw
    wyrazy = [re.sub(r"[.,;:…]+$", "", w["w"]) or w["w"] for w in slowa]
    tekst = " ".join(wyrazy)
    f = czcionka("black", NAPIS_ROZMIAR)  # zawsze ta sama wielkość czcionki
    linie = _zawin(tekst, f, 960)
    if len(linie) == 2 and len(wyrazy) > 1:  # wyrównaj długość linii
        k = min(range(1, len(wyrazy)), key=lambda k: abs(_szer(" ".join(wyrazy[:k]), f) - _szer(" ".join(wyrazy[k:]), f)))
        podzial = [wyrazy[:k], wyrazy[k:]]
    else:
        podzial, i = [], 0
        for l in linie:
            n = len(l.split())
            podzial.append(wyrazy[i:i + n])
            i += n
    lh = int(f.size * 1.18)
    spacja = _szer("a a", f) - _szer("aa", f)
    w = max(_szer(" ".join(l), f) for l in podzial) + 80
    h = lh * len(podzial) + 44
    pozycje = []  # (x, y_srodek) każdego słowa
    for li, l in enumerate(podzial):
        x = (w - _szer(" ".join(l), f)) / 2
        for s in l:
            pozycje.append((x, 22 + lh * li + lh / 2))
            x += _szer(s, f) + spacja
    out = []
    for ai in range(len(wyrazy)):
        im = zaokraglony(w, h, GRANAT, 238, 34)
        d = ImageDraw.Draw(im)
        for wi, (s, (x, yc)) in enumerate(zip(wyrazy, pozycje)):
            b = d.textbbox((0, 0), s, font=f)
            d.text((x - b[0], yc - (b[1] + b[3]) / 2), s, font=f, fill=ZOLTY if wi == ai else BIALY)
        t0 = od if ai == 0 else slowa[ai]["s"] - start
        t1 = slowa[ai + 1]["s"] - start if ai + 1 < len(slowa) else do
        x = warstwa(im, (OUT_W - w) / 2, NAPISY_Y - h / 2, max(od, t0), max(t0 + 0.04, t1), "napis")
        x["bez_wej"] = ai > 0
        x["bez_wyj"] = ai + 1 < len(slowa)
        out.append(x)
    return out


def _karta(w, h):
    """Granatowa karta z pomarańczowym akcentem po lewej (styl B)."""
    from PIL import ImageDraw
    im = zaokraglony(w, h, GRANAT, 240, 26)
    ImageDraw.Draw(im).rounded_rectangle((0, 18, 11, h - 18), 4, fill=POMARANCZ + (255,))
    return im


def grafika_warstwy(g, od, nr=0):
    """Warstwy jednej grafiki. g: {typ, etykieta, tekst, akcent, punkty}. Zwraca (warstwy, koniec)."""
    from PIL import Image, ImageDraw
    typ = (g.get("typ") or "").lower()
    etykieta = (g.get("etykieta") or "").strip()
    tekst = (g.get("tekst") or "").strip()
    akcent = (g.get("akcent") or "").strip()
    punkty = [p.strip() for p in (g.get("punkty") or []) if p and p.strip()]
    out = []

    if typ == "liczba" and tekst:
        fw = _dopasuj(tekst, "black", 780, 150, 60)
        hw = _bbox(tekst, fw)[3] - _bbox(tekst, fw)[1]
        w, h = 900, 90 + hw + 80
        im = _karta(w, h)
        d = ImageDraw.Draw(im)
        if etykieta:
            d.text((56, 38), etykieta.upper(), font=_dopasuj(etykieta.upper(), "bold", 780, 36), fill=POMARANCZ)
        b = _bbox(tekst, fw)
        d.text((56 - b[0], 95 - b[1]), tekst, font=fw, fill=BIALY)
        d.rounded_rectangle((56, h - 44, w - 56, h - 36), 3, fill=POMARANCZ + (255,))
        do = od + 2.8
        out.append(warstwa(im, (OUT_W - w) / 2, OUT_H * 0.50 - h / 2, od, do, "pop", True))
        return out, do

    if typ == "kroki" and punkty:
        punkty = punkty[:3 if akcent else 4]
        n = len(punkty)
        w = 920
        fl = _dopasuj(etykieta.upper(), "bold", 820, 34) if etykieta else None
        f_pkt = czcionka("bold", 30)
        opisy = [_zawin(p, f_pkt, 190)[:2] for p in punkty]
        ma_opisy = any(len(p) > 2 for p in punkty)
        h = 100 + 110 + (90 if ma_opisy else 30)
        im = _karta(w, h)
        d = ImageDraw.Draw(im)
        if fl:
            d.text((56, 34), etykieta.upper(), font=fl, fill=POMARANCZ)
        dostepne = w - 112 - (230 if akcent else 0)
        krok = dostepne / max(1, n)
        cy = 100 + 55
        xs = [56 + krok * (i + 0.5) for i in range(n)]
        if n > 1:
            d.line((xs[0], cy, xs[-1] + (krok * 0.5 if akcent else 0), cy), fill=POMARANCZ + (255,), width=6)
        out.append(warstwa(im, (OUT_W - w) / 2, OUT_H * 0.48 - h / 2, od, od + 1, "pop", True))
        x0, y0 = (OUT_W - w) / 2, OUT_H * 0.48 - h / 2
        for i, (cx, p) in enumerate(zip(xs, punkty)):
            kolko = Image.new("RGBA", (220, 200), (0, 0, 0, 0))
            dk = ImageDraw.Draw(kolko)
            dk.ellipse((60, 5, 160, 105), fill=KREM + (255,), outline=POMARANCZ + (255,), width=4)
            num = p if len(p) <= 2 else str(i + 1)
            _tekst_srodek(dk, 110, 55, num, czcionka("black", 52), GRANAT)
            if len(p) > 2:
                for j, l in enumerate(opisy[i]):
                    _tekst_srodek(dk, 110, 135 + j * 36, l, f_pkt, BIALY)
            out.append(warstwa(kolko, x0 + cx - 110, y0 + cy - 55, od + 0.35 + 0.45 * i, 0, "pop", True))
        if akcent:
            p = pasek(akcent, "black", 40, KREM, POMARANCZ, 300, 11, 40, 18)
            out.append(warstwa(p, x0 + w - 56 - p.width, y0 + cy - p.height / 2,
                               od + 0.35 + 0.45 * n, 0, "wipe", True))
        do = od + 0.35 + 0.45 * (n + (1 if akcent else 0)) + 2.0
        for x in out:
            x["do"] = do
        return out, do

    if typ == "porownanie" and len(punkty) >= 4:
        # pełny ekran: granatowa siatka, dwie kolumny, ≠, okienko z Barbarą, logo
        tlo = Image.new("RGBA", (OUT_W, OUT_H), GRANAT + (255,))
        d = ImageDraw.Draw(tlo)
        for x in range(0, OUT_W, 54):
            d.line((x, 0, x, OUT_H), fill=(30, 58, 70, 255), width=1)
        for y in range(0, OUT_H, 54):
            d.line((0, y, OUT_W, y), fill=(30, 58, 70, 255), width=1)
        if etykieta:
            _tekst_srodek(d, OUT_W / 2, 270, etykieta.upper(), _dopasuj(etykieta.upper(), "bold", 900, 48), POMARANCZ)
        logo = asset("logo")
        if logo:
            lg = logo.resize((360, int(360 * logo.height / logo.width)), Image.LANCZOS)
            tlo.alpha_composite(lg, ((OUT_W - lg.width) // 2, 1560))
        do = od + 4.2
        out.append(warstwa(tlo, 0, 0, od, do, "fade", True))
        lx, px, y1, y2 = 290, 790, 440, 720

        def kolumna(gorny, dolny, styl_g, styl_d):
            im = Image.new("RGBA", (460, 400), (0, 0, 0, 0))
            im.alpha_composite(pigulka(gorny, styl_g), (10, 0))
            im.alpha_composite(pigulka(dolny, styl_d), (10, y2 - y1))
            dd = ImageDraw.Draw(im)
            dd.line((230, 125, 230, 245), fill=POMARANCZ + (255,), width=7)
            dd.polygon([(210, 235), (250, 235), (230, 262)], fill=POMARANCZ + (255,))
            return im
        out.append(warstwa(kolumna(punkty[0], punkty[1], None, None), lx - 230, y1 - 52, od + 0.25, do, "pop", True))
        out.append(warstwa(kolumna(punkty[2], punkty[3], (POMARANCZ, KREM), (KREM, GRANAT)), px - 230, y1 - 52,
                           od + 0.9, do, "wipe", True))
        rozne = Image.new("RGBA", (90, 110), (0, 0, 0, 0))
        _tekst_srodek(ImageDraw.Draw(rozne), 45, 55, "≠", czcionka("black", 110), POMARANCZ)
        out.append(warstwa(rozne, OUT_W / 2 - 45, y2 - 55, od + 1.6, do, "pop", True))
        out.append(warstwa(None, 0, 0, od + 0.25, do, "kolo", True, kolo=(OUT_W // 2, 1180, 250)))
        return out, do

    if typ == "haslo" and tekst:
        # panel w dolnej części (styl A): turkusowa tekstura albo pergamin
        pergamin = nr % 2 == 1
        tlo = asset("tlo_bez" if pergamin else "tlo_turkus")
        ph = 700
        if tlo:
            panel = tlo.resize((OUT_W, int(OUT_W * tlo.height / tlo.width)), Image.LANCZOS).crop((0, 400, OUT_W, 400 + ph))
        else:
            panel = Image.new("RGBA", (OUT_W, ph), (KREM if pergamin else TURKUS) + (255,))
        d = ImageDraw.Draw(panel)
        d.rectangle((0, 0, OUT_W, 5), fill=POMARANCZ + (255,))
        if etykieta:
            _tekst_srodek(d, OUT_W / 2, 80, etykieta, _dopasuj(etykieta, "serif", 900, 44), GRANAT if pergamin else KREM)
        do = od + (3.6 if akcent else 3.0)
        out.append(warstwa(panel, 0, OUT_H - ph, od, do, "slide", True))
        p1 = pasek(tekst, "serif", 66, GRANAT if not pergamin else KREM, KREM if not pergamin else TURKUS, 960, 21)
        out.append(warstwa(p1, (OUT_W - p1.width) / 2, OUT_H - ph + 140, od + 0.3, do, "wipe", True))
        if akcent:
            p2 = pasek(akcent, "serif", 60, KREM, POMARANCZ, 960, 22)
            out.append(warstwa(p2, (OUT_W - p2.width) / 2, OUT_H - ph + 150 + p1.height, od + 0.9, do, "wipe", True))
        return out, do

    if typ == "kontrast" and tekst and akcent:
        w, h = 900, 380
        im = _karta(w, h)
        d = ImageDraw.Draw(im)
        im.alpha_composite(pigulka(tekst, None, 600, 100), (150, 40))
        _tekst_srodek(d, w / 2, 190, "≠", czcionka("black", 80), POMARANCZ)
        do = od + 3.2
        y = OUT_H * 0.47 - h / 2
        out.append(warstwa(im, (OUT_W - w) / 2, y, od, do, "pop", True))
        p = pasek(akcent.upper(), "black", 46, KREM, POMARANCZ, 640, 31, 50, 22)
        out.append(warstwa(p, (OUT_W - p.width) / 2, y + 250 - p.height / 2 + 20, od + 0.8, do, "wipe", True))
        return out, do
    if typ == "ilustracja" and (g.get("rysunek") or "").strip():
        el = [e.get("nazwa", "").strip() for e in (g.get("elementy") or []) if isinstance(e, dict) and e.get("nazwa")]
        klatki = rysunek_svg(g["rysunek"].strip(), el, etykieta)
        if klatki:
            klatki = [k.resize((800, 569), Image.LANCZOS) for k in klatki]
            rys = klatki[-1]
            w, h = 940, 150 + rys.height if etykieta else 60 + rys.height
            im = _karta(w, h)
            d = ImageDraw.Draw(im)
            if etykieta:
                _tekst_srodek(d, w / 2, 75, etykieta.upper(), _dopasuj(etykieta.upper(), "bold", 860, 48), POMARANCZ)
            do = od + max(4.0, 0.25 + 0.22 * len(klatki) + 1.8)
            y = 700  # pod twarzą, nad mikrofonem (kadr jak w rolce B)
            out.append(warstwa(im, (OUT_W - w) / 2, y, od, do, "pop", True))
            x = warstwa(rys, (OUT_W - rys.width) / 2, y + (125 if etykieta else 30), od + 0.25, do, "rysuj", True)
            x["klatki_img"] = klatki  # rysunek powstaje element po elemencie (jak tablica w Study4Memory)
            out.append(x)
            return out, do

    if typ == "chico":
        em = re.sub(r"[^a-z]", "", (g.get("emocja") or "").lower().replace("ę", "e").replace("ó", "o")
                    .replace("ł", "l").replace("ś", "s").replace("ą", "a"))
        em = next((e for e in EMOCJE_CHICO if em.startswith(e[:4])), "zaskoczenie")
        ch = asset("chico_" + em)
        if ch is None:
            return [], od
        ch = ch.resize((int(420 * ch.width / ch.height), 420), Image.LANCZOS)
        do = od + 2.8
        y = 860
        out.append(warstwa(ch, 40, y, od, do, "skok", True))
        if tekst:
            fb = _dopasuj(tekst, "black", 520, 64, 36)
            b = _bbox(tekst, fb)
            bw, bh = b[2] - b[0] + 70, b[3] - b[1] + 56
            dym = Image.new("RGBA", (bw + 40, bh + 10), (0, 0, 0, 0))
            dd = ImageDraw.Draw(dym)
            dd.rounded_rectangle((40, 0, bw + 39, bh - 1), 30, fill=KREM + (255,), outline=POMARANCZ + (255,), width=5)
            dd.polygon([(44, bh * 0.45), (0, bh * 0.75), (48, bh * 0.68)], fill=KREM + (255,))
            _tekst_srodek(dd, 40 + bw / 2, bh / 2, tekst, fb, GRANAT)
            out.append(warstwa(dym, 40 + ch.width - 30, y + 30, od + 0.25, do, "pop", True))
        return out, do

    if typ == "mozg":
        mz = asset("mozg")
        if mz is None:
            return [], od
        mz = mz.resize((640, int(640 * mz.height / mz.width)), Image.LANCZOS)
        w = 900
        h = mz.height + (90 if etykieta else 30) + (110 if tekst else 30)
        im = _karta(w, h)
        d = ImageDraw.Draw(im)
        y0 = 30
        if etykieta:
            _tekst_srodek(d, w / 2, 55, etykieta.upper(), _dopasuj(etykieta.upper(), "bold", 820, 46), POMARANCZ)
            y0 = 95
        do = od + 3.2
        y = 760
        out.append(warstwa(im, (OUT_W - w) / 2, y, od, do, "pop", True))
        out.append(warstwa(mz, (OUT_W - mz.width) / 2, y + y0, od + 0.2, do, "pop", True))
        if tekst:
            p = pasek(tekst, "serif", 60, KREM, POMARANCZ, 860, 41)
            out.append(warstwa(p, (OUT_W - p.width) / 2, y + y0 + mz.height - 10, od + 0.6, do, "wipe", True))
        return out, do

    if typ == "ilustracja" and g.get("elementy"):
        el = [e for e in g["elementy"] if isinstance(e, dict) and (e.get("nazwa") or "").strip()][:3]
        if not el:
            return [], od
        n = len(el)
        kw, kh, odst = {1: (460, 500, 0), 2: (400, 440, 50), 3: (310, 360, 30)}[n]
        szer = n * kw + (n - 1) * odst
        x0 = (OUT_W - szer) / 2
        y_k = OUT_H * 0.47 - kh / 2
        do = od + 2.6 + 0.4 * n
        if etykieta:
            fe = _dopasuj(etykieta.upper(), "bold", 860, 50)
            b = _bbox(etykieta.upper(), fe)
            pl = zaokraglony(b[2] - b[0] + 60, b[3] - b[1] + 36, GRANAT, 240, 18)
            _tekst_srodek(ImageDraw.Draw(pl), pl.width / 2, pl.height / 2, etykieta.upper(), fe, POMARANCZ)
            out.append(warstwa(pl, (OUT_W - pl.width) / 2, y_k - pl.height - 30, od, do, "pop", True))
        for i, e in enumerate(el):
            kafel = zaokraglony(kw, kh, KREM, 250, 30)
            d = ImageDraw.Draw(kafel)
            d.rounded_rectangle((0, kh - 14, kw - 1, kh - 1), 6, fill=POMARANCZ + (255,))
            ik = ikona(e.get("ikona") or "", int(kw * 0.62))
            nazwa = e["nazwa"].strip()
            fn = _dopasuj(nazwa, "black", kw - 40, 64 if n > 2 else 76, 26)
            if ik:
                kafel.alpha_composite(ik, ((kw - ik.width) // 2, 34))
                _tekst_srodek(d, kw / 2, kh - 70, nazwa, fn, GRANAT)
            else:
                _tekst_srodek(d, kw / 2, kh / 2, nazwa, _dopasuj(nazwa, "black", kw - 40, 90, 26), GRANAT)
            out.append(warstwa(kafel, x0 + i * (kw + odst), y_k, od + 0.15 + 0.4 * i, do, "pop", True))
        return out, do
    return [], od


RYSUNEK_PROMPT = """Narysuj prosty rysunek kreską w SVG do krótkiego pionowego filmu (jak schemat na slajdzie).
Co narysować: {opis}
Podpisy na rysunku (dokładnie tak napisane): {podpisy}

Wymagania:
- <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 640">, tło przezroczyste (bez prostokąta tła);
- kreska kremowa #FCF6E8, stroke-width 7–10, stroke-linecap i stroke-linejoin "round", fill="none" dla konturów;
- akcenty pomarańczowe #F0960C (wypełnienia lub kreska), najwyżej dwa kolory;
- 3–8 prostych, czytelnych elementów: symbole, strzałki, schemat, wykres; duże, wypełniające kadr; marginesy min. 30 px;
- podpisy: <text> z font-family="Lato" font-weight="900", 44–70 px, kremowe albo pomarańczowe, text-anchor="middle",
  w całości w kadrze; bez innych napisów;
- nie rysuj prawdziwych logotypów ani znaków towarowych: markę pokaż prostym symbolem tego, czym się zajmuje,
  i podpisz nazwą zwykłym tekstem;
- bez <image>, <foreignObject>, filtrów, skryptów i zewnętrznych odnośników.
Odpowiedz wyłącznie kodem <svg>…</svg>."""


def svg_etapy(svg, maks=14):
    """Kolejne wersje rysunku: elementy dochodzą po kolei (efekt rysowania). Ostatnia = pełny rysunek."""
    import xml.etree.ElementTree as ET
    try:
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        root = ET.fromstring(svg)
    except ET.ParseError:
        return [svg]
    rodzic = root
    dzieci = [c for c in rodzic if not c.tag.endswith(("defs", "style", "title", "desc"))]
    while len(dzieci) == 1 and dzieci[0].tag.endswith("g") and len(list(dzieci[0])) > 1:
        rodzic = dzieci[0]
        dzieci = [c for c in rodzic if not c.tag.endswith(("defs", "style", "title", "desc"))]
    n = len(dzieci)
    if n <= 1:
        return [svg]
    progi = sorted(set(max(1, round(n * (k + 1) / min(n, maks))) for k in range(min(n, maks))))
    out = []
    for p in progi:
        for i, c in enumerate(dzieci):
            if i < p:
                c.attrib.pop("visibility", None)
            else:
                c.set("visibility", "hidden")
        out.append(ET.tostring(root, encoding="unicode"))
    return out


def _cairosvg():
    try:
        import cairosvg
        return cairosvg
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cairosvg"], check=False)
        try:
            import cairosvg
            return cairosvg
        except ImportError:
            return None


def _fonty_systemowe():
    """Lato w katalogu czcionek użytkownika, żeby podpisy w SVG miały krój marki."""
    kat = os.path.expanduser("~/.local/share/fonts")
    os.makedirs(kat, exist_ok=True)
    for rodzaj in ("black", "bold"):
        czcionka(rodzaj, 40)
        nazwa = os.path.basename(FONTY[rodzaj])
        cel = os.path.join(kat, nazwa)
        if not os.path.exists(cel):
            with open(os.path.join(WORK, "czcionki", nazwa), "rb") as a, open(cel, "wb") as b:
                b.write(a.read())
            subprocess.run(["fc-cache", "-f", kat], check=False, capture_output=True)


def rysunek_svg(opis, podpisy, etykieta=""):
    """Rysunek kreską w kolorach marki narysowany przez Claude (SVG → PNG 900×640). None przy błędzie."""
    from PIL import Image
    import io
    cs = _cairosvg()
    if cs is None:
        print("[ostrzeżenie] brak cairosvg – rysunek zastąpiony ikonami", flush=True)
        return None
    _fonty_systemowe()
    prompt = RYSUNEK_PROMPT.format(opis=opis + (f" (temat: {etykieta})" if etykieta else ""),
                                   podpisy=", ".join(f"„{p}”" for p in podpisy) or "brak")
    for proba in range(2):
        try:
            r = requests.post("https://api.anthropic.com/v1/messages", timeout=300, headers={
                "x-api-key": os.environ["CLAUDE_API_KEY"], "anthropic-version": "2023-06-01",
                "content-type": "application/json"},
                data=json.dumps({"model": MODEL_CLAUDE, "max_tokens": 8000,
                                 "messages": [{"role": "user", "content": prompt}]}))
            if r.status_code != 200:
                print(f"[rysunek] Claude {r.status_code}: {r.text[:200]}", flush=True)
                time.sleep(10)
                continue
            tekst = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
            m = re.search(r"<svg[\s\S]*?</svg>", tekst)
            if not m:
                continue
            svg = re.sub(r"<(image|foreignObject|script)[\s\S]*?(/>|</\1>)", "", m.group(0))
            klatki = []
            for czesc in svg_etapy(svg):
                png = cs.svg2png(bytestring=czesc.encode("utf-8"), output_width=900, output_height=640)
                klatki.append(Image.open(io.BytesIO(png)).convert("RGBA"))
            if not klatki or klatki[-1].getbbox() is None:
                continue
            print(f"[rysunek] gotowy ({len(klatki)} etapów): {opis[:60]}", flush=True)
            return klatki
        except Exception as e:
            print(f"[rysunek] błąd: {e}", flush=True)
    return None


def ikona(znak, rozmiar):
    """Emoji jako obrazek (Twemoji, CC-BY 4.0), powiększone; None gdy brak."""
    from PIL import Image
    if not znak:
        return None
    kody = [f"{ord(c):x}" for c in znak]
    warianty = ["-".join(kody)]
    if "200d" not in kody:
        warianty.append("-".join(k for k in kody if k != "fe0f"))
    kat = os.path.join(WORK, "ikony")
    os.makedirs(kat, exist_ok=True)
    for w in warianty:
        p = os.path.join(kat, w + ".png")
        if not os.path.exists(p):
            try:
                r = requests.get(f"https://raw.githubusercontent.com/jdecked/twemoji/main/assets/72x72/{w}.png", timeout=30)
                if r.status_code != 200:
                    continue
                with open(p, "wb") as f:
                    f.write(r.content)
            except requests.RequestException:
                continue
        try:
            return Image.open(p).convert("RGBA").resize((rozmiar, rozmiar), Image.LANCZOS)
        except Exception:
            pass
    print(f"[ostrzeżenie] brak ikony dla {znak!r}", flush=True)
    return None


def _norm(s):
    return re.sub(r"[^\w]", "", s.lower(), flags=re.U)


def czas_kotwicy(kotwica, slowa):
    """Bezwzględny czas pierwszego słowa cytatu z transkrypcji. Porównuje sklejone litery (odporne na
    podział słów przez transkrypcję, np. „Coca -Coli”), potem pierwsze słowa."""
    k = [_norm(x) for x in (kotwica or "").split() if _norm(x)]
    if not k:
        return None
    n = [_norm(w["w"]) for w in slowa]
    cel = "".join(k)[:16]
    for prog in (len(cel), min(len(cel), 8)):
        if prog < 4:
            continue
        for i in range(len(n)):
            if not n[i]:
                continue
            s, j = "", i
            while len(s) < prog and j < len(n):
                s += n[j]
                j += 1
            if s[:prog] == cel[:prog]:
                return slowa[i]["s"]
    for i, w in enumerate(n):  # ostatnia szansa: pierwsze dłuższe słowo cytatu
        if len(k[0]) > 4 and w.startswith(k[0][:5]):
            return slowa[i]["s"]
    return None


def zaplanuj_warstwy(f, D):
    """Wszystkie warstwy Shorta: haczyk, grafiki z planu AI, napisy (bez kolizji)."""
    if not GRAFIKI:  # napisy drukowane (styl Hannah Fry) + wycinanki u dołu
        f["_zajete"] = []
        return (kolaze_warstwy(f, D) if KOLAZE else []) + napisy_druk(f["slowa"], f["start"], f["koniec"], D)
    warstwy = haczyk_warstwy(f.get("haczyk") or {"linie": [f.get("tytul", "")]}, D)
    for x in warstwy:
        x["grupa"] = "haczyk"
    zajete = [(0.0, HOOK_S if warstwy else 0.0)]
    for nr, g in enumerate(f.get("grafiki") or []):
        t = czas_kotwicy(g.get("kotwica"), f["slowa"])
        if t is None:
            print(f"[grafika] pominięta (nie znaleziono cytatu): {g.get('kotwica')}", flush=True)
            continue
        od = max(t - f["start"] - 0.15, zajete[-1][1] + 0.6 if zajete else 0, HOOK_S + 0.3)
        if od > D - 3.0:
            print(f"[grafika] pominięta (za blisko końca): {g.get('typ')}", flush=True)
            continue
        w, do = grafika_warstwy(g, od, nr)
        for x in w:
            x["grupa"] = None if (g.get("typ") or "") == "porownanie" else nr
        if not w:
            print(f"[grafika] pominięta (niepełne dane): {g}", flush=True)
            continue
        if do > D - 1.2:
            for x in w:
                x["do"] = min(x["do"], D - 1.2)
            do = D - 1.2
        warstwy += w
        zajete.append((od, do))
        print(f"[grafika] {g.get('typ')} {od:.1f}–{do:.1f} s", flush=True)
    for od, do, g in frazy(f["slowa"], f["start"], f["koniec"]):
        warstwy += napis_warstwy(g, od, min(do, D), f["start"])
    f["_zajete"] = [z for z in zajete if z[1] > z[0]]
    return warstwy


def zaplanuj_zblizenia(f, D):
    """Jedno płynne zbliżenie na twarz w najważniejszym momencie (wskazanym przez AI), nigdy razem z grafiką.
    Zwraca listę [(od, do, poziom)] względem początku Shorta."""
    if not ZBLIZENIA:
        return []
    zajete = [(0.0, HOOK_S)] + list(f.get("_zajete") or [])
    rel = [(w["s"] - f["start"], w["e"] - f["start"], w["w"]) for w in f["slowa"]]

    def koniec_zdania(od):
        for s, e, w in rel:
            if s >= od + 1.0 and re.search(r"[.!?…]$", w):
                return e
        return rel[-1][1] if rel else od + 4

    kandydaci = []
    for z in f.get("zblizenia") or []:
        k = (z.get("kotwica") if isinstance(z, dict) else str(z)) or ""
        t = czas_kotwicy(k, f["slowa"])
        if t is None:
            print(f"[zbliżenie] pominięte (nie znaleziono cytatu): {k}", flush=True)
            continue
        kandydaci.append((t - f["start"] - 0.6, k))
    # zapas: początek zdania w połowie Shorta
    for i in range(1, len(rel)):
        if re.search(r"[.!?…]$", rel[i - 1][2]) and rel[i][0] > D * 0.35:
            kandydaci.append((rel[i][0] - 0.6, "(początek zdania)"))
            break
    for od, k in kandydaci:
        do = min(max(koniec_zdania(od) + 1.0, od + 4.5), od + 7.5, D - 1.0)
        kol = [g for g in zajete if od - 0.3 < g[1] and do + 0.3 > g[0]]
        if kol:
            nast = min([g[0] for g in zajete if g[0] > od] + [D])
            do = min(do, nast - 0.4)
        if od < HOOK_S + 0.3 or do - od < 3.5 or any(od < g[1] + 0.3 and do > g[0] - 0.3 for g in zajete):
            print(f"[zbliżenie] pominięte (koliduje z grafiką albo za krótkie): {k}", flush=True)
            continue
        print(f"[zbliżenie] {od:.1f}–{do:.1f} s ×1.3: {k}", flush=True)
        return [(od, do, 1.3)]
    return []


def _zoom(zblizenia, t):
    for od, do, poz in zblizenia:
        if od <= t < do:
            k = min(1.0, (t - od) / 1.3, (do - t) / 1.3)
            k = k * k * (3 - 2 * k)
            return 1 + (poz - 1) * k
    return 1.0


def odsun_od_twarzy(warstwy, fy, fh, gora, skala, fps):
    """Przesuwa każdą grafikę (całą grupę warstw) w dół tak, by zaczynała się pod brodą."""
    import numpy as np
    grupy = {}
    for x in warstwy:
        if x.get("grupa") is not None and x["img"] is not None:
            grupy.setdefault(x["grupa"], []).append(x)
    n = len(fy)
    for g, ws in grupy.items():
        od, do = min(x["od"] for x in ws), max(x["do"] for x in ws)
        a, b = max(0, int(od * fps)), min(n, int(do * fps) + 1)
        if b <= a:
            continue
        broda = np.percentile(((fy[a:b] - gora) + 0.62 * fh[a:b]) * skala, 90) + 45
        gora_g = min(x["y"] for x in ws)
        dol_g = max(x["y"] + x["img"].height for x in ws)
        przes = int(min(max(0, broda - gora_g), max(0, OUT_H - 140 - dol_g)))
        if przes:
            for x in ws:
                x["y"] += przes
            print(f"[twarz] grafika {g} przesunięta o {przes} px w dół", flush=True)


def _przygotuj(warstwy):
    import numpy as np
    for x in warstwy:
        if x["img"] is not None:
            a = np.asarray(x["img"], dtype=np.float32)
            x["rgb"] = a[..., [2, 1, 0]].copy()  # BGR jak w OpenCV
            x["a"] = a[..., 3:4] / 255.0
        if x.get("img_ciemne") is not None:
            b = np.asarray(x.pop("img_ciemne"), dtype=np.float32)
            x["rgb_c"], x["a_c"] = b[..., [2, 1, 0]].copy(), b[..., 3:4] / 255.0
        if x.get("klatki_img"):
            x["klatki"] = []
            for k in x.pop("klatki_img"):
                b = np.asarray(k, dtype=np.float32)
                x["klatki"].append((b[..., [2, 1, 0]].copy(), b[..., 3:4] / 255.0))
    return warstwy


def _wspolczynnik(x, t):
    if t < x["od"] or t >= x["do"]:
        return 0.0
    wej = 1.0 if x["anim"] in ("brak_wejscia",) or x.get("bez_wej") else \
        min(1.0, (t - x["od"]) / (0.12 if x["anim"] == "napis" else 0.25))
    wyj = 1.0 if x.get("bez_wyj") else min(1.0, (x["do"] - t) / (0.1 if x["anim"] == "napis" else 0.25))
    return max(0.0, min(wej, wyj))


def nalozenia(kl, t, warstwy, twarz):
    """Składa warstwy na klatce BGR (uint8 1080×1920). twarz = (x, y, wys) w kadrze wyjściowym."""
    import numpy as np
    import cv2
    aktywne = [(x, _wspolczynnik(x, t)) for x in warstwy]
    aktywne = [(x, k) for x, k in aktywne if k > 0]
    if not aktywne:
        return kl
    zaslona = any(x["zaslania"] for x, _ in aktywne)
    ram = kl.astype(np.float32)
    ciemno = max([k for x, k in aktywne if x.get("ciemno")] or [0])
    if ciemno:
        ram = ram * (1 - 0.6 * ciemno) + np.array(GRANAT[::-1], np.float32) * 0.6 * ciemno
    for x, k in aktywne:
        if x["anim"] == "napis" and zaslona:
            continue
        if x["anim"] == "kolo":
            cx, cy, r = x["kolo"]
            fx, fy, fh = twarz
            bok = int(min(max(fh * 2.6, 300), OUT_W, OUT_H))
            y0 = int(np.clip(fy - bok * 0.45, 0, OUT_H - bok)); x0 = int(np.clip(fx - bok / 2, 0, OUT_W - bok))
            wyc = cv2.resize(kl[y0:y0 + bok, x0:x0 + bok], (2 * r, 2 * r)).astype(np.float32)
            yy, xx = np.mgrid[-r:r, -r:r]
            odl = np.sqrt(xx ** 2 + yy ** 2)
            m = np.clip(r - odl, 0, 1)[..., None] * k
            pierscien = (np.clip(r - odl, 0, 1) * np.clip(odl - (r - 9), 0, 1))[..., None]
            obsz = ram[cy - r:cy + r, cx - r:cx + r]
            obsz[:] = obsz * (1 - m) + wyc * m
            obsz[:] = obsz * (1 - pierscien * k) + np.array(POMARANCZ[::-1], np.float32) * pierscien * k
            continue
        rgb, a = x["rgb"], x["a"] * k
        if "stan" in x:  # napisy drukowane: kolor wg jasności tła pod całą grupą (raz na grupę)
            st = x["stan"]
            if "ciemne" not in st:
                jas = []
                for x0b, y0b, x1b, y1b in st["boxy"]:
                    obsz_b = kl[max(0, int(y0b)):min(OUT_H, int(y1b)), max(0, int(x0b)):min(OUT_W, int(x1b))]
                    if obsz_b.size:
                        lum = obsz_b[..., 2] * 0.299 + obsz_b[..., 1] * 0.587 + obsz_b[..., 0] * 0.114
                        jas.append(float((lum > 150).mean()))
                # granat, gdy pod słowami jest sporo jasnych miejsc (np. biała bluzka) – biel by tam zginęła
                st["ciemne"] = bool(jas) and sum(jas) / len(jas) > 0.2
            if st["ciemne"]:
                rgb, a = x["rgb_c"], x["a_c"] * k
        if x.get("klatki"):  # rysowanie: ok. 0,22 s na etap
            ki = min(len(x["klatki"]) - 1, int((t - x["od"]) / 0.22))
            rgb, a = x["klatki"][ki][0], x["klatki"][ki][1] * k
        dy = int((1 - k) * 40) if x["anim"] in ("pop", "slide") and t - x["od"] < 0.3 else 0
        if x["anim"] in ("z_dolu", "z_gory", "z_boku"):  # wycinanki: wjazd z odbiciem, wyjazd 2× wolniejszy
            t_we = 0.5 if x["anim"] == "z_gory" else 0.35
            pw = min(1.0, (t - x["od"]) / t_we)
            pz = min(1.0, max(0.0, (x["do"] - t) / (2 * t_we)))
            wjazd = 1 + 2.7 * (pw - 1) ** 3 + 1.7 * (pw - 1) ** 2  # easeOutBack
            wyjazd = (1 - pz) ** 2                                # łagodny start, przyspiesza
            h_, w_ = rgb.shape[:2]
            if x["anim"] == "z_dolu":
                dy = int((1 - wjazd) * (OUT_H - x["y"] + 40) + wyjazd * (OUT_H - x["y"] + 40))
            elif x["anim"] == "z_gory":
                dy = int(-(1 - wjazd) * (x["y"] + h_ + 40) + wyjazd * (OUT_H - x["y"] + 40))
        dx = 0
        if x["anim"] == "z_boku":
            if x.get("strona") == "lewa":
                dist = x["x"] + w_ + 40
            else:
                dist = OUT_W - x["x"] + 40
            przes = int((1 - wjazd) * dist + wyjazd * dist)
            dx = -przes if x.get("strona") == "lewa" else przes
        if x["anim"] == "skok":  # Chico podskakuje przy wejściu
            import math
            dt = t - x["od"]
            dy = int(-abs(math.sin(dt * 7)) * 45 * max(0.0, 1 - dt / 1.2)) + (int((1 - k) * 60) if dt < 0.3 else 0)
        if x["anim"] == "wipe":
            post = min(1.0, (t - x["od"]) / x.get("wipe_s", 0.45))
            post = 1 - (1 - post) ** 3
            kol = np.clip((np.arange(rgb.shape[1]) - post * rgb.shape[1]) / -25.0, 0, 1)[None, :, None]
            a = x["a"] * kol * min(1.0, (x["do"] - t) / 0.25)
        y0, x0 = x["y"] + dy, x["x"] + dx
        y1, x1 = min(OUT_H, y0 + rgb.shape[0]), min(OUT_W, x0 + rgb.shape[1])
        sy, sx = max(0, -y0), max(0, -x0)
        y0, x0 = max(0, y0), max(0, x0)
        if y1 <= y0 or x1 <= x0:
            continue
        rr = rgb[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
        aa = a[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
        obsz = ram[y0:y1, x0:x1]
        obsz[:] = obsz * (1 - aa) + rr * aa
    return np.clip(ram, 0, 255).astype(np.uint8)


# ── Okładka (miniatura) w stylu Hannah Fry: twarz + tytuł, różne kroje i układy ──

def okladka(baza_bgr, tytul, wariant):
    """baza_bgr: czysta klatka 1080×1920. tytul: {linie: [...], akcent}. Zwraca PIL RGB."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.fromarray(baza_bgr[..., ::-1]).convert("RGBA")
    # przyciemnienie dolnej części dla czytelności
    grad = np.zeros((OUT_H, OUT_W), np.float32)
    grad[int(OUT_H * 0.45):] = np.linspace(0, 0.85, OUT_H - int(OUT_H * 0.45))[:, None]
    cien = Image.fromarray((grad * 255).astype(np.uint8), "L")
    warstwa_c = Image.new("RGBA", im.size, GRANAT + (255,))
    warstwa_c.putalpha(cien)
    im.alpha_composite(warstwa_c)
    linie = [l for l in (tytul.get("linie") or []) if l][:3]
    akcent = (tytul.get("akcent") or "").strip()
    elementy = []  # (obraz RGBA)
    if wariant == 0:  # pędzle marki: szeryf na kremie + akcent na pomarańczu
        for i, l in enumerate(linie):
            elementy.append(pasek(l, "serif", 128, GRANAT, KREM, 1040, 40 + i, 60, 18))
        if akcent:
            elementy.append(pasek(akcent, "serif", 136, KREM, POMARANCZ, 1040, 49, 60, 20))
    elif wariant == 1:  # wąski krój wersalikami, biały z cieniem, akcent pomarańczowy
        for l in linie + ([akcent] if akcent else []):
            f = _dopasuj(l.upper(), "oswald", 1000, 190, 60)
            b = _bbox(l.upper(), f)
            e = Image.new("RGBA", (b[2] - b[0] + 40, b[3] - b[1] + 40), (0, 0, 0, 0))
            d = ImageDraw.Draw(e)
            kol = POMARANCZ if l == akcent else BIALY
            d.text((20 - b[0] + 5, 20 - b[1] + 6), l.upper(), font=f, fill=(0, 0, 0, 160))
            e = e.filter(ImageFilter.GaussianBlur(4))
            ImageDraw.Draw(e).text((20 - b[0], 20 - b[1]), l.upper(), font=f, fill=kol)
            elementy.append(e)
    elif wariant == 2:  # białe etykiety z granatowym tekstem, akcent na pomarańczowej
        for l in linie + ([akcent] if akcent else []):
            f = _dopasuj(l, "black", 940, 124, 40)
            b = _bbox(l, f)
            w, h = b[2] - b[0] + 60, b[3] - b[1] + 44
            e = zaokraglony(w, h, POMARANCZ if l == akcent else BIALY, 255, 14)
            _tekst_srodek(ImageDraw.Draw(e), w / 2, h / 2, l, f, BIALY if l == akcent else GRANAT)
            elementy.append(e)
    else:  # duży biały szeryf z cieniem, akcent kursywą w pomarańczu
        for l in linie + ([akcent] if akcent else []):
            rodzaj = "serif_i" if l == akcent else "serif"
            f = _dopasuj(l, rodzaj, 1000, 170 if l == akcent else 150, 50)
            b = _bbox(l, f)
            e = Image.new("RGBA", (b[2] - b[0] + 40, b[3] - b[1] + 40), (0, 0, 0, 0))
            ImageDraw.Draw(e).text((20 - b[0] + 4, 20 - b[1] + 5), l, font=f, fill=(0, 0, 0, 230))
            e = e.filter(ImageFilter.GaussianBlur(6))
            ImageDraw.Draw(e).text((20 - b[0], 20 - b[1]), l, font=f, fill=POMARANCZ if l == akcent else BIALY)
            elementy.append(e)
    odstep = 6 if wariant in (0, 2) else -6
    wys = sum(e.height for e in elementy) + odstep * (len(elementy) - 1)
    y = int(OUT_H * 0.66 - wys / 2)
    for i, e in enumerate(elementy):
        if wariant == 0:
            e = e.rotate(2 if i % 2 else -2, expand=True, resample=Image.BICUBIC)
        im.alpha_composite(e, (int((OUT_W - e.width) / 2), y))
        y += e.height + odstep
    return im.convert("RGB")


def podglad(film, okl, cel):
    """Arkusz kontrolny JPG: okładka + 3 klatki (haczyk, środek, koniec)."""
    from PIL import Image
    D = float(ffprobe(film)["format"]["duration"])
    klatki = [Image.open(okl).resize((360, 640))] if okl else []
    for i, t in enumerate([1.0, D * 0.5, max(1.0, D - 1.0)]):
        p = os.path.join(WORK, f"kl{i}.png")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", film, "-frames:v", "1",
                        "-vf", "scale=360:640", p], check=True)
        klatki.append(Image.open(p))
    arkusz = Image.new("RGB", (len(klatki) * 370 - 10, 640), "white")
    for i, k in enumerate(klatki):
        arkusz.paste(k, (i * 370, 0))
    arkusz.save(cel, quality=85)


def podmien_na_dysku(sciezka, file_id, mime="video/mp4"):
    """Nowa zawartość tego samego pliku na Dysku (ten sam link)."""
    rozmiar = os.path.getsize(sciezka)
    for proba in range(4):
        try:
            r = requests.patch(
                f"https://www.googleapis.com/upload/drive/v3/files/{file_id}?uploadType=resumable&supportsAllDrives=true",
                headers={"Authorization": "Bearer " + token(), "Content-Type": "application/json; charset=UTF-8",
                         "X-Upload-Content-Type": mime, "X-Upload-Content-Length": str(rozmiar)},
                data="{}", timeout=60)
            if r.status_code != 200:
                raise RuntimeError(f"Dysk {r.status_code}: {r.text[:200]}")
            with open(sciezka, "rb") as f:
                r2 = requests.put(r.headers["Location"], data=f,
                                  headers={"Content-Type": mime, "Content-Length": str(rozmiar)}, timeout=600)
            if r2.status_code not in (200, 201):
                raise RuntimeError(f"Dysk {r2.status_code}: {r2.text[:200]}")
            return file_id
        except (requests.RequestException, RuntimeError) as e:
            print(f"[podmiana] próba {proba + 1}: {e}", flush=True)
            if proba == 3:
                raise
            time.sleep(10)


def wyslij_plik(sciezka, nazwa, folder_id, mime):
    """Jak wyslij_na_dysk, ale dla dowolnego typu (np. podgląd JPG)."""
    rozmiar = os.path.getsize(sciezka)
    r = requests.post("https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true",
                      headers={"Authorization": "Bearer " + token(), "Content-Type": "application/json; charset=UTF-8",
                               "X-Upload-Content-Type": mime, "X-Upload-Content-Length": str(rozmiar)},
                      data=json.dumps({"name": nazwa, "parents": [folder_id]}), timeout=60)
    r.raise_for_status()
    with open(sciezka, "rb") as f:
        r2 = requests.put(r.headers["Location"], data=f, headers={"Content-Type": mime}, timeout=300)
    r2.raise_for_status()
    return r2.json()["id"]


def zrob_shorta(src, f, nr, cel, slowa_wszystkie=None):
    """Wycina fragment, montuje 9:16 w stylu marki (bez planszy końcowej). Zwraca ścieżkę okładki JPG."""
    # zakończenie: ok. 0,9 s spokoju po ostatnim słowie (naturalna pauza z nagrania, brak – zatrzymana klatka)
    ost = f["slowa"][-1]["e"]
    nast = next((w["s"] for w in (slowa_wszystkie or []) if w["s"] > ost + 0.01), ost + 3.0)
    pauza = max(0.0, min(0.9, nast - ost - 0.12))
    f["koniec"] = ost + pauza
    zamr = round(0.9 - pauza, 2)
    seg = os.path.join(WORK, f"seg{nr}.mp4")
    wytnij_segment(src, f["start"], f["koniec"], seg)
    D = f["koniec"] - f["start"]
    warstwy = zaplanuj_warstwy(f, D)
    # dźwięk gaśnie zaraz po ostatnim słowie – bez początku następnego zdania w ciszy na końcu
    baza = zmontuj(seg, warstwy, cel, zaplanuj_zblizenia(f, D), zamr, ost - f["start"] + 0.12)
    os.remove(seg)
    if baza is None:
        return None
    tyt = f.get("okladka") or f.get("haczyk") or {"linie": [f.get("tytul", "")]}
    wariant = sum(map(ord, f.get("tytul", ""))) % 4
    sciezka = os.path.join(WORK, f"okladka{nr}.jpg")
    if GRAFIKI:
        okladka(baza, tyt, wariant).save(sciezka, quality=90)
        print(f"[okładka] wariant {wariant}", flush=True)
    else:  # tytuł w stylu napisów z Shorta
        okladka_druk(baza, tyt).save(sciezka, quality=90)
    return sciezka


# ───────────────────────── Główny przebieg ─────────────────────────

def nazwa_pliku(job, nr, tytul):
    czysty = re.sub(r"[^\w .-]", "", tytul, flags=re.U).strip()[:60] or "short"
    return f"{job}-{nr:02d} {czysty}.mp4"


def przygotuj_zrodlo(ust):
    file_id = os.environ["FILE_ID"]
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
    return src, dlugosc, segmenty, slowa


def tryb_klatki(ust):
    """Arkusze kontrolne (24 klatki) z filmów o ID z POPRAWKI (po przecinku) – do analizy wzorców."""
    from PIL import Image, ImageDraw
    ids = [x.strip() for x in (os.environ.get("POPRAWKI") or "").split(",") if x.strip()]
    for fid in ids:
        src = os.path.join(WORK, f"ref_{fid}.mp4")
        pobierz_z_dysku(fid, src)
        info = ffprobe(src)
        D = float(info["format"]["duration"])
        v = next(st for st in info["streams"] if st["codec_type"] == "video")
        w, h = int(v["width"]), int(v["height"])
        rot = str((v.get("tags") or {}).get("rotate", "0"))
        if rot in ("90", "270") or any(abs(int(sd.get("rotation", 0))) == 90 for sd in v.get("side_data_list", []) if isinstance(sd, dict)):
            w, h = h, w
        print(f"[info] {fid}: {w}x{h}, {v.get('r_frame_rate')} fps, {D:.1f} s", flush=True)
        n, kol, tw = 24, 6, 240
        th = int(tw * h / w)
        arkusz = Image.new("RGB", (kol * tw, ((n + kol - 1) // kol) * (th + 24)), "white")
        d = ImageDraw.Draw(arkusz)
        for i in range(n):
            t = D * (i + 0.5) / n
            p = os.path.join(WORK, f"k{i}.png")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", src, "-frames:v", "1",
                            "-vf", f"scale={tw}:{th}", p], check=True)
            x, y = (i % kol) * tw, (i // kol) * (th + 24)
            arkusz.paste(Image.open(p), (x, y))
            d.text((x + 6, y + th + 4), f"{t:5.1f} s", fill=(0, 0, 0))
        jpg = os.path.join(WORK, f"ref_{fid}.jpg")
        arkusz.save(jpg, quality=82)
        if ust.get("folder_podglady"):
            wyslij_plik(jpg, f"ref {fid} klatki {w}x{h} {D:.0f}s.jpg", ust["folder_podglady"], "image/jpeg")
        os.remove(src)


def main():
    job = os.environ["JOB_ID"]
    tryb = os.environ.get("TRYB") or "pelny"
    nr_odc = os.environ.get("NR_ODCINKA", "")

    etap("Pobieranie ustawień")
    ust = api("token")["ustawienia"]
    if tryb == "klatki":
        tryb_klatki(ust)
        print("[info] gotowe", flush=True)
        return
    src, dlugosc, segmenty, slowa = przygotuj_zrodlo(ust)

    if tryb == "popraw":
        poprawki = json.loads(os.environ.get("POPRAWKI") or "[]")
        wyniki = []
        bledy = []
        for nr, p in enumerate(poprawki, 1):
            for proba in range(2):  # błąd jednego Shorta nie przerywa pozostałych; jedna ponowna próba
                try:
                    etap(f"Poprawka {nr}/{len(poprawki)}: wybór końca")
                    od, do = float(p["od"]), float(p["do"])
                    okno = [sg for sg in segmenty if sg["e"] >= od - 15 and sg["s"] <= do + 40]
                    ust1 = dict(ust, ile_min=1, ile_max=1)
                    dopisek = (f"\n\nTo jest poprawka istniejącego Shorta (był {od:.1f}–{do:.1f} s). Zachowaj ten sam temat "
                               f"i początek w okolicy {od:.1f} s; popraw długość ({ust['dl_min']}–{ust['dl_max']} s) i zakończenie, "
                               f"tak by domykało wątek mocną puentą. Dodaj haczyk, okładkę, grafiki i zbliżenia. Zwróć dokładnie jeden fragment.")
                    uwagi = str(p.get("uwagi") or "").strip()
                    if uwagi:
                        print(f"[uwagi] {p.get('id')}: {uwagi}", flush=True)
                        dopisek += (f"\n\nUWAGI OSOBY AKCEPTUJĄCEJ do tego Shorta – NAJWAŻNIEJSZE, zastosuj je dokładnie "
                                    f"(mają pierwszeństwo przed zasadami powyżej; czego nie dotyczą, zostaw jak było, a "
                                    f"jeśli nie dotyczą granic fragmentu, zachowaj {od:.1f}–{do:.1f} s): {uwagi}")
                    prop = wybierz_fragmenty(okno, ust1, dopisek)[0]
                    d = dopasuj_do_slow(prop, slowa, int(ust["dl_min"]), int(ust["dl_max"]), dlugosc)
                    if not d:
                        raise RuntimeError(f"Nie udało się dopasować poprawki dla {p.get('id')}")
                    f = {**prop, "start": d[0], "koniec": d[1], "slowa": d[2], "uwagi": uwagi}
                    g = weryfikuj_granice(f, slowa, ust, dlugosc)
                    if g:
                        f.update(start=g[0], koniec=g[1], slowa=g[2])
                    etap(f"Poprawka {nr}/{len(poprawki)}: montaż")
                    out = os.path.join(WORK, f"short{nr}.mp4")
                    okl = zrob_shorta(src, f, nr, out, slowa)
                    podmien_na_dysku(out, p["plik_id"])
                    pod_id = okl_id = ""
                    if ust.get("folder_podglady"):
                        jpg = os.path.join(WORK, f"podglad{nr}.jpg")
                        podglad(out, okl, jpg)
                        pod_id = wyslij_plik(jpg, f"{p.get('id', nr)} podglad.jpg", ust["folder_podglady"], "image/jpeg")
                        if okl:
                            okl_id = wyslij_plik(okl, f"{p.get('id', nr)} okladka.jpg", ust["folder_podglady"], "image/jpeg")
                    os.remove(out)
                    wyniki.append({"id": p.get("id"), "plik_id": p["plik_id"], "od": round(f["start"], 2), "do": round(f["koniec"], 2),
                                   "tytul": f.get("tytul", ""), "opis": f.get("opis", ""), "hashtagi": f.get("hashtagi", ""),
                                   "uzasadnienie": f.get("uzasadnienie", ""), "podglad_id": pod_id, "okladka_id": okl_id,
                                   "uwagi": uwagi})
                    break
                except Exception as e:
                    traceback.print_exc()
                    print(f"[błąd] poprawka {p.get('id')} (próba {proba + 1}): {e}", flush=True)
                    if proba == 1:
                        bledy.append(f"{p.get('id')}: {type(e).__name__}: {e}"[:200])
        etap("Zapisywanie poprawek w arkuszu")
        if wyniki:
            api("poprawka", shorty=wyniki)
        if bledy:
            raise RuntimeError(f"Nie udało się poprawić {len(bledy)} z {len(poprawki)}: " + " | ".join(bledy))
        print("[info] gotowe", flush=True)
        return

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
        etap(f"Granice {nr}/{len(fragmenty)}")
        g = weryfikuj_granice(f, slowa, ust, dlugosc)
        if g and not any(g[0] < x["koniec"] and g[1] > x["start"] for x in fragmenty if x is not f):
            f.update(start=g[0], koniec=g[1], slowa=g[2])
        etap(f"Montaż {nr}/{len(fragmenty)}")
        out = os.path.join(WORK, f"short{nr}.mp4")
        okl = zrob_shorta(src, f, nr, out, slowa)
        etap(f"Wysyłanie na Dysk {nr}/{len(fragmenty)}")
        plik_id = wyslij_na_dysk(out, nazwa_pliku(job, nr, f.get("tytul", "")), ust["folder_shorty"])
        pod_id = okl_id = ""
        if ust.get("folder_podglady"):
            jpg = os.path.join(WORK, f"podglad{nr}.jpg")
            podglad(out, okl, jpg)
            pod_id = wyslij_plik(jpg, f"{job}-{nr:02d} podglad.jpg", ust["folder_podglady"], "image/jpeg")
            if okl:
                okl_id = wyslij_plik(okl, f"{job}-{nr:02d} okladka.jpg", ust["folder_podglady"], "image/jpeg")
        os.remove(out)
        wyniki.append({"plik_id": plik_id, "od": round(f["start"], 2), "do": round(f["koniec"], 2),
                       "tytul": f.get("tytul", ""), "opis": f.get("opis", ""), "hashtagi": f.get("hashtagi", ""),
                       "uzasadnienie": f.get("uzasadnienie", ""), "podglad_id": pod_id, "okladka_id": okl_id})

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
