"""Streuung der Messung der Demo „Shaping, das hilft (oder nicht)“: dieselben Labyrinthe, andere Zufallsfolgen des Lerners, andere Raster, Abbrüche bei anderer Obergrenze.

Aufruf (aus dem Demo-Ordner, mit dem Python des Test-venv):
    python tools/sha_streuung.py            rechnet alle fehlenden Zeilen und ergänzt sha_streuung.json (vorhandene Zeilen werden übersprungen;
                                            zum Neurechnen die Zeilen aus der Datei löschen)
Je Zeile: 20 Labyrinthe x 5 Wiederholungen = 100 Läufe, Obergrenze 20 000, Zufalls-Seed der Zeile = Seed der Haupttabelle (`tools/sha_tabellen.py`) + Versatz der Folge
(f0: kein Versatz, nur für Zeilen, die die Haupttabelle nicht hat; f1: +10 000; f2: +20 000). Dazu: die Läufe, die in der Haupttabelle bei „Minus der Abstand“ (10 x 10, p = 0)
die Obergrenze 20 000 erreichten, mit Obergrenze 40 000 und Zustand der gierigen Politik."""

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
HIER = os.path.dirname(os.path.abspath(__file__))
WURZEL = os.path.dirname(HIER)
sys.path.insert(0, WURZEL)
sys.path.insert(0, HIER)

import sha_constants as C  # noqa: E402
import sha_potenziale as X  # noqa: E402
from sha_tabellen import abbruch_diagnose, basis_seed  # noqa: E402

DATEI = os.path.join(WURZEL, "sha_streuung.json")
HAUPT = os.path.join(WURZEL, "sha_tabelle.json")
VERSATZ = {"f0": 0, "f1": 10000, "f2": 20000}
TIPPS_KLEIN = ("ohne", "manhattan", "optimistisch", "zwei", "konst10", "flach")


def plan():
    """Liste (n, p, belohnung, tipp, folge)."""
    aus = []
    for p in C.P_WERTE:
        for t in ("ohne", "manhattan", "weg"):
            aus += [(10, p, "spaerlich", t, f) for f in ("f1", "f2")]
        for t in ("ohne", "manhattan"):
            aus += [(10, p, "dicht", t, f) for f in ("f1", "f2")]
    for n in (8, 6):
        for p in C.P_WERTE:
            folgen = ("f1", "f2") if (n == 8 and p == 0.0) else ("f0", "f1", "f2")
            for t in TIPPS_KLEIN:
                aus += [(n, p, "spaerlich", t, f) for f in folgen]
            for t in ("ohne", "manhattan"):
                aus += [(n, p, "dicht", t, f) for f in folgen]
    return aus


def lade(datei):
    if os.path.exists(datei):
        with open(datei, encoding="utf-8") as f:
            return json.load(f)
    return {"meta": {}, "zeilen": {}}


def speichere(daten):
    tmp = DATEI + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, DATEI)


def zeile(n, p, bel_name, tipp, folge, daten):
    key = f"N{n}|p{p}|{bel_name}|{tipp}|{folge}"
    if key in daten["zeilen"]:
        return
    t0 = time.time()
    bel = X.SPAERLICH if bel_name == "spaerlich" else X.DICHT
    aufschlag = (C.TABELLEN_AUFSCHLAG if bel_name == "spaerlich" else C.TABELLEN_AUFSCHLAG_DICHT)[tipp]
    seed = basis_seed(n, p) + aufschlag + VERSATZ[folge]
    r = X.messe(X.welten20(n, p), X.tipp_funktion(tipp, bel), seed=seed, bel=bel, cap=C.OBERGRENZE_TABELLE)
    daten["zeilen"][key] = dict(seed=seed, eps=r["episoden"].tolist(), cens=r["zensiert"].tolist(), sek=round(time.time() - t0, 1))
    speichere(daten)
    z = X.zusammen(r)
    print(f"{key}: Median {z['median']:.1f}, Abbrüche {z['abbrueche']}, {time.time() - t0:.0f} s", flush=True)


def abbruch40(daten):
    key = "abbruch40|N10|p0.0"
    if key in daten["zeilen"]:
        return
    t0 = time.time()
    haupt = lade(HAUPT)["tabellen"]["phi|N10|p0.0"]["spaerlich|manhattan"]
    ids = [i for i, c in enumerate(haupt["cens"]) if c]
    ws20 = X.welten20(10, 0.0)
    ws = [(ws20 * 5)[i] for i in ids]
    seed = basis_seed(10, 0.0) + C.TABELLEN_AUFSCHLAG["manhattan"]
    r = X.messe(ws20, X.tipp_funktion("manhattan", X.SPAERLICH), seed=seed, cap=40000, lauf_ids=ids)
    offen = [j for j in range(len(ids)) if r["zensiert"][j]]
    diag = abbruch_diagnose(ws, r, offen)
    daten["zeilen"][key] = dict(cap=40000, laeufe=ids, episoden=[int(e) for e in r["episoden"]], zensiert=[bool(z) for z in r["zensiert"]],
                                diagnose={str(ids[j]): v for j, v in zip(offen, [diag[str(j)] for j in offen])}, sek=round(time.time() - t0, 1))
    speichere(daten)
    print(f"abbruch40: {len(ids)} Läufe, noch offen {len(offen)}, {time.time() - t0:.0f} s", flush=True)


def main():
    daten = lade(DATEI)
    daten["meta"] = dict(beschreibung="Streuung der Messung (tools/sha_streuung.py): andere Zufallsfolgen, andere Raster, Abbrüche bei Obergrenze 40 000", obergrenze=C.OBERGRENZE_TABELLE)
    haupt = lade(HAUPT)["tabellen"]
    abbruch40(daten)
    for n, p, bel_name, tipp, folge in plan():
        if folge == "f0" and f"{bel_name}|{tipp}" in haupt.get(f"phi|N{n}|p{p}", {}):
            continue
        zeile(n, p, bel_name, tipp, folge, daten)
    with open(os.path.join(WURZEL, "..", "reward-planung", "sha_streuung_fertig.txt"), "w", encoding="utf-8") as f:
        f.write("FERTIG\n")


if __name__ == "__main__":
    main()
