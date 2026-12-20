"""Vorgerechnete Tabellen der Demo „Shaping, das hilft (oder nicht)“ (Abschnitte 2 und 3 der App, Zahlen der README).

Aufruf (aus dem Demo-Ordner, mit dem Python des Test-venv):
    python tools/sha_tabellen.py phi N p            Tipp-Tabelle: 13 spärliche und 3 dichte Zeilen, 100 Läufe je Zeile, Obergrenze 20 000
    python tools/sha_tabellen.py karte N p          Karte Höhe c x Gefälle k (spärlich), 100 Läufe je Zelle, Obergrenze 3000
    python tools/sha_tabellen.py schritt N p        Schrittabzug r (spärlich mit Abzug), Φ = −Abstand gegen kein Φ
    python tools/sha_tabellen.py dicht N p          dichte Belohnung, Φ = c − Abstand für mehrere c
    python tools/sha_tabellen.py abbruch N p        die Abbrüche der Zeile „−Abstand“ mit größerer Obergrenze weiterlaufen lassen
Alles läuft mit den Funktionen der Demo (sha_potenziale, sha_lerner, SplitMix64 aus sha_rng); das Ergebnis steht in sha_tabelle.json und wird bei jedem Aufruf ergänzt
(vorhandene Zeilen werden übersprungen). Je Zeile: 20 Labyrinthe (Zufalls-Seeds 9000 + 100 N + j) x 5 Wiederholungen = 100 Läufe, Q-Learning α = 0,5, ε = 0,1, γ = 0,99,
Messlatte: gierige Politik erreicht exakt ausgewertet mindestens 95 % von V*(Start) der Messbelohnung (nur Ziel +10), Abbrüche werden gezählt."""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
HIER = os.path.dirname(os.path.abspath(__file__))
WURZEL = os.path.dirname(HIER)
sys.path.insert(0, WURZEL)

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import sha_constants as C  # noqa: E402
import sha_loeser as L  # noqa: E402
import sha_potenziale as X  # noqa: E402

DATEI = os.path.join(WURZEL, "sha_tabelle.json")
SPAERLICH, DICHT = X.SPAERLICH, X.DICHT


def lade():
    if os.path.exists(DATEI):
        with open(DATEI, encoding="utf-8") as f:
            return json.load(f)
    return {"meta": {}, "tabellen": {}}


def speichere(daten):
    tmp = DATEI + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, DATEI)


def basis_seed(n, p):
    return 100 * n + int(round(p * 1000))


def abbruch_diagnose(ws, r, ids):
    """Für abgebrochene Läufe: Wahrscheinlichkeit, dass die gierige Politik das Ziel erreicht, und Besuchsanteil in „Stoß-Zuständen“ (gierige Aktion läuft gegen Regal oder Rand)."""
    aus = {}
    for i in ids:
        w = ws[i]
        pi = r["gierig"][i, :w.n]
        pz = float(L.absorption(w, pi)[w.start])
        bes = L.besuche(w, pi, T=400)
        stoss = (w.bewegung[np.arange(w.n), pi] == np.arange(w.n)) & ~w.endzustand
        anteil = float(bes[stoss].sum() / bes.sum()) if bes.sum() > 0 else 0.0
        aus[str(i)] = [pz, anteil]
    return aus


def teil_phi(n, p, cap=C.OBERGRENZE_TABELLE):
    daten = lade()
    schluessel = f"phi|N{n}|p{p}"
    tab = daten["tabellen"].setdefault(schluessel, {})
    ws20 = X.welten20(n, p)
    basis = basis_seed(n, p)
    vs = {id(w): L.politik_iteration(w, SPAERLICH).V for w in ws20}
    vd = {id(w): L.politik_iteration(w, DICHT).V for w in ws20}
    zeilen = [(t, "spaerlich", SPAERLICH, C.TABELLEN_AUFSCHLAG[t]) for t in C.TIPPS_SPAERLICH] + [(t, "dicht", DICHT, C.TABELLEN_AUFSCHLAG_DICHT[t]) for t in C.TIPPS_DICHT]
    if p > 0 and n != C.TABELLE_N:
        zeilen = zeilen[:0]
    ws = ws20 * 5
    for tipp, bel_name, bel, aufschlag in zeilen:
        key = f"{bel_name}|{tipp}"
        if key in tab:
            continue
        t0 = time.time()
        f = X.tipp_funktion(tipp, bel)
        r = X.messe(ws20, f, seed=basis + aufschlag, bel=bel, cap=cap)
        info = dict(eps=r["episoden"].tolist(), cens=r["zensiert"].tolist(), schritte=r["schritte"].tolist(), sek=round(time.time() - t0, 1))
        if f is not None:
            ph = [f(w) for w in ws20]
            nz = [np.arange(w.n) != w.ziel for w in ws20]
            v = vs if bel_name == "spaerlich" else vd
            info["phi_start"] = float(np.mean([ph[i][w.start] for i, w in enumerate(ws20)]))
            info["anteil_ueber"] = float(np.mean([np.mean(ph[i][nz[i]] >= v[id(w)][nz[i]] - 1e-9) for i, w in enumerate(ws20)]))
            info["anteil_unter_stehenbleiben"] = float(np.mean([X.anteil_unter_stehenbleiben(w, ph[i], bel) for i, w in enumerate(ws20)]))
        info["vstar_start"] = float(np.mean([(vs if bel_name == "spaerlich" else vd)[id(w)][w.start] for w in ws20]))
        zens = [i for i in range(len(ws)) if r["zensiert"][i]]
        if zens and tipp in ("manhattan", "ohne"):
            info["diagnose"] = abbruch_diagnose(ws, r, zens)
        tab[key] = info
        daten["tabellen"][schluessel] = tab
        speichere(daten)
        z = X.zusammen(r)
        print(f"phi N={n} p={p} {key}: Median {z['median']:.1f}, Abbrüche {z['abbrueche']}, p90 {z['p90']:.0f}, {time.time() - t0:.0f} s", flush=True)


def teil_karte(n, p, cap=C.OBERGRENZE_KARTE):
    daten = lade()
    schluessel = f"karte|N{n}|p{p}"
    tab = daten["tabellen"].setdefault(schluessel, {})
    ws20 = X.welten20(n, p)
    seed = basis_seed(n, p) + 100
    for k in C.K_WERTE:
        for c in C.C_WERTE:
            key = f"k={k}|c={c}"
            if key in tab:
                continue
            t0 = time.time()
            r = X.messe(ws20, lambda w, k=k, c=c: X.phi_manhattan(w, k, c), seed=seed, cap=cap)
            tab[key] = dict(eps=r["episoden"].tolist(), cens=r["zensiert"].tolist(), sek=round(time.time() - t0, 1))
            daten["tabellen"][schluessel] = tab
            speichere(daten)
            z = X.zusammen(r)
            print(f"karte N={n} p={p} {key}: Median {z['median']:.1f}, Abbrüche {z['abbrueche']}, {time.time() - t0:.0f} s", flush=True)


def teil_schritt(n, p, cap=C.OBERGRENZE_TABELLE):
    daten = lade()
    schluessel = f"schritt|N{n}|p{p}"
    tab = daten["tabellen"].setdefault(schluessel, {})
    ws20 = X.welten20(n, p)
    seed = basis_seed(n, p) + 200
    for i, rr in enumerate(C.SCHRITT_WERTE):
        bel = DICHT.mit(schritt=rr)
        for mit in (False, True):
            key = f"r={rr}|{'mit' if mit else 'ohne'}"
            if key in tab:
                continue
            t0 = time.time()
            f = (lambda w: X.phi_manhattan(w, 1.0, 0.0)) if mit else None
            r = X.messe(ws20, f, seed=seed + i, bel=bel, cap=cap)
            tab[key] = dict(eps=r["episoden"].tolist(), cens=r["zensiert"].tolist(), sek=round(time.time() - t0, 1))
            daten["tabellen"][schluessel] = tab
            speichere(daten)
            z = X.zusammen(r)
            print(f"schritt N={n} p={p} {key}: Median {z['median']:.1f}, Abbrüche {z['abbrueche']}, {time.time() - t0:.0f} s", flush=True)


def teil_dicht(n, p, cap=C.OBERGRENZE_TABELLE):
    daten = lade()
    schluessel = f"dicht|N{n}|p{p}"
    tab = daten["tabellen"].setdefault(schluessel, {})
    ws20 = X.welten20(n, p)
    seed = basis_seed(n, p) + 400
    for i, c in enumerate((None,) + C.DICHT_C_WERTE):
        key = "ohne" if c is None else f"c={c}"
        if key in tab:
            continue
        t0 = time.time()
        f = None if c is None else (lambda w, c=c: X.phi_manhattan(w, 1.0, c))
        r = X.messe(ws20, f, seed=seed + i, bel=DICHT, cap=cap)
        info = dict(eps=r["episoden"].tolist(), cens=r["zensiert"].tolist(), sek=round(time.time() - t0, 1))
        if c is not None:
            ph = [f(w) for w in ws20]
            nz = [np.arange(w.n) != w.ziel for w in ws20]
            info["phi_min"] = float(min(ph[i][nz[i]].min() for i in range(len(ws20))))
            info["phi_max"] = float(max(ph[i][nz[i]].max() for i in range(len(ws20))))
        tab[key] = info
        daten["tabellen"][schluessel] = tab
        speichere(daten)
        z = X.zusammen(r)
        print(f"dicht N={n} p={p} {key}: Median {z['median']:.1f}, Abbrüche {z['abbrueche']}, {time.time() - t0:.0f} s", flush=True)


def teil_abbruch(n, p, cap_gross=100000):
    daten = lade()
    quelle = daten["tabellen"][f"phi|N{n}|p{p}"]["spaerlich|manhattan"]
    ids = [i for i, c in enumerate(quelle["cens"]) if c]
    schluessel = f"abbruch|N{n}|p{p}"
    if schluessel in daten["tabellen"] or not ids:
        return
    t0 = time.time()
    ws20 = X.welten20(n, p)
    seed = basis_seed(n, p) + C.TABELLEN_AUFSCHLAG["manhattan"]
    f = X.tipp_funktion("manhattan", SPAERLICH)
    r = X.messe(ws20, f, seed=seed, cap=cap_gross, lauf_ids=ids)
    ws = ws20 * 5
    ende = {str(i): int(e) for i, e in zip(ids, r["episoden"])}
    zens = {str(i): bool(z) for i, z in zip(ids, r["zensiert"])}
    daten["tabellen"][schluessel] = dict(cap=cap_gross, laeufe=ids, episoden=ende, zensiert=zens, sek=round(time.time() - t0, 1))
    speichere(daten)
    print(f"abbruch N={n} p={p}: {len(ids)} Läufe, fertig {sum(1 for z in zens.values() if not z)}, Episoden {sorted(ende.values())}, {time.time() - t0:.0f} s", flush=True)


def main():
    teil = sys.argv[1]
    n = int(sys.argv[2])
    p = float(sys.argv[3])
    {"phi": teil_phi, "karte": teil_karte, "schritt": teil_schritt, "dicht": teil_dicht, "abbruch": teil_abbruch}[teil](n, p)
    daten = lade()
    daten["meta"] = dict(
        beschreibung="Vorgerechnete Messung der Demo shaping-anfangswert-demo (tools/sha_tabellen.py); 100 Läufe je Zeile (20 Labyrinthe x 5 Wiederholungen), α = 0,5, ε = 0,1, γ = 0,99",
        obergrenze_tabelle=C.OBERGRENZE_TABELLE, obergrenze_karte=C.OBERGRENZE_KARTE)
    speichere(daten)


if __name__ == "__main__":
    main()
