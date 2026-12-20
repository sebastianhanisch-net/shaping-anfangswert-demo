"""Auswertung der Demo „Shaping, das hilft (oder nicht)“: vorgerechnete Tabelle lesen, Tipps einordnen, Gleichschritt-Lauf, Sackgasse von Hand, Verdikte (Text und Art).

Alles hier ist reine Rechnung ohne Streamlit. Jede Zahl, die in einem Verdikt steht, kommt aus `sha_tabelle.json` (vorgerechnet mit tools/sha_tabellen.py) oder aus einer
Rechnung mit den Funktionen des Kerns, nie aus dem Text."""

import json
import math
import os
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache

import numpy as np

import sha_constants as C
import sha_lerner as Lr
import sha_loeser as L
import sha_potenziale as X
import sha_welt as W

DATEI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sha_tabelle.json")
DATEI_STREUUNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sha_streuung.json")
FAKTOR_LANGSAMER = 2.0     # ab diesem Vielfachen der Episoden ohne Tipp gilt ein Tipp als „bremst“
FAKTOR_SCHNELLER = 0.5     # bis zu diesem Vielfachen als „hilft“
BAND = 0.1                 # ±10 % um jede Schwelle: dort steht „Grenzfall“ statt eines Urteils (Messwerte streuen, die Schwelle ist gewählt)
ABBRUCH_MEHR = 15          # so viele Läufe (von 100) mehr als ohne Tipp, die die Obergrenze erreichen: „langer Schwanz“, auch bei kleinem Faktor des Medians


# ---------------------------------------------------------------------------------------------------------------- Zahlen
def zahl(x: float, stellen: int = 0) -> str:
    """Deutsche Zahl mit Dezimalkomma und Leerzeichen als Tausendertrenner; Halbwerte werden aufgerundet (282,5 mit 0 Stellen: 283, nicht auf die gerade Zahl 282)."""
    x = float(x)
    if not math.isfinite(x):
        return "unendlich" if x > 0 else ("minus unendlich" if x < 0 else "unbestimmt")
    d = Decimal(repr(x)).quantize(Decimal(1).scaleb(-stellen), rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)
    return f"{d:,.{stellen}f}".replace(",", "_").replace(".", ",").replace("_", " ")


def zahl_med(x: float) -> str:
    """Median: ganze Zahl, oder mit einer Stelle, wenn er ein halber Wert ist (417,5)."""
    return zahl(x, 1 if float(x) % 1 else 0)


def zahl_kurz(x: float) -> str:
    """Kleine Zahl in Exponentenschreibweise mit Dezimalkomma (5,8e-13)."""
    if x == 0:
        return "0"
    return f"{x:.1e}".replace(".", ",").replace("e-0", "e-").replace("e+0", "e+")


def mal(x: float, stellen: int = 1) -> str:
    """„2,6“ für „2,6-mal“."""
    return zahl(x, stellen)


# ---------------------------------------------------------------------------------------------------------------- Tabelle
@lru_cache(maxsize=1)
def tabellen() -> dict:
    with open(DATEI, encoding="utf-8") as f:
        return json.load(f)["tabellen"]


@lru_cache(maxsize=1)
def streuung() -> dict:
    """Zusatzmessung (tools/sha_streuung.py): andere Zufallsfolgen derselben Labyrinthe, andere Raster, Abbrüche bei Obergrenze 40 000. Leer, wenn die Datei fehlt."""
    if not os.path.exists(DATEI_STREUUNG):
        return {}
    with open(DATEI_STREUUNG, encoding="utf-8") as f:
        return json.load(f)["zeilen"]


def zeile_phi(n: int, p: float, bel_name: str, tipp: str):
    """Rohzeile der Tipp-Tabelle oder None, wenn für diese Einstellung nichts vorgerechnet ist."""
    return tabellen().get(f"phi|N{n}|p{p}", {}).get(f"{bel_name}|{tipp}")


FOLGEN = ("f0", "f1", "f2")


def zeile_folge(n: int, p: float, bel_name: str, tipp: str, folge: str):
    """Rohzeile einer Zufallsfolge des Lerners: f0 ist die Zeile der Haupttabelle (oder, wo es sie nicht gibt, der Zusatzmessung), f1 und f2 sind andere Folgen derselben Labyrinthe."""
    if folge == "f0":
        return zeile_phi(n, p, bel_name, tipp) or streuung().get(f"N{n}|p{p}|{bel_name}|{tipp}|f0")
    return streuung().get(f"N{n}|p{p}|{bel_name}|{tipp}|{folge}")


def folgen_faktoren(n: int, p: float, bel_name: str, tipp: str) -> list:
    """Faktor (Median mit Tipp geteilt durch Median ohne Tipp) in jeder Zufallsfolge, in der beide Zeilen vorliegen: Liste (Folge, Faktor, Abbrüche mit Tipp, Abbrüche ohne Tipp)."""
    aus = []
    for f in FOLGEN:
        a, b = zeile_folge(n, p, bel_name, tipp, f), zeile_folge(n, p, bel_name, "ohne", f)
        if a is None or b is None:
            continue
        sa, sb = statistik(a), statistik(b)
        aus.append((f, faktor(sa["median"], sb["median"]), sa["abbrueche"], sb["abbrueche"]))
    return aus


def spanne(n: int, p: float, bel_name: str, tipp: str):
    """(kleinster, größter Faktor, Zahl der Folgen) oder None, wenn nur eine Folge vorliegt."""
    fk = [x[1] for x in folgen_faktoren(n, p, bel_name, tipp)]
    return (min(fk), max(fk), len(fk)) if len(fk) >= 2 else None


def spanne_text(n: int, p: float, bel_name: str, tipp: str) -> str:
    s = spanne(n, p, bel_name, tipp)
    if s is None:
        return ""
    return f" Mit {s[2]} verschiedenen Zufallsfolgen des Lerners auf denselben Labyrinthen: {mal(s[0])} bis {mal(s[1])}-mal."


def raster_hinweis(n: int, p: float):
    """Text zur Einschränkung auf das Raster 10 × 10 (None bei 10 × 10); für 6 × 6 und 8 × 8 mit den gemessenen Spannen von „Minus der Abstand“ (spärlich)."""
    if n == C.TABELLE_N:
        return None
    s = spanne(n, p, "spaerlich", "manhattan")
    if n not in (6, 8) or s is None:
        return (f"Die vorgerechneten Zeilen gelten für das Raster {C.TABELLE_N} × {C.TABELLE_N}; für {n} × {n} sind keine Zeilen vorgerechnet. Die Richtung der Befunde ist bei 6 × 6 bis 10 × 10 gemessen, "
                "die Größe der Effekte nicht übertragbar.")
    schwelle = FAKTOR_LANGSAMER * (1 + BAND)
    folge = (f"erreicht die Schwelle „bremst“ (das {zahl(schwelle, 1)}-Fache) in keiner der {s[2]} Zufallsfolgen" if s[1] < schwelle
             else f"liegt in mindestens einer der {s[2]} Zufallsfolgen über der Schwelle „bremst“ (das {zahl(schwelle, 1)}-Fache)")
    return (f"Die vorgerechneten Zeilen gelten für das Raster {C.TABELLE_N} × {C.TABELLE_N}. Im Raster {n} × {n} (Rutschen {zahl(p, 1)}) braucht „Minus der Abstand“ bei spärlicher Belohnung das {mal(s[0])}- bis "
            f"{mal(s[1])}-Fache der Episoden ohne Tipp und {folge}.")


def statistik(zeile: dict) -> dict:
    """Median, Abbrüche, p10, p90 einer Rohzeile. Median exakt, solange weniger als die Hälfte der Läufe abbricht; sonst nur untere Schranke."""
    e = np.asarray(zeile["eps"], float)
    z = np.asarray(zeile["cens"], bool)
    s = np.asarray(zeile.get("schritte", [0] * len(e)), float)
    return dict(median=float(np.median(e)), abbrueche=int(z.sum()), n=int(len(e)), p10=float(np.percentile(e, 10)), p90=float(np.percentile(e, 90)),
                untere_schranke=bool(z.sum() * 2 >= len(e)), schritte_mittel=float(s.mean()))


def faktor(median: float, median_ohne: float) -> float:
    """Episoden mit Tipp geteilt durch Episoden ohne Tipp (größer als 1: langsamer)."""
    return median / median_ohne if median_ohne > 0 else float("inf")


def urteil_faktor(f: float, mehr_abbrueche: int = 0) -> str:
    """„bremst“ ab dem 2,2-fachen der Episoden ohne Tipp. Sonst „schwanz“, wenn mindestens ABBRUCH_MEHR Läufe mehr als ohne Tipp die Obergrenze erreichen (der Median verdeckt den Schwanz).
    Sonst „hilft“ bis zum 0,45-fachen, „aehnlich“ zwischen dem 0,55- und 1,8-fachen; in den Bändern um die Schwellen (1,8 bis 2,2 und 0,45 bis 0,55) steht „grenze“:
    dort entscheidet die gewählte Schwelle, nicht die Messung."""
    if f >= FAKTOR_LANGSAMER * (1 + BAND):
        return "bremst"
    if mehr_abbrueche >= ABBRUCH_MEHR:
        return "schwanz"
    if f > FAKTOR_LANGSAMER * (1 - BAND):
        return "grenze"
    if f <= FAKTOR_SCHNELLER * (1 - BAND):
        return "hilft"
    if f < FAKTOR_SCHNELLER * (1 + BAND):
        return "grenze"
    return "aehnlich"


ARTEN = {"bremst": "warning", "schwanz": "warning", "hilft": "success", "aehnlich": "info", "grenze": "info"}


def median_text(st: dict) -> str:
    kopf = "mindestens " if st["untere_schranke"] else ""
    return f"{kopf}{zahl_med(st['median'])}"


def tipp_zeilen(n: int, p: float, bel_name: str, tipps) -> list:
    """Für jeden gewählten Tipp: Anzeigenamen, Statistik und Faktor gegen „ohne Tipp“ (None, wenn nichts vorgerechnet ist)."""
    ohne = zeile_phi(n, p, bel_name, "ohne")
    st_ohne = statistik(ohne) if ohne else None
    aus = []
    for t in tipps:
        roh = zeile_phi(n, p, bel_name, t)
        if roh is None or st_ohne is None:
            aus.append(dict(tipp=t, name=C.TIPPS[t][0], stat=None, faktor=None, urteil=None, mehr=None, stat_ohne=st_ohne))
            continue
        st = statistik(roh)
        f = faktor(st["median"], st_ohne["median"])
        mehr = st["abbrueche"] - st_ohne["abbrueche"]
        aus.append(dict(tipp=t, name=C.TIPPS[t][0], stat=st, faktor=f, urteil=None if t == "ohne" else urteil_faktor(f, mehr), mehr=mehr, stat_ohne=st_ohne))
    return aus


def urteil_text(urteil: str, f: float, st: dict, st_ohne: dict, mehr: int) -> str:
    """Satzteil zu einem Urteil (für die Tipp-Zeilen und die Karte); nennt den Faktor des Medians und, wo nötig, die Abbrüche."""
    if urteil == "bremst":
        return f"im Median {mal(f)}-mal so viele wie ohne Tipp: der Tipp **bremst**."
    if urteil == "schwanz":
        return (f"im Median {mal(f, 2)}-mal so viele wie ohne Tipp, aber {mehr} Läufe mehr als ohne Tipp ({st_ohne['abbrueche']}) kommen bis zur Obergrenze nicht an: "
                "der Median verdeckt einen **langen Schwanz**, der Tipp **bremst** diese Läufe.")
    if urteil == "hilft":
        return f"im Median nur {mal(f, 2)}-mal so viele wie ohne Tipp: der Tipp **hilft** (etwa {mal(1 / f)}-mal so schnell)."
    if urteil == "grenze":
        return f"im Median {mal(f, 2)}-mal so viele wie ohne Tipp: ein **Grenzfall** (nahe am Doppelten oder an der Hälfte), den die Messung nicht eindeutig einordnet."
    return f"im Median {mal(f, 2)}-mal so viele wie ohne Tipp: **keine eindeutige Wirkung** (der Faktor liegt zwischen dem 0,55-fachen und dem 1,8-fachen)."


def verdikt_tipps(n: int, p: float, bel_name: str, tipps) -> list:
    """Eine Zeile je gewähltem Tipp: (Art, Text). Grundlage: 100 Läufe (20 Labyrinthe x 5), vorgerechnet; Median der Episoden bis Zielgüte und Zahl der Läufe, die die Obergrenze erreichen."""
    aus = []
    bel_text = "spärlicher" if bel_name == "spaerlich" else "dichter"
    for z in tipp_zeilen(n, p, bel_name, tipps):
        if z["stat"] is None:
            aus.append(("info", f"**{z['name']}:** für diese Einstellung (Raster {n} × {n}, Rutschen {zahl(p, 1)}, {bel_text} Belohnung) nicht vorgerechnet; oben steht nur die Lernkurve eines Laufs."))
            continue
        st = z["stat"]
        teil = f"**{z['name']}:** Median {median_text(st)} Episoden, {st['abbrueche']} von {st['n']} Läufen nicht fertig"
        if z["tipp"] == "ohne":
            aus.append(("info", teil + " (Vergleichswert)."))
            continue
        aus.append((ARTEN[z["urteil"]], teil + ": " + urteil_text(z["urteil"], z["faktor"], st, z["stat_ohne"], z["mehr"]) + spanne_text(n, p, bel_name, z["tipp"])))
    return aus


# ---------------------------------------------------------------------------------------------------------------- Karte Höhe x Gefälle
def karte_zelle(p: float, k: float, c: float):
    return tabellen().get(f"karte|N{C.KARTE_N}|p{p}", {}).get(f"k={k}|c={c}")


def karte_matrix(p: float):
    """(Mediane, Abbrüche) als Arrays der Form (len(K_WERTE), len(C_WERTE))."""
    med = np.zeros((len(C.K_WERTE), len(C.C_WERTE)))
    abb = np.zeros_like(med, dtype=int)
    for i, k in enumerate(C.K_WERTE):
        for j, c in enumerate(C.C_WERTE):
            z = karte_zelle(p, k, c)
            st = statistik(z)
            med[i, j], abb[i, j] = st["median"], st["abbrueche"]
    return med, abb


def hoechstwert(bel) -> float:
    """Größter Wert, den ein Feld haben kann: der Schritt ins Ziel (Ziel + Schrittbelohnung)."""
    return float(bel.ziel + bel.schritt)


def phi_bereich(w, phi, bel) -> dict:
    """Wo liegt der Tipp im Vergleich zu den zwei Grenzen der Aufgabe (exakt, in dieser Welt, ohne das Ziel)?"""
    nz = np.arange(w.n) != w.ziel
    v = L.politik_iteration(w, bel).V
    return dict(phi_min=float(phi[nz].min()), phi_max=float(phi[nz].max()), phi_start=float(phi[w.start]), vstar_start=float(v[w.start]),
                stehenbleiben=X.wert_stehenbleiben(bel), hoechstwert=hoechstwert(bel),
                anteil_unter=X.anteil_unter_stehenbleiben(w, phi, bel), anteil_ueber=X.anteil_ueber(w, phi, bel))


def politik_gleich(w, bel, phi, tol: float = 1e-8) -> dict:
    """Ändert der Tipp, was am Ende das Richtige ist? Exakt: Q mit Tipp gleich Q ohne Tipp minus Φ (Zustände außer dem Ziel) und Verlust unter der wahren Belohnung."""
    q0 = L.politik_iteration(w, bel).Q
    q1 = L.politik_iteration(w, bel.mit(phi=phi)).Q
    nz = ~w.endzustand
    abw = float(np.abs(q1[nz] - (q0[nz] - phi[nz, None])).max())
    verlust = X.verlust_unter_wahrer_belohnung(w, bel, phi)
    return dict(abweichung=abw, verlust=verlust, gleich=bool(abw <= tol and abs(verlust) <= tol))


def verdikt_karte(w, bel, phi, p: float, k: float, c: float) -> tuple:
    """Einordnung der Zelle (c, k): Lage des Tipps zu den Grenzen der Aufgabe und, falls vorgerechnet, der Median der Karte (N = 8)."""
    b = phi_bereich(w, phi, bel)
    teil = (f"Der Tipp liegt auf den Feldern zwischen {zahl(b['phi_min'], 1)} und {zahl(b['phi_max'], 1)}; der Wert des Stehenbleibens ist {zahl(b['stehenbleiben'])} "
            f"und der größte Wert eines Feldes {zahl(b['hoechstwert'])}. Unter dem Wert des Stehenbleibens liegen {zahl(100 * b['anteil_unter'])} % der Felder.")
    z = karte_zelle(p, k, c)
    if z is None:
        return "info", teil
    st = statistik(z)
    ref = statistik(karte_zelle(p, 0.0, 0.0))
    f = faktor(st["median"], ref["median"])
    mehr = st["abbrueche"] - ref["abbrueche"]
    u = urteil_faktor(f, mehr)
    nenn = (f"Vorgerechnet (Raster {C.KARTE_N} × {C.KARTE_N}, 100 Läufe, Obergrenze {zahl(C.OBERGRENZE_KARTE)}): Median {median_text(st)} Episoden, {st['abbrueche']} von {st['n']} Läufen nicht fertig; "
            f"ohne Tipp {zahl_med(ref['median'])} ({ref['abbrueche']} nicht fertig). Einordnung: {urteil_text(u, f, st, ref, mehr)}")
    return ARTEN[u], nenn + " " + teil


# ---------------------------------------------------------------------------------------------------------------- Gleichschritt (Abschnitt 1)
def gleichschritt_lauf(n: int, p: float, seed: int, tipp: str, episoden: int, bel_name: str = "spaerlich") -> dict:
    """Zwei Roboter mit denselben Würfen: A bekommt den Tipp als Zusatzbelohnung, B startet mit den Tipp-Werten in der Tabelle. Ein Labyrinth, ein Lauf."""
    w = W.neue_welt(n, seed=seed, p=p)
    bel = X.SPAERLICH if bel_name == "spaerlich" else X.DICHT
    phi_fn = X.tipp_funktion(tipp, bel)
    if phi_fn is None:
        raise ValueError("Für „kein Tipp“ gibt es nichts zu vergleichen")
    res = X.gleichschritt([w], phi_fn, seed=seed, episoden=episoden, bel=bel)
    res["welt"] = w
    res["phi"] = phi_fn(w)
    return res


def groesste_abweichung(res: dict) -> float:
    return float(max(res["max_abw_schritt"], float(np.max(res["max_abw_tabelle"])) if len(res["max_abw_tabelle"]) else 0.0))


def verdikt_gleichschritt(res: dict, tipp_name: str, episoden: int) -> tuple:
    abw = groesste_abweichung(res)
    if bool(res["divergiert"].any()):
        i = int(np.flatnonzero(res["divergiert"])[0])
        luecke = float(res["div_luecke"][i])
        return "warning", (f"Die beiden Roboter haben in Episode {int(res['div_episode'][i]) + 1} an einem Gleichstand verschieden gewählt "
                           f"(Abstand der besten Werte {zahl_kurz(luecke)}, kleiner als die Gleichstands-Toleranz {zahl_kurz(C.TOLERANZ)}); ab dort erleben sie nicht mehr dasselbe.")
    if abw > C.TOLERANZ:
        return "warning", f"Die Tabellen der beiden Roboter unterscheiden sich um {zahl_kurz(abw)}: mehr als die Toleranz {zahl_kurz(C.TOLERANZ)}."
    return "success", (f"**Ja, gleich schlau.** Mit dem Tipp „{tipp_name}“ unterscheiden sich die Tabellen der beiden Roboter nach {episoden} Episoden um höchstens {zahl_kurz(abw)}: "
                       f"das ist Rechenrauschen, kein Unterschied. In allen {zahl(res['schritte_verglichen'])} verglichenen Schritten wählten beide dieselbe Aktion.")


# ---------------------------------------------------------------------------------------------------------------- Sackgasse von Hand (Abschnitt 4)
SACK_WAND = np.array([[False, True, False], [False, False, False]])


def sackgasse(c: float, n_stoesse: int, alpha: float = C.ALPHA, gamma: float = C.GAMMA) -> dict:
    """Das Labyrinth 2 × 3 mit Sackgasse (oben links, Regal rechts daneben). Ein Roboter, der mit den Tipp-Werten Φ = c − Abstand in der Tabelle beginnt (ohne Zusatz),
    geht einmal vom Start in die Sackgasse und läuft dort n-mal gegen das Regal. Rückgabe: Werte des Stoßes nach 0 bis n Stößen und der Alternativen."""
    w = W.baue_welt(SACK_WAND)
    z = {zelle: i for i, zelle in enumerate(w.zellen)}
    s0, sg = z[(1, 0)], z[(0, 0)]
    phi = X.phi_manhattan(w, 1.0, c)
    R0 = X.SPAERLICH.tabelle(w)
    Rm = X.SPAERLICH.mit(phi=phi).tabelle(w)
    Q = np.repeat(phi[:, None], 4, axis=1)

    def update(s, a):
        s2 = int(w.bewegung[s, a])
        ziel = bool(w.endzustand[s2])
        tgt = R0[s, a] + gamma * Q[s2].max() * (not ziel)
        Q[s, a] += alpha * (tgt - Q[s, a])

    update(s0, W.NORD)
    q_hinein = float(Q[s0, W.NORD])
    verlauf = [float(Q[sg, W.OST])]
    for _ in range(n_stoesse):
        update(sg, W.OST)
        verlauf.append(float(Q[sg, W.OST]))
    q_vor_rueckweg = Q[sg].copy()
    update(sg, W.SUED)
    rueck = float(Q[sg, W.SUED])
    andere = [float(Q[sg, a]) for a in (W.NORD, W.WEST)]   # nicht probiert: bleiben bei Φ
    bester_andere = max(andere + [rueck])
    stoss = verlauf[-1]
    if stoss > bester_andere + C.TOLERANZ:
        wahl = "Stoß"
    elif stoss < bester_andere - C.TOLERANZ:
        wahl = "anderes"
    else:
        wahl = "gleich"
    return dict(q_hinein=q_hinein, phi_sackgasse=float(phi[sg]), phi_start=float(phi[s0]), zusatz_stoss=float(Rm[sg, W.OST] - R0[sg, W.OST]), zusatz_hinein=float(Rm[s0, W.NORD] - R0[s0, W.NORD]),
                zusatz_zurueck=float(Rm[sg, W.SUED] - R0[sg, W.SUED]), verlauf=verlauf, q_stoss=stoss, q_unprobiert=float(phi[sg]), q_rueckweg=rueck, q_vor_rueckweg=q_vor_rueckweg,
                fixpunkt=X.wert_stehenbleiben(X.SPAERLICH), wahl=wahl, welt=w, sackgasse_index=sg, start_index=s0)


def sackgasse_lerner(c, laeufe: int = 200, seed: int = 11, episodenlaenge: int = 12, max_episoden: int = 5000) -> dict:
    """Lerner im Labyrinth mit Sackgasse: Episoden bis Zielgüte (Median, p90, Abbrüche) ohne Tipp (c = None) oder mit Tipp Φ = c − Abstand in der Belohnung."""
    w = W.baue_welt(SACK_WAND)
    bel = X.SPAERLICH if c is None else X.SPAERLICH.mit(phi=X.phi_manhattan(w, 1.0, c))
    r = Lr.lerne([w] * laeufe, [bel] * laeufe, seed=seed, q0=0.0, max_episoden=max_episoden, episodenlaenge=episodenlaenge)
    e = r["episoden"]
    return dict(median=float(np.median(e)), p90=float(np.percentile(e, 90)), abbrueche=int(r["zensiert"].sum()), n=laeufe)


def verdikt_sackgasse(s: dict, c: float, n: int) -> tuple:
    phi = s["phi_sackgasse"]
    if s["wahl"] == "Stoß":
        return "warning", (f"Tipp in der Sackgasse: {zahl(phi, 1)}, also **unter 0** (dem Wert des Stehenbleibens). Jeder Stoß bringt hier +{zahl(s['zusatz_stoss'], 2)} Zusatz, "
                           f"der Wert des Stoßes klettert nach {stoss_text(n)} von {zahl(phi, 2)} auf {zahl(s['q_stoss'], 3)} und liegt über allen anderen Aktionen "
                           f"({zahl(s['q_unprobiert'], 2)} für das Unbekannte). Der Roboter bleibt beim Stoß.")
    if s["wahl"] == "anderes":
        return "success", (f"Tipp in der Sackgasse: {zahl(phi, 1)}, also **über 0**. Jeder Stoß kostet hier {zahl(s['zusatz_stoss'], 2)} Zusatz, "
                           f"der Wert des Stoßes sinkt nach {stoss_text(n)} von {zahl(phi, 2)} auf {zahl(s['q_stoss'], 3)} und liegt unter dem des Unbekannten ({zahl(s['q_unprobiert'], 2)}). "
                           "Der Roboter probiert eine andere Aktion.")
    return "info", (f"Tipp in der Sackgasse: {zahl(phi, 1)}, genau der Wert des Stehenbleibens. Ein Stoß ändert den Wert nicht ({zahl(s['q_stoss'], 3)} gegen {zahl(s['q_unprobiert'], 2)}): "
                    "der Roboter hat keinen Grund, beim Stoß zu bleiben, und keinen, ihn zu meiden.")


# ---------------------------------------------------------------------------------------------------------------- Tabellen zum Nachlesen (Fachteil)
def phi_tabelle(n: int, p: float, bel_name: str) -> list:
    """Alle vorgerechneten Zeilen dieser Einstellung für die Anzeige: Name, Median (Abbrüche), Faktor, Tipp am Start, Anteile, Trainingsschritte."""
    aus = []
    tipps = C.TIPPS_SPAERLICH if bel_name == "spaerlich" else C.TIPPS_DICHT
    for z in tipp_zeilen(n, p, bel_name, tipps):
        if z["stat"] is None:
            continue
        roh = zeile_phi(n, p, bel_name, z["tipp"])
        st = z["stat"]
        aus.append(dict(
            Tipp=z["name"], Median=f"{'≥ ' if st['untere_schranke'] else ''}{zahl_med(st['median'])}", Abbrüche=f"{st['abbrueche']} von {st['n']}",
            Vielfaches=("–" if z["tipp"] == "ohne" else zahl(z["faktor"], 2)), p90=("≥ " if st["abbrueche"] * 10 >= st["n"] else "") + zahl(st["p90"]), Trainingsschritte=zahl(st["schritte_mittel"]),
            Tipp_am_Start=("–" if "phi_start" not in roh else zahl(roh["phi_start"], 1)),
            Anteil_unter_Stehenbleiben=("–" if "anteil_unter_stehenbleiben" not in roh else f"{zahl(100 * roh['anteil_unter_stehenbleiben'])} %"),
            Anteil_mindestens_V=("–" if "anteil_ueber" not in roh else f"{zahl(100 * roh['anteil_ueber'])} %")))
    return aus


def schritt_tabelle(n: int = C.TABELLE_N, p: float = 0.0) -> list:
    """Dosis-Wirkung: Schrittabzug r gegen Lernzeit ohne und mit dem Tipp „Minus der Abstand“ (spärlich mit Abzug, Ziel +10)."""
    tab = tabellen().get(f"schritt|N{n}|p{p}", {})
    aus = []
    for r in C.SCHRITT_WERTE:
        o, m = tab.get(f"r={r}|ohne"), tab.get(f"r={r}|mit")
        if o is None or m is None:
            continue
        so, sm = statistik(o), statistik(m)
        aus.append(dict(r=r, stehenbleiben=X.wert_stehenbleiben(X.DICHT.mit(schritt=r)), ohne=so, mit=sm))
    return aus


def dicht_tabelle(n: int = C.TABELLE_N, p: float = 0.0) -> list:
    """Dichte Belohnung, Tipp c − Abstand: Lernzeit nach Höhe c (Wert des Stehenbleibens −100)."""
    tab = tabellen().get(f"dicht|N{n}|p{p}", {})
    aus = []
    for key in ["ohne"] + [f"c={c}" for c in C.DICHT_C_WERTE]:
        z = tab.get(key)
        if z is None:
            continue
        aus.append(dict(c=None if key == "ohne" else float(key[2:]), stat=statistik(z), phi_min=z.get("phi_min"), phi_max=z.get("phi_max")))
    return aus


def _kategorien(diag: dict, ids) -> dict:
    """Zustand der gierigen Politik bei der Obergrenze: Stoß (mindestens 90 % der erwarteten Besuche in Stoß-Feldern), Kreisen (höchstens 10 %), gemischt, erreicht (das Ziel wird erreicht, aber nicht gut genug)."""
    kat = {"stoss": 0, "kreisen": 0, "gemischt": 0, "erreicht": 0}
    for i in ids:
        pz, anteil = diag[str(i)]
        if pz > 1e-9:
            kat["erreicht"] += 1
        elif anteil >= 0.9:
            kat["stoss"] += 1
        elif anteil <= 0.1:
            kat["kreisen"] += 1
        else:
            kat["gemischt"] += 1
    return kat


def abbruch_bericht(n: int = C.TABELLE_N, p: float = 0.0):
    """Die Abbrüche der Zeile „Minus der Abstand“ (spärlich): wie sie aussehen (Zustand bei der Obergrenze 20 000), wie viele mit der Obergrenze 100 000 noch enden und wie die Zählung bei der
    Obergrenze 40 000 aussieht (Zusatzmessung): die Zählung hängt an der Obergrenze."""
    t = tabellen()
    roh = zeile_phi(n, p, "spaerlich", "manhattan")
    if roh is None:
        return None
    zens_ids = [i for i, c in enumerate(roh["cens"]) if c]
    kat = _kategorien(roh.get("diagnose", {}), zens_ids)
    ab = t.get(f"abbruch|N{n}|p{p}")
    ende = None
    if ab is not None:
        fertig = [ab["episoden"][str(i)] for i in zens_ids if not ab["zensiert"][str(i)]]
        ende = dict(cap=ab["cap"], fertig=len(fertig), von=len(zens_ids), minimum=min(fertig) if fertig else None, maximum=max(fertig) if fertig else None,
                    median=float(np.median(fertig)) if fertig else None)
    z40 = streuung().get(f"abbruch40|N{n}|p{p}")
    cap40 = None
    if z40 is not None:
        offen = [i for i, z in zip(z40["laeufe"], z40["zensiert"]) if z]
        cap40 = dict(cap=z40["cap"], offen=len(offen), von=len(z40["laeufe"]), fertig=len(z40["laeufe"]) - len(offen), kategorien=_kategorien(z40["diagnose"], offen))
    return dict(abbrueche=len(zens_ids), kategorien=kat, ende=ende, obergrenze=C.OBERGRENZE_TABELLE, cap40=cap40)


# ---------------------------------------------------------------------------------------------------------------- Markdown-Tabellen für die README (die Tests lesen sie von hier)
def _med_abb(z: dict) -> str:
    st = statistik(z)
    kopf = "≥ " if st["untere_schranke"] else ""
    return f"{kopf}{zahl_med(st['median'])} ({st['abbrueche']})"


def markdown_tipps(n: int = C.TABELLE_N, bel_name: str = "spaerlich") -> list:
    """Zeilen einer Markdown-Tabelle: Tipp | Median (Abbrüche) für p = 0, 0,1, 0,2."""
    tipps = C.TIPPS_SPAERLICH if bel_name == "spaerlich" else C.TIPPS_DICHT
    zeilen = []
    for t in tipps:
        zellen = [C.TIPPS[t][0]]
        for p in C.P_WERTE:
            z = zeile_phi(n, p, bel_name, t)
            zellen.append("–" if z is None else _med_abb(z))
        zeilen.append("| " + " | ".join(zellen) + " |")
    return zeilen


def markdown_karte(p: float) -> list:
    """Karte Höhe c (Spalten) x Gefälle k (Zeilen): Median (Abbrüche)."""
    zeilen = []
    for k in C.K_WERTE:
        zellen = [f"k = {zahl(k, 2)}"] + [_med_abb(karte_zelle(p, k, c)) for c in C.C_WERTE]
        zeilen.append("| " + " | ".join(zellen) + " |")
    return zeilen


def markdown_schritt() -> list:
    zeilen = []
    for s in schritt_tabelle():
        zeilen.append(f"| {zahl(s['r'], 2)} | {zahl(s['stehenbleiben'])} | {_med_abb(tabellen()['schritt|N10|p0.0'][f'r={s['r']}|ohne'])} | {_med_abb(tabellen()['schritt|N10|p0.0'][f'r={s['r']}|mit'])} |")
    return zeilen


def markdown_dicht() -> list:
    zeilen = []
    for key, z in tabellen()["dicht|N10|p0.0"].items():
        c = "ohne Tipp" if key == "ohne" else zahl(float(key[2:]))
        bereich = "–" if "phi_min" not in z else f"{zahl(z['phi_min'])} bis {zahl(z['phi_max'])}"
        zeilen.append(f"| {c} | {bereich} | {_med_abb(z)} |")
    return zeilen


def stoss_text(n: int) -> str:
    """„1 Stoß“ / „7 Stößen“ (Dativ, für „nach …“)."""
    return "1 Stoß" if n == 1 else f"{n} Stößen"


def weg_gegen_abstand(p: float):
    """Satz über „Minus der Weg“ gegen „Minus der Abstand“ (10 × 10, spärlich): beide liegen auf (fast) allen Feldern unter dem Wert des Stehenbleibens, bremsen aber verschieden stark."""
    a = zeile_phi(C.TABELLE_N, p, "spaerlich", "manhattan")
    w = zeile_phi(C.TABELLE_N, p, "spaerlich", "weg")
    o = zeile_phi(C.TABELLE_N, p, "spaerlich", "ohne")
    if a is None or w is None or o is None:
        return None
    fa = faktor(statistik(a)["median"], statistik(o)["median"])
    fw = faktor(statistik(w)["median"], statistik(o)["median"])
    return (f"Minus der Abstand und Minus der Weg liegen beide auf {zahl(100 * a['anteil_unter_stehenbleiben'])} % bzw. {zahl(100 * w['anteil_unter_stehenbleiben'])} % der Felder unter dem Wert des Stehenbleibens, "
            f"doch der Abstand braucht im Median das {mal(fa)}-Fache der Episoden ohne Tipp, der Weg das {mal(fw, 2)}-Fache. Unter dem Wert des Stehenbleibens zu liegen ist also eine Bedingung für die Einsperrung, "
            "nicht der ganze Grund: auch die Form des Tipps zählt (hier: ob er die Regale kennt).")
