"""Jede Zahl der README und der App-Texte, nachgerechnet über dieselben Funktionen (sha_evaluation, sha_potenziale) und die Messdaten `sha_tabelle.json`.

Die Messdaten sind eine eingefrorene Datei (`tools/sha_tabellen.py` rechnet sie); zusätzlich werden Stichproben der Läufe einzeln neu gerechnet, damit die Datei nicht nur sich selbst bestätigt."""

import inspect
from pathlib import Path

import numpy as np
import pytest

import sha_constants as C
import sha_evaluation as E
import sha_potenziale as X
import sha_welt as W

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def _med(n, p, bel, tipp):
    return E.statistik(E.zeile_phi(n, p, bel, tipp))["median"]


def _abb(n, p, bel, tipp):
    return E.statistik(E.zeile_phi(n, p, bel, tipp))["abbrueche"]


# ---------------------------------------------------------------------------------------------------------------- Tabellen der README
def test_readme_tabellen_stimmen_mit_den_messdaten():
    zeilen = (E.markdown_tipps(10, "spaerlich") + E.markdown_tipps(10, "dicht") + E.markdown_karte(0.0) + E.markdown_schritt() + E.markdown_dicht())
    fehlt = [z for z in zeilen if z not in README]
    assert not fehlt, fehlt


def test_readme_und_app_nennen_die_ausgewerteten_zeilen_nur_mit_vorgerechneten_daten():
    # Jede Tipp-Zeile der spärlichen Tabelle gibt es für alle drei Rutsch-Raten (N = 10), die dichte für die drei dichten Tipps, N = 8 nur für p = 0.
    for p in C.P_WERTE:
        for t in C.TIPPS_SPAERLICH:
            assert E.zeile_phi(10, p, "spaerlich", t) is not None
        for t in C.TIPPS_DICHT:
            assert E.zeile_phi(10, p, "dicht", t) is not None
    for t in C.TIPPS_SPAERLICH:
        assert E.zeile_phi(8, 0.0, "spaerlich", t) is not None
    assert all(len(z["eps"]) == C.LAEUFE_JE_ZEILE == len(z["cens"]) for tab in E.tabellen().values() for z in tab.values() if isinstance(z, dict) and "eps" in z)


# ---------------------------------------------------------------------------------------------------------------- Stichproben einzeln nachgerechnet
STICHPROBEN = [  # (Schlüssel der Tabelle, Zeile, Belohnung, Tipp, Seed)
    ("phi|N10|p0.0", "spaerlich|ohne", "spaerlich", "ohne", 1000), ("phi|N10|p0.0", "spaerlich|manhattan", "spaerlich", "manhattan", 1005),
    ("phi|N10|p0.0", "spaerlich|vstar", "spaerlich", "vstar", 1006), ("phi|N10|p0.0", "dicht|manhattan", "dicht", "manhattan", 1112),
    ("phi|N10|p0.1", "spaerlich|plus10", "spaerlich", "plus10", 1100 + 103),
]


@pytest.mark.parametrize("schluessel,zeile,bel_name,tipp,seed", STICHPROBEN)
def test_stichprobe_laeufe_einzeln_nachgerechnet(schluessel, zeile, bel_name, tipp, seed):
    n, p = int(schluessel.split("|")[1][1:]), float(schluessel.split("p")[-1])
    bel = X.SPAERLICH if bel_name == "spaerlich" else X.DICHT
    roh = E.tabellen()[schluessel][zeile]
    ids = [0, 1, 2, 3, 41]      # Lauf 41 ist Wiederholung 2 von Labyrinth 1
    r = X.messe(X.welten20(n, p), X.tipp_funktion(tipp, bel), seed=seed, bel=bel, cap=3000, lauf_ids=ids)
    for i, e, z in zip(ids, r["episoden"], r["zensiert"]):
        if roh["eps"][i] < 3000 and not roh["cens"][i]:
            assert int(e) == roh["eps"][i] and not z, (zeile, i)
        else:
            assert z and int(e) == 3000, (zeile, i)


def test_stichprobe_karte_und_schritt_und_dicht():
    karte = E.tabellen()["karte|N8|p0.0"]["k=0.25|c=5.0"]
    r = X.messe(X.welten20(8, 0.0), lambda w: X.phi_manhattan(w, 0.25, 5.0), seed=800 + 100, cap=3000, lauf_ids=[0, 1, 2, 3])
    assert [int(e) for e in r["episoden"]] == karte["eps"][:4]
    schritt = E.tabellen()["schritt|N10|p0.0"]["r=-0.2|mit"]
    r = X.messe(X.welten20(10, 0.0), lambda w: X.phi_manhattan(w, 1.0, 0.0), seed=1000 + 200 + 4, bel=X.DICHT.mit(schritt=-0.2), cap=3000, lauf_ids=[0, 1, 2, 3])
    assert [int(e) for e in r["episoden"]] == schritt["eps"][:4]
    dicht = E.tabellen()["dicht|N10|p0.0"]["c=30.0"]
    r = X.messe(X.welten20(10, 0.0), lambda w: X.phi_manhattan(w, 1.0, 30.0), seed=1000 + 400 + 6, bel=X.DICHT, cap=3000, lauf_ids=[0, 1, 2, 3])
    assert [int(e) for e in r["episoden"]] == dicht["eps"][:4]


# ---------------------------------------------------------------------------------------------------------------- Befunde
def test_minus_abstand_bremst_spaerlich_und_hilft_dicht():
    f = {p: _med(10, p, "spaerlich", "manhattan") / _med(10, p, "spaerlich", "ohne") for p in C.P_WERTE}
    assert [E.zahl(f[p], 1) for p in C.P_WERTE] == ["2,6", "17,6", "7,3"]
    assert all(E.urteil_faktor(v) == "bremst" for v in f.values())
    assert [_abb(10, p, "spaerlich", "manhattan") for p in C.P_WERTE] == [15, 26, 25]
    assert [_med(10, p, "spaerlich", "manhattan") for p in C.P_WERTE] == [1075.0, 6825.0, 2950.0]
    assert _med(10, 0.0, "spaerlich", "vstar") == 11.0 and _med(10, 0.0, "spaerlich", "ohne") == 417.5
    d = [_med(10, p, "dicht", "ohne") / _med(10, p, "dicht", "manhattan") for p in C.P_WERTE]
    assert E.zahl(min(d), 1) == "2,7" and E.zahl(max(d), 0) == "23"
    assert all(E.urteil_faktor(1 / v) == "hilft" for v in d)
    assert E.urteil_faktor(_med(10, 0.2, "dicht", "plus9") / _med(10, 0.2, "dicht", "ohne")) == "aehnlich"
    assert "2,6-, 17,6- und 7,3-mal" in README and "2,7- bis 23-mal" in README


def test_gefaelle_im_wertebereich_hilft_auch_ohne_v_stern():
    flach = [_med(10, p, "spaerlich", "flach") for p in C.P_WERTE]
    skal = [_med(10, p, "spaerlich", "skaliert") for p in C.P_WERTE]
    assert min(flach + skal) == 3.0 and max(flach + skal) == 44.0
    ohne = [_med(10, p, "spaerlich", "ohne") for p in C.P_WERTE]
    assert min(ohne) == 387.5 and max(ohne) == 417.5
    assert all(E.urteil_faktor(m / o) == "hilft" for ms in (flach, skal) for m, o in zip(ms, ohne))
    vs = [_med(10, p, "spaerlich", "vstar") for p in C.P_WERTE]
    assert E.zahl(max(m / v for ms in (flach, skal) for m, v in zip(ms, vs)), 1) == "3,6" and (flach[1], vs[1]) == (29.0, 8.0)
    assert "3,6-mal so viele wie V" in README


def test_zu_hoch_gegriffen_kostet_das_ein_bis_zwei_fache():
    f10 = [_med(10, p, "spaerlich", t) / _med(10, p, "spaerlich", "ohne") for p in C.P_WERTE for t in ("optimistisch", "zwei")]
    assert E.zahl(min(f10), 1) == "1,5" and E.zahl(max(f10), 1) == "1,7"
    assert all(E.urteil_faktor(v) == "aehnlich" for v in f10)
    f8 = [_med(8, 0.0, "spaerlich", t) / _med(8, 0.0, "spaerlich", "ohne") for t in ("optimistisch", "zwei")]
    assert [E.zahl(v, 1) for v in f8] == ["2,8", "3,4"] and (_med(8, 0.0, "spaerlich", "optimistisch"), _med(8, 0.0, "spaerlich", "zwei"), _med(8, 0.0, "spaerlich", "ohne")) == (430.0, 520.0, 155.0)


def test_raster_8_zahlen_der_readme():
    assert [_med(8, 0.0, "spaerlich", t) for t in ("ohne", "manhattan", "weg", "naehe", "vstar")] == [155.0, 795.0, 365.0, 38.0, 11.0]
    assert (_abb(8, 0.0, "spaerlich", "manhattan"), _abb(8, 0.0, "spaerlich", "weg")) == (2, 1)
    assert E.zahl(795 / 155, 1) == "5,1" and E.zahl(365 / 155, 1) == "2,4"
    assert (_med(8, 0.0, "dicht", "ohne"), _med(8, 0.0, "dicht", "manhattan")) == (43.0, 2.0)


def test_grenzfaelle():
    teile = [(10, 0.1, "naehe", "0,50"), (10, 0.2, "weg", "0,48"), (10, 0.2, "konst10", "0,46")]
    for n, p, t, text in teile:
        f = _med(n, p, "spaerlich", t) / _med(n, p, "spaerlich", "ohne")
        assert E.urteil_faktor(f) == "grenze" and E.zahl(f, 2) == text
        assert text in README
    # Es sind in der Tipp-Tabelle (10 × 10, spärlich) genau diese drei
    alle = [(p, t) for p in C.P_WERTE for t in C.TIPPS_SPAERLICH if t != "ohne" and E.urteil_faktor(_med(10, p, "spaerlich", t) / _med(10, p, "spaerlich", "ohne")) == "grenze"]
    assert sorted(alle) == sorted([(0.1, "naehe"), (0.2, "weg"), (0.2, "konst10")])


def test_abbrueche_sind_lange_schwaenze():
    b = E.abbruch_bericht(10, 0.0)
    assert b["abbrueche"] == 15 and b["kategorien"] == dict(stoss=12, kreisen=2, gemischt=0, erreicht=1)
    e = b["ende"]
    assert (e["cap"], e["fertig"], e["von"], e["minimum"], e["maximum"], e["median"]) == (100000, 12, 15, 21800, 89100, 34600.0)
    assert b["obergrenze"] == 20000
    for text in ("12 Läufen", "21 800 bis 89 100", "34 600", "100 000"):
        assert text in README


def test_dosis_und_dichte_hoehe():
    s = E.schritt_tabelle()
    mit = [z["mit"]["median"] for z in s]
    assert mit == sorted(mit, reverse=True) and [z["r"] for z in s] == list(C.SCHRITT_WERTE)      # je tiefer der Wert des Stehenbleibens, desto weniger bremst der Tipp
    ohne = [z["ohne"]["median"] for z in s]
    assert E.urteil_faktor(mit[0] / ohne[0]) == "bremst" and E.urteil_faktor(mit[-1] / ohne[-1]) == "hilft" and E.urteil_faktor(mit[4] / ohne[4]) == "hilft"
    assert [round(z["stehenbleiben"], 6) for z in s] == [round(100 * r, 6) for r in C.SCHRITT_WERTE]
    d = {z["c"]: z for z in E.dicht_tabelle()}
    ohne_d = E.statistik(E.tabellen()["dicht|N10|p0.0"]["ohne"])["median"]
    assert ohne_d == 69.0
    assert d[-150.0]["stat"]["untere_schranke"] and d[-150.0]["stat"]["abbrueche"] == 54 and d[-100.0]["stat"]["median"] == 1000.0 and d[-100.0]["stat"]["abbrueche"] == 12
    assert [d[c]["stat"]["median"] for c in (-50.0, 0.0, 9.0)] == [3.0, 3.0, 6.0] and [d[c]["stat"]["median"] for c in (30.0, 60.0)] == [215.0, 405.0]
    assert d[-100.0]["phi_max"] < X.wert_stehenbleiben(X.DICHT) < d[-50.0]["phi_min"]     # Schwelle −100 liegt genau zwischen den beiden Zeilen
    assert X.DICHT.ziel + X.DICHT.schritt == 9.0


def test_lerner_in_der_sackgasse():
    m = {c: E.sackgasse_lerner(c) for c in (None, 0.0, -3.0, 10.0)}
    assert (m[None]["median"], m[0.0]["median"], m[-3.0]["median"], m[10.0]["median"]) == (5.5, 18.0, 76.0, 1.0)
    assert all(v["abbrueche"] == 0 and v["n"] == 200 for v in m.values())


def test_karte():
    t = "karte|N8|p0.0"
    med = lambda k, c: E.statistik(E.tabellen()[t][f"k={k}|c={c}"])["median"]    # noqa: E731
    assert [med(0.25, 5.0), med(0.25, 10.0), med(0.5, 5.0), med(0.5, 10.0)] == [2.0, 2.0, 6.0, 2.0]
    assert (med(1.0, 0.0), med(1.0, 10.0), med(0.0, 0.0)) == (635.0, 6.0, 167.5)
    assert E.statistik(E.tabellen()[t]["k=1.0|c=0.0"])["abbrueche"] == 17
    assert "635 Episoden (17 Läufe nicht fertig), c = 10 nur 6" in README and "2 bis 6 Episoden" in README


@pytest.mark.parametrize("p", [0.0, 0.2])
def test_karte_der_weg_bleibt_fuer_jede_zelle_derselbe(p):
    for seed in (9100, 9101):
        w = W.neue_welt(C.KARTE_N, seed=seed, p=p)
        for k in C.K_WERTE:
            for c in C.C_WERTE:
                pg = E.politik_gleich(w, X.SPAERLICH, X.phi_manhattan(w, k, c))
                assert pg["gleich"], (p, seed, k, c, pg)


# ---------------------------------------------------------------------------------------------------------------- Konstanten der Texte
def test_konstanten_der_texte():
    assert inspect.signature(W.ziehe_wand).parameters["anteil"].default == 0.22 and "22 %" in README
    assert (C.MESS_ANTEIL, C.OBERGRENZE_TABELLE, C.OBERGRENZE_KARTE, C.LAEUFE_JE_ZEILE) == (0.95, 20000, 3000, 100)
    assert (C.ALPHA, C.EPS, C.GAMMA, C.TOLERANZ) == (0.5, 0.1, 0.99, 1e-9)
    assert "α = 0,5, ε = 0,1" in README and "γ = 0,99" in README and "unter 1e-9" in README
    ws = X.welten20(10, 0.0)
    assert len(ws) == 20 and [w.seed for w in ws] == [9000 + 1000 + j for j in range(20)]
    anteil = np.mean([w.wand.mean() for w in ws])
    assert 0.15 < anteil < 0.30        # im Mittel nahe 22 % (Zufall je Feld), kein fester Anteil
    assert (C.N_MIN, C.N_MAX) == (6, 10) and C.P_WERTE == (0.0, 0.1, 0.2)
    assert len(C.TIPPS_SPAERLICH) - 1 == 12 and "12 Formen plus" in README
    assert X.SPAERLICH.ziel == 10.0 and X.SPAERLICH.schritt == 0.0 and X.DICHT.schritt == -1.0


def test_tipps_haben_die_form_ihrer_beschreibung():
    w = W.neue_welt(10, seed=9100)
    m = w.manhattan.astype(float)
    nz = np.arange(w.n) != w.ziel
    assert np.allclose(X.tipp_phi("manhattan", w)[nz], -m[nz]) and np.allclose(X.tipp_phi("plus10", w)[nz], 10 - m[nz]) and np.allclose(X.tipp_phi("plus9", w)[nz], 9 - m[nz])
    assert np.allclose(X.tipp_phi("flach", w)[nz], 5 - 0.25 * m[nz]) and np.allclose(X.tipp_phi("konst10", w)[nz], 10.0)
    assert np.allclose(X.tipp_phi("naehe", w)[nz], m.max() - m[nz]) and np.allclose(X.tipp_phi("weg", w)[nz], -w.entfernung[nz])
    sk = X.tipp_phi("skaliert", w)
    assert sk[nz].min() == pytest.approx(0.0) and sk[nz].max() <= 10.0 and sk[nz].max() > 9.0
    v = X.vstar(w)
    assert np.allclose(X.tipp_phi("vstar", w)[nz], v[nz]) and np.allclose(X.tipp_phi("halb", w)[nz], 0.5 * v[nz]) and np.allclose(X.tipp_phi("zwei", w)[nz], 2 * v[nz])
    assert np.allclose(X.tipp_phi("frei", w)[nz], 10.0 * 0.99 ** np.maximum(w.manhattan[nz] - 1, 0))
    c = X.c_optimistisch(w)
    assert np.allclose(X.tipp_phi("optimistisch", w)[nz], c - m[nz]) and (X.tipp_phi("optimistisch", w)[nz] >= v[nz] - 1e-9).all()
    for t in C.TIPPS:
        assert t in C.TIPP_KURZ and t in C.FARBEN and t in X.TIPP_FUNKTIONEN


# ---------------------------------------------------------------------------------------------------------------- Streuung: andere Zufallsfolgen (sha_streuung.json)
def _spanne(n, p, bel, tipp):
    s = E.spanne(n, p, bel, tipp)
    return E.zahl(s[0], 1), E.zahl(s[1], 1), s[2]


def test_spannen_der_faktoren_bei_drei_zufallsfolgen_10x10():
    assert [_spanne(10, p, "spaerlich", "manhattan") for p in C.P_WERTE] == [("2,6", "3,8", 3), ("8,9", "17,6", 3), ("7,3", "10,0", 3)]
    assert [_spanne(10, p, "spaerlich", "weg") for p in C.P_WERTE] == [("1,1", "1,3", 3), ("1,2", "3,1", 3), ("0,5", "0,7", 3)]
    for p in C.P_WERTE:
        zeilen = E.folgen_faktoren(10, p, "spaerlich", "manhattan")
        assert all(11 <= a <= 34 and b == 0 for _, _, a, b in zeilen), zeilen
        assert all(3 <= a <= 14 and b == 0 for _, _, a, b in E.folgen_faktoren(10, p, "spaerlich", "weg"))
    assert "zwischen dem 2,6- und dem 3,8-Fachen" in README and "zwischen dem 8,9- und dem 17,6-Fachen" in README and "zwischen dem 7,3- und dem 10,0-Fachen" in README
    assert "11 bis 34 Abbrüche" in README and "3 bis 14 Abbrüche" in README
    assert "das 1,1- bis 1,3-Fache bei *p* = 0, das 1,2- bis 3,1-Fache bei *p* = 0,1 und das 0,5- bis 0,7-Fache bei *p* = 0,2" in README


def test_minus_der_weg_bremst_weniger_als_minus_der_abstand_aber_nicht_kaum():
    # README und App: „bremst doch deutlich weniger“; die ganze Spanne liegt je p unter der von „Minus der Abstand“, bei p = 0,1 reicht sie aber über die Schwelle „bremst“.
    schwelle = E.FAKTOR_LANGSAMER * (1 + E.BAND)
    for p in C.P_WERTE:
        assert max(E.spanne(10, p, "spaerlich", "weg")[:2]) < min(E.spanne(10, p, "spaerlich", "manhattan")[:2]), p
    assert max(E.spanne(10, 0.1, "spaerlich", "weg")[:2]) > schwelle and E.zahl(schwelle, 1) == "2,2"
    assert "bremst doch kaum" not in README and "bremst doch kaum" not in APP
    assert "bis zum 3,1-Fachen und damit über die Schwelle „bremst“ (das 2,2-Fache)" in README and "bis zum 3,1-Fachen" in APP


def test_raster_6_bei_p_0_2_ist_die_richtung_nicht_gesichert():
    faktoren = [f for _, f, _, _ in E.folgen_faktoren(6, 0.2, "spaerlich", "manhattan")]
    assert min(faktoren) < 1.0 < max(faktoren), faktoren
    assert "bei *p* = 0,2 ist nicht einmal die Richtung gesichert" in README and "außer bei 6 × 6 mit Rutschen 0,2" in APP


def test_karte_ist_eine_eigene_messung_und_weicht_von_der_tabelle_8x8_ab():
    karte = E.tabellen()["karte|N8|p0.0"]
    km = lambda k: E.statistik(karte[f"k={k}|c=0.0"])        # noqa: E731
    assert (km(0.0)["median"], km(1.0)["median"], km(1.0)["abbrueche"]) == (167.5, 635.0, 17)
    assert (_med(8, 0.0, "spaerlich", "ohne"), _med(8, 0.0, "spaerlich", "manhattan"), _abb(8, 0.0, "spaerlich", "manhattan")) == (155.0, 795.0, 2)
    assert max(karte["k=1.0|c=0.0"]["eps"]) == C.OBERGRENZE_KARTE == 3000
    assert "167,5 statt 155 (ohne Tipp), k = 1, c = 0 gibt 635 (17) statt 795 (2)" in README


def test_dichte_zeile_ohne_tipp_zwei_messungen():
    assert E.statistik(E.tabellen()["dicht|N10|p0.0"]["ohne"])["median"] == 69.0 and _med(10, 0.0, "dicht", "ohne") == 70.0
    assert "Die Zeile „ohne Tipp“ (69) ist eine eigene Messung" in README


def test_minus_der_weg_und_minus_der_abstand_liegen_beide_unter_dem_stehenbleiben_aber_bremsen_verschieden():
    for t in ("manhattan", "weg"):
        anteile = [X.anteil_unter_stehenbleiben(x, X.tipp_phi(t, x), X.SPAERLICH) for x in X.welten20(10, 0.0)]
        assert min(anteile) > 0.95, (t, min(anteile))


def test_raster_8_spannen_der_readme():
    assert [_spanne(8, p, "spaerlich", "manhattan") for p in C.P_WERTE] == [("2,8", "5,3", 3), ("3,2", "5,7", 3), ("1,5", "1,8", 3)]
    assert max(E.spanne(8, 0.2, "spaerlich", "manhattan")[:2]) < E.FAKTOR_LANGSAMER * (1 + E.BAND)
    kosten = [f for t in ("optimistisch", "zwei") for p in C.P_WERTE for _, f, _, _ in E.folgen_faktoren(8, p, "spaerlich", t)]
    assert E.zahl(min(kosten), 1) == "2,5" and E.zahl(max(kosten), 1) == "3,5"
    for text in ("zwischen dem 2,8- und dem 5,3-Fachen", "zwischen dem 3,2- und dem 5,7-Fachen", "zwischen dem 1,5- und dem 1,8-Fachen", "das 2,5- bis 3,5-Fache"):
        assert text in README


def test_dosis_gegen_den_nullstart_bremst_am_staerksten_bei_kleinem_abzug():
    z = {x["r"]: x for x in E.schritt_tabelle()}[-0.02]
    mit, ohne = z["mit"]["median"], z["ohne"]["median"]
    assert (mit, ohne) == (982.5, 61.0) and E.zahl(mit / ohne, 0) == "16"
    faktoren = [x["mit"]["median"] / x["ohne"]["median"] for x in E.schritt_tabelle()]
    assert max(faktoren) == faktoren[1] and faktoren[1] > faktoren[0], faktoren   # größter Faktor bei r = −0,02, nicht beim Nullabzug
    assert "982,5 gegen 61, das 16-Fache" in README


def test_raster_6_spannen_der_readme():
    assert [_spanne(6, p, "spaerlich", "manhattan") for p in C.P_WERTE] == [("1,7", "5,4", 3), ("1,3", "1,6", 3), ("1,0", "1,3", 3)]
    schwelle = E.FAKTOR_LANGSAMER * (1 + E.BAND)
    assert min(E.spanne(6, 0.0, "spaerlich", "manhattan")[:2]) < schwelle < max(E.spanne(6, 0.0, "spaerlich", "manhattan")[:2])   # p = 0: Spanne überdeckt die Schwelle
    assert all(max(E.spanne(6, p, "spaerlich", "manhattan")[:2]) < schwelle for p in (0.1, 0.2))
    zu_hoch = [f for t in ("optimistisch", "zwei") for p in C.P_WERTE for _, f, _, _ in E.folgen_faktoren(6, p, "spaerlich", t)]
    assert E.zahl(min(zu_hoch), 1) == "4,0" and E.zahl(max(zu_hoch), 1) == "9,2"
    for text in ("zwischen dem 1,7- und dem 5,4-Fachen", "zwischen dem 1,3- und dem 1,6-Fachen", "zwischen dem 1,0- und dem 1,3-Fachen", "das 4,0- bis 9,2-Fache"):
        assert text in README
