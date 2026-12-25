"""Kern der Demo gegen Handrechnung: die Sackgasse (alle Zahlen aus der Definition), Stoß-Zusatz in allen Zellen, Wert des Stehenbleibens, Gleichschritt,
Gegenprobe Φ(Ziel) ≠ 0, Lernkurve gegen den Lerner des Kerns."""

import numpy as np
import pytest

import sha_constants as C
import sha_evaluation as E
import sha_kurve as K
import sha_lerner as Lr
import sha_loeser as L
import sha_potenziale as X
import sha_welt as W

G, A = C.GAMMA, C.ALPHA


# ---------------------------------------------------------------------------------------------------------------- Handbeispiel Sackgasse
def test_sackgasse_zusaetze_minus_abstand():
    s = E.sackgasse(0.0, 1)
    assert s["phi_start"] == -3.0 and s["phi_sackgasse"] == -2.0
    assert s["zusatz_stoss"] == pytest.approx(G * (-2) + 2, abs=1e-12)
    assert s["zusatz_stoss"] == pytest.approx(0.02, abs=1e-12)
    assert s["zusatz_hinein"] == pytest.approx(G * (-2) + 3, abs=1e-12)
    assert s["zusatz_hinein"] == pytest.approx(1.02, abs=1e-12)
    assert s["zusatz_zurueck"] == pytest.approx(G * (-3) + 2, abs=1e-12)
    assert s["zusatz_zurueck"] == pytest.approx(-0.97, abs=1e-12)


def test_sackgasse_erster_schritt_beide_roboter():
    s = E.sackgasse(0.0, 1)
    assert s["q_hinein"] == pytest.approx(-3 + A * (G * (-2) + 3), abs=1e-12)      # Roboter B: Anfangswert −3
    assert s["q_hinein"] == pytest.approx(-2.49, abs=1e-12)
    assert A * 1.02 == pytest.approx(0.51) and s["q_hinein"] == pytest.approx(0.51 - 3, abs=1e-12)    # Roboter A: 0,5 · 1,02 = 0,51, plus Tipp −3


def test_sackgasse_stoesse_minus_abstand_geschlossene_form():
    # Alle Richtungen der Sackgasse stehen bei −2, der Stoß ist die einzige probierte: Q ← Q + α (γ Q − Q), also Q_k = −2 · (1 − α (1 − γ))^k
    s = E.sackgasse(0.0, 7)
    faktor = 1 - A * (1 - G)
    for k, q in enumerate(s["verlauf"]):
        assert q == pytest.approx(-2 * faktor ** k, abs=1e-12)
    assert [round(q, 5) for q in s["verlauf"][1:]] == [-1.99, -1.98005, -1.97015, -1.9603, -1.9505, -1.94075, -1.93104]
    assert s["verlauf"][1] > s["q_unprobiert"]                  # schon der erste Stoß liegt über dem Unbekannten
    assert s["wahl"] == "Stoß"
    assert s["q_rueckweg"] == pytest.approx(-2.23255, abs=1e-5)


def test_sackgasse_stoesse_zehn_minus_abstand():
    # Tipp 8 in der Sackgasse: die unprobierten Richtungen bleiben bei 8, der Stoß geht von oben: Q ← Q + α (γ · 8 − Q)
    s = E.sackgasse(10.0, 7)
    assert s["zusatz_stoss"] == pytest.approx(G * 8 - 8, abs=1e-12)
    assert s["zusatz_stoss"] == pytest.approx(-0.08, abs=1e-12)
    soll = [8.0]
    for _ in range(7):
        soll.append(soll[-1] + A * (G * 8 - soll[-1]))
    assert s["verlauf"] == pytest.approx(soll, abs=1e-12)
    assert [round(q, 5) for q in s["verlauf"][1:]] == [7.96, 7.94, 7.93, 7.925, 7.9225, 7.92125, 7.92062]
    assert s["verlauf"][1] < s["q_unprobiert"] and s["wahl"] == "anderes"


def test_sackgasse_der_stoss_gewinnt_genau_unter_dem_wert_des_stehenbleibens():
    # Spärlich: Wert des Stehenbleibens 0, Tipp in der Sackgasse c − 2. Der erste Stoß liegt über dem Unbekannten genau dann, wenn c − 2 < 0 (c = 2: Gleichstand).
    for c in range(C.SACK_C_MIN, C.SACK_C_MAX + 1):
        s = E.sackgasse(float(c), 1)
        d = s["verlauf"][1] - s["verlauf"][0]
        if c < 2:
            assert d > 0, c
        elif c == 2:
            assert d == 0.0
        else:
            assert d < 0, c
        assert d == pytest.approx(A * (1 - G) * (0 - (c - 2)), abs=1e-12)     # α (1 − γ) (r/(1 − γ) − Φ) mit r = 0


def test_wiederholte_stoesse_gehen_nur_unter_dem_stehenbleiben_gegen_den_stehenbleibenswert():
    # c = 0: Tipp in der Sackgasse −2 (unter 0): der Wert des Stoßes klettert gegen 0, den Wert des Stehenbleibens.
    assert E.sackgasse(0.0, 3000)["verlauf"][-1] == pytest.approx(0.0, abs=1e-5)
    # c = 10: Tipp 8 (über 0): der Wert sinkt und nähert sich γ · 8 = 7,92, weil die unprobierten Richtungen bei 8 bleiben.
    assert E.sackgasse(10.0, 60)["verlauf"][-1] == pytest.approx(G * 8, abs=1e-9)


def test_wert_des_stehenbleibens():
    assert X.wert_stehenbleiben(X.SPAERLICH) == 0.0
    assert X.wert_stehenbleiben(X.DICHT) == pytest.approx(-100.0, rel=1e-12)
    assert X.wert_stehenbleiben(X.DICHT.mit(schritt=-0.2)) == pytest.approx(-20.0, rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------- Zusatz beim Stoß
@pytest.mark.parametrize("p", [0.0, 0.1, 0.2])
def test_stoss_zusatz_in_allen_zellen_mehrerer_welten(p):
    for seed in (9100, 9101, 9102):
        w = W.neue_welt(8, seed=seed, p=p)
        phi = X.phi_zufall(w, seed=seed)
        bel = W.Belohnung(schritt=0.0, ziel=0.0, gamma=G, phi=phi)
        R = bel.tabelle(w)
        stoss = (w.bewegung == np.arange(w.n)[:, None]) & ~w.endzustand[:, None]
        assert stoss.sum() >= w.n                       # in jedem Labyrinth gibt es viele Stoß-Richtungen (Rand, Regale)
        s_idx, d_idx = np.nonzero(stoss)
        assert np.allclose(R[s_idx, d_idx], (G - 1) * phi[s_idx], atol=1e-12)
        z = X.stoss_zusatz(w, phi, G)
        mit_stoss = stoss.any(axis=1)
        assert np.allclose(z[mit_stoss], (G - 1) * phi[mit_stoss], atol=1e-12)


def test_ziel_ist_in_jedem_tipp_null():
    w = W.neue_welt(8, seed=9100)
    for t in C.TIPPS:
        phi = X.tipp_phi(t, w, X.SPAERLICH)
        if phi is not None:
            assert phi[w.ziel] == 0.0 and len(phi) == w.n


# ---------------------------------------------------------------------------------------------------------------- Gleichschritt
GLEICH_SEEDS = [9600 + j for j in range(6)]      # eingefrorene Liste von 6 Labyrinthen (6 × 6)


def _gleich_welten(p):
    return [W.neue_welt(6, seed=s, p=p) for s in GLEICH_SEEDS]


def _phi_vstar_wertiteration(w):
    return X._ziel0(w, L.wertiteration(w, X.SPAERLICH).V)


GLEICH_TIPPS = {
    "-Abstand": lambda w: X.phi_manhattan(w),
    "V* (lineares System)": lambda w: X.phi_vstar(w),
    "V* (Wertiteration)": _phi_vstar_wertiteration,
    "30 - Abstand": lambda w: X.phi_manhattan(w, 1.0, 30.0),
    "Zufall": lambda w: X.phi_zufall(w, seed=7),
}


@pytest.mark.parametrize("p", [0.0, 0.1, 0.2])
@pytest.mark.parametrize("name", list(GLEICH_TIPPS))
def test_gleichschritt_tipp_in_der_belohnung_gleich_anfangswert(name, p):
    # Eingefrorene Liste (6 Labyrinthe, 100 Episoden): größte Abweichung ≤ Kern-Toleranz, kein Lauf läuft auseinander. Die Aussage gilt für diese Liste; an der
    # Kante der Gleichstands-Toleranz 1e-9 bleibt ein kleines Restrisiko, deshalb steht hier keine allgemeine „immer“-Aussage.
    r = X.gleichschritt(_gleich_welten(p), GLEICH_TIPPS[name], seed=3, episoden=100)
    assert r["max_abw_schritt"] <= C.TOLERANZ
    assert float(r["max_abw_tabelle"].max()) <= C.TOLERANZ
    assert not r["divergiert"].any()
    assert r["schritte_verglichen"] > 6 * 100             # mindestens ein Schritt je Lauf und Episode


def test_gegenprobe_tipp_im_ziel_nicht_null_bricht_die_gleichung():
    for g in (1.0, 5.0):
        def phi(w, g=g):
            ph = 10.0 - w.manhattan
            ph[w.ziel] = g
            return ph
        r = X.gleichschritt(_gleich_welten(0.0), phi, seed=3, episoden=60)
        # schon der erste Zielschritt erzeugt die Abweichung α·γ·g, danach wächst sie gegen γ·g
        assert r["max_abw_schritt"] >= 0.9 * A * G * g
        assert r["max_abw_schritt"] > 1e3 * C.TOLERANZ


def test_gleichschritt_mit_ohne_toleranz_ist_keine_eigenschaft_der_gleichung():
    # Die Gleichung selbst gilt auch ohne Toleranz bis auf Rechenrauschen; nur Gleichstände in der letzten Stelle lassen die Roboter verschieden wählen.
    r = X.gleichschritt(_gleich_welten(0.0), GLEICH_TIPPS["-Abstand"], seed=3, episoden=100, tie=0.0)
    assert r["max_abw_schritt"] <= C.TOLERANZ          # was bis zur ersten verschiedenen Wahl verglichen wurde, stimmt trotzdem


# ---------------------------------------------------------------------------------------------------------------- Lernkurve und Messung gegen den Kern
@pytest.mark.parametrize("tipp", ["ohne", "manhattan", "vstar", "frei"])
@pytest.mark.parametrize("p", [0.0, 0.1])
def test_kurve_gleich_lerner_des_kerns(tipp, p):
    for seed in (9600, 9601, 9602):
        w = W.neue_welt(6, seed=seed, p=p)
        phi = X.tipp_phi(tipp, w)
        bel = X.SPAERLICH if phi is None else X.SPAERLICH.mit(phi=phi)
        k = K.kurve(w, bel, seed=5, lauf=2, max_episoden=400)
        r = Lr.lerne([w], bel, seed=5, lauf_ids=[2], max_episoden=400)
        assert k["episoden"] == int(r["episoden"][0]) and bool(k["zensiert"]) == bool(r["zensiert"][0])
        assert np.array_equal(k["Q"], r["Q"][0, :w.n])
        assert -1e-9 <= k["guete"].min() and k["guete"].max() <= 1.0 + 1e-9


def test_kurve_ist_eine_stufe_und_endet_bei_der_zielguete():
    w = W.neue_welt(6, seed=9600)
    k = K.kurve(w, X.SPAERLICH.mit(phi=X.phi_vstar(w)), seed=5, lauf=0, max_episoden=400)
    assert not k["zensiert"] and k["guete"][-1] >= C.MESS_ANTEIL - 1e-9 and (k["guete"][:-1] < C.MESS_ANTEIL).all()


def test_lauf_mit_nummer_j_gibt_allein_und_im_stapel_dasselbe():
    ws20 = X.welten20(6, 0.1, anzahl=5)
    f = X.tipp_funktion("manhattan")
    stapel = X.messe(ws20, f, seed=5, cap=1500, wdh=2)
    einzeln = X.messe(ws20, f, seed=5, cap=1500, wdh=2, lauf_ids=[7])
    assert int(einzeln["episoden"][0]) == int(stapel["episoden"][7])


def test_zusammen_median_exakt_und_untere_schranke():
    r = dict(episoden=np.array([1, 2, 3, 100, 100]), zensiert=np.array([False, False, False, True, True]))
    z = X.zusammen(r)
    assert z["median"] == 3.0 and z["abbrueche"] == 2 and z["n"] == 5
    assert E.statistik(dict(eps=[1, 2, 3, 100, 100], cens=[False, False, False, True, True]))["untere_schranke"] is False
    assert E.statistik(dict(eps=[1, 100, 100, 100], cens=[False, True, True, True]))["untere_schranke"] is True
