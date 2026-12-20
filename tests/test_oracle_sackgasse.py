"""Orakel: Brute-Force im 2 × 3-Labyrinth mit Sackgasse. Alle 4^6 Aktionsfolgen der Länge 6 (ohne Rutschen) werden mit einer eigenen, kernfreien Rechnung in reinem Python
durchgespielt (Labyrinth, Zusatzbelohnung, Q-Aktualisierung) und mit der Rechnung über die Tabellen des Kerns (`Belohnung.tabelle`, `Welt.bewegung`) verglichen;
dazu die Äquivalenz Q_A = Q_B − Φ in jedem der 4096 Fälle."""

import itertools

import numpy as np
import pytest

import sha_constants as C
import sha_loeser as L
import sha_potenziale as X
import sha_welt as W

G, A = C.GAMMA, C.ALPHA
ZELLEN = [(0, 0), (0, 2), (1, 0), (1, 1), (1, 2)]       # (0, 1) ist das Regal; Zeile 0 oben
RICHTUNGEN = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # Norden, Osten, Süden, Westen
START, ZIEL = (1, 0), (0, 2)


def _schritt(z, a):
    """Eigene Bewegung (kernfrei): gegen Rand oder Regal bleibt der Roboter stehen."""
    r, c = z[0] + RICHTUNGEN[a][0], z[1] + RICHTUNGEN[a][1]
    return (r, c) if (r, c) in ZELLEN else z


def _orakel(folge, phi, mit_zusatz):
    """Q-Lernen von Hand: mit_zusatz=True: Roboter A (Zusatz, Q0 = 0); sonst Roboter B (kein Zusatz, Q0 = Φ). Rückgabe dict (Zelle, Aktion) -> Q."""
    Q = {(z, a): (0.0 if mit_zusatz else phi[z]) for z in ZELLEN for a in range(4)}
    z = START
    for a in folge:
        z2 = _schritt(z, a)
        r = 10.0 if (z2 == ZIEL and z != ZIEL) else 0.0
        if mit_zusatz:
            r += G * phi[z2] - phi[z]
        best = 0.0 if z2 == ZIEL else G * max(Q[(z2, b)] for b in range(4))
        Q[(z, a)] += A * (r + best - Q[(z, a)])
        z = START if z2 == ZIEL else z2
    return Q


def _kernweg(folge, w, phi_vektor, mit_zusatz):
    bel = X.SPAERLICH.mit(phi=phi_vektor) if mit_zusatz else X.SPAERLICH
    R = bel.tabelle(w)
    Q = np.zeros((w.n, 4)) if mit_zusatz else np.repeat(phi_vektor[:, None], 4, axis=1)
    s = w.start
    for a in folge:
        s2 = int(w.bewegung[s, a])
        ziel = bool(w.endzustand[s2])
        Q[s, a] += A * (R[s, a] + G * Q[s2].max() * (not ziel) - Q[s, a])
        s = w.start if ziel else s2
    return Q


@pytest.mark.parametrize("c", [0.0, 10.0])
def test_alle_4096_aktionsfolgen_der_laenge_6(c):
    w = W.baue_welt(np.array([[False, True, False], [False, False, False]]))
    idx = {z: i for i, z in enumerate(w.zellen)}
    assert w.zellen == tuple(ZELLEN)
    phi_vektor = X.phi_manhattan(w, 1.0, c)
    phi = {z: float(phi_vektor[idx[z]]) for z in ZELLEN}
    assert phi[ZIEL] == 0.0 and phi[(0, 0)] == c - 2.0
    for folge in itertools.product(range(4), repeat=6):
        for mit_zusatz in (True, False):
            q_orakel = _orakel(folge, phi, mit_zusatz)
            q_kern = _kernweg(folge, w, phi_vektor, mit_zusatz)
            abw = max(abs(q_orakel[(z, a)] - q_kern[idx[z], a]) for z in ZELLEN for a in range(4))
            assert abw < 1e-12, (folge, mit_zusatz, abw)
        qa = _kernweg(folge, w, phi_vektor, True)
        qb = _kernweg(folge, w, phi_vektor, False)
        assert np.abs(qa - (qb - phi_vektor[:, None])).max() < 1e-12, folge


def test_v_stern_der_sackgasse_aus_der_definition():
    # Handrechnung: V*(unten rechts) = 10, (unten Mitte) = 0,99 · 10 = 9,9, Start = 0,99 · 9,9 = 9,801, Sackgasse = 0,99 · Start = 9,70299
    w = W.baue_welt(np.array([[False, True, False], [False, False, False]]))
    v = L.politik_iteration(w, X.SPAERLICH).V
    z = {zelle: i for i, zelle in enumerate(w.zellen)}
    assert v[z[(1, 2)]] == pytest.approx(10.0, abs=1e-9) and v[z[(1, 1)]] == pytest.approx(9.9, abs=1e-9)
    assert v[z[(1, 0)]] == pytest.approx(9.801, abs=1e-9) and v[z[(0, 0)]] == pytest.approx(9.70299, abs=1e-9)


@pytest.mark.parametrize("p", [0.0, 0.1, 0.2])
def test_politik_iteration_gleich_wertiteration_fuer_vstar(p):
    for seed in (9100, 9101):
        w = W.neue_welt(8, seed=seed, p=p)
        assert np.allclose(L.politik_iteration(w, X.SPAERLICH).V, L.wertiteration(w, X.SPAERLICH).V, atol=1e-9)
        assert np.allclose(L.politik_iteration(w, X.DICHT).V, L.wertiteration(w, X.DICHT).V, atol=1e-9)
