"""Eigenschaften, die für viele Labyrinthe, Tipps und Rutsch-Raten gelten müssen: Shaping ändert die beste Politik nicht, Tipp im Ziel 0, Regel für den Stoß, Gleichschritt auch bei dichter Belohnung."""

import numpy as np
import pytest

import sha_constants as C
import sha_evaluation as E
import sha_loeser as L
import sha_potenziale as X
import sha_welt as W

SEEDS = [9100, 9101, 9102, 9103]


@pytest.mark.parametrize("p", C.P_WERTE)
@pytest.mark.parametrize("tipp", [t for t in C.TIPPS if t != "ohne"])
def test_der_tipp_aendert_die_beste_politik_nicht(tipp, p):
    for seed in SEEDS[:2]:
        w = W.neue_welt(8, seed=seed, p=p)
        phi = X.tipp_phi(tipp, w, X.SPAERLICH)
        pg = E.politik_gleich(w, X.SPAERLICH, phi)
        assert pg["gleich"], (tipp, p, seed, pg)


@pytest.mark.parametrize("p", C.P_WERTE)
def test_der_tipp_aendert_die_beste_politik_nicht_auch_bei_dichter_belohnung(p):
    for seed in SEEDS[:2]:
        w = W.neue_welt(8, seed=seed, p=p)
        for t in ("manhattan", "plus9", "vstar", "zwei"):
            assert E.politik_gleich(w, X.DICHT, X.tipp_phi(t, w, X.DICHT))["gleich"], (t, p, seed)


def test_tipp_im_ziel_nicht_null_aendert_den_wert_um_gamma_mal_g_nicht_die_politik_in_dieser_aufgabe_nicht_beliebig():
    # Gegenprobe: mit Φ(Ziel) = g ≠ 0 stimmt Q' = Q − Φ im Zustand vor dem Ziel nicht mehr (Abweichung γ·g beim Zielschritt).
    w = W.neue_welt(6, seed=9600)
    phi = X.phi_manhattan(w, 1.0, 10.0)
    phi[w.ziel] = 5.0
    q0 = L.politik_iteration(w, X.SPAERLICH).Q
    q1 = L.politik_iteration(w, X.SPAERLICH.mit(phi=phi)).Q
    nz = ~w.endzustand
    assert np.abs(q1[nz] - (q0[nz] - phi[nz, None])).max() > 0.5 * C.GAMMA * 5.0


@pytest.mark.parametrize("p", C.P_WERTE)
def test_optimistisches_c_ist_genau_das_kleinste_c_mit_phi_ueber_vstar(p):
    for seed in SEEDS:
        w = W.neue_welt(8, seed=seed, p=p)
        c = X.c_optimistisch(w)
        assert X.anteil_ueber(w, X.phi_manhattan(w, 1.0, c)) == 1.0
        assert X.anteil_ueber(w, X.phi_manhattan(w, 1.0, c - 0.01)) < 1.0


def test_leeres_raster_ist_eine_obere_schranke_fuer_vstar_ohne_rutschen():
    for seed in SEEDS:
        w = W.neue_welt(10, seed=seed, p=0.0)
        nz = np.arange(w.n) != w.ziel
        assert (X.phi_frei(w)[nz] >= X.vstar(w)[nz] - 1e-9).all()


@pytest.mark.parametrize("schritt", [0.0, -1.0, -0.2])
def test_erster_stoss_hebt_den_wert_genau_dann_wenn_der_tipp_unter_dem_wert_des_stehenbleibens_liegt(schritt):
    # Roboter B: Anfangswert Φ(s) in allen vier Richtungen. Ein Stoß: Q ← Φ + α (r + γ Φ − Φ)
    bel = X.SPAERLICH.mit(schritt=schritt)
    stehen = X.wert_stehenbleiben(bel)
    for phi_s in np.linspace(-150, 30, 37):
        neu = phi_s + C.ALPHA * (schritt + C.GAMMA * phi_s - phi_s)
        if abs(phi_s - stehen) < 1e-9:
            assert abs(neu - phi_s) < 1e-9
        else:
            assert (neu > phi_s) == (phi_s < stehen), (schritt, phi_s)


@pytest.mark.parametrize("p", C.P_WERTE)
@pytest.mark.parametrize("tipp", ["manhattan", "plus9", "vstar"])
def test_gleichschritt_auch_bei_dichter_belohnung(tipp, p):
    ws = [W.neue_welt(6, seed=9600 + j, p=p) for j in range(6)]
    r = X.gleichschritt(ws, X.tipp_funktion(tipp, X.DICHT), seed=3, episoden=60, bel=X.DICHT)
    assert r["max_abw_schritt"] <= C.TOLERANZ and float(r["max_abw_tabelle"].max()) <= C.TOLERANZ and not r["divergiert"].any()


def test_andere_zufalls_seeds_geben_andere_laeufe_aber_dieselbe_gleichung():
    ws = [W.neue_welt(6, seed=9600 + j) for j in range(4)]
    f = X.tipp_funktion("manhattan")
    a, b = X.gleichschritt(ws, f, seed=1, episoden=30), X.gleichschritt(ws, f, seed=2, episoden=30)
    assert not np.array_equal(a["Q_A"], b["Q_A"])
    for r in (a, b):
        assert r["max_abw_schritt"] <= C.TOLERANZ and not r["divergiert"].any()
