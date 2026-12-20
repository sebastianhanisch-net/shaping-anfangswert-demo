"""Randfälle: kleinstes Raster, größtes Rutschen, ein Lauf, eine Episode, Obergrenze 1, Adresszeile mit Unsinn, jeder Tipp in jeder Welt."""

import numpy as np
import pytest

import sha_constants as C
import sha_evaluation as E
import sha_kurve as K
import sha_potenziale as X
import sha_welt as W


@pytest.mark.parametrize("n", [C.N_MIN, C.N_MAX])
@pytest.mark.parametrize("p", C.P_WERTE)
def test_jeder_tipp_ist_endlich_im_ziel_null_und_hat_die_laenge_der_welt(n, p):
    for seed in (0, 9100, C.SEED_MAX):
        w = W.neue_welt(n, seed=seed, p=p)
        for bel in (X.SPAERLICH, X.DICHT):
            for t in C.TIPPS:
                phi = X.tipp_phi(t, w, bel)
                if phi is None:
                    assert t == "ohne"
                    continue
                assert phi.shape == (w.n,) and np.isfinite(phi).all() and phi[w.ziel] == 0.0, (t, n, p, seed)


def test_kurve_mit_obergrenze_eins_ist_zensiert_oder_sofort_fertig():
    w = W.neue_welt(6, seed=9600)
    k = K.kurve(w, X.SPAERLICH, seed=5, lauf=0, max_episoden=1)
    assert k["episoden"] == 1 and (k["zensiert"] or k["guete"][-1] >= C.MESS_ANTEIL)


def test_gleichschritt_mit_einer_episode_und_einem_lauf():
    r = X.gleichschritt([W.neue_welt(6, seed=9600)], X.tipp_funktion("manhattan"), seed=1, episoden=1)
    assert r["max_abw_schritt"] <= C.TOLERANZ and r["max_abw_tabelle"].shape == (1,) and not r["divergiert"].any()


def test_gleichschritt_fuer_kein_tipp_ist_ein_fehler_mit_klarer_meldung():
    with pytest.raises(ValueError, match="nichts zu vergleichen"):
        E.gleichschritt_lauf(6, 0.0, 1, "ohne", 5)


@pytest.mark.parametrize("c", [C.SACK_C_MIN, C.SACK_C_MAX])
@pytest.mark.parametrize("n", [C.SACK_N_MIN, C.SACK_N_MAX])
def test_sackgasse_an_den_reglergrenzen(c, n):
    s = E.sackgasse(float(c), n)
    assert len(s["verlauf"]) == n + 1 and np.isfinite(s["verlauf"]).all() and s["wahl"] in ("Stoß", "anderes", "gleich")
    assert E.verdikt_sackgasse(s, float(c), n)[0] in ("warning", "success", "info")


def test_sackgasse_wert_des_stosses_naehert_sich_dem_wert_des_stehenbleibens():
    for c in (-3.0, 10.0):
        v = E.sackgasse(c, 400)["verlauf"]
        assert abs(v[-1] - 0.0) < abs(v[0] - 0.0)


def test_phi_zufall_ist_wiederholbar_und_haengt_von_welt_und_seed_ab():
    w1, w2 = W.neue_welt(8, seed=1), W.neue_welt(8, seed=2)
    assert np.array_equal(X.phi_zufall(w1, seed=3), X.phi_zufall(w1, seed=3))
    assert not np.array_equal(X.phi_zufall(w1, seed=3), X.phi_zufall(w1, seed=4))
    assert not np.array_equal(X.phi_zufall(w1, seed=3)[:5], X.phi_zufall(w2, seed=3)[:5])
    assert np.abs(X.phi_zufall(w1, seed=3)).max() <= 50.0


def test_karte_und_tabellenzugriff_ohne_eintrag_geben_none():
    assert E.karte_zelle(0.0, 99.0, 99.0) is None and E.zeile_phi(99, 0.0, "spaerlich", "ohne") is None


def test_ein_einziger_lauf_hat_streuung_null_aber_einen_median():
    st = E.statistik(dict(eps=[7.0], cens=[False]))
    assert st["median"] == 7.0 and st["p10"] == st["p90"] == 7.0 and st["abbrueche"] == 0
