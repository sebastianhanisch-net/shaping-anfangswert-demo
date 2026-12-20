"""Presets und Permalink (Begrenzen, Einrasten)."""

import pytest

import sha_constants as C
import sha_presets as P


def test_jedes_preset_setzt_jeden_regler_in_den_grenzen():
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert name in C.PRESET_HELP
        assert C.N_MIN <= preset["n"] <= C.N_MAX and preset["p"] in C.P_WERTE and preset["bel"] in C.BELOHNUNGEN
        assert set(preset["tipps"]) <= set(C.TIPPS) and 1 <= len(preset["tipps"]) <= C.MAX_TIPPS
        assert preset["c"] in C.C_WERTE and preset["k"] in C.K_WERTE and preset["ep"] in C.EP_WERTE and 0 <= preset["seed"] <= C.SEED_MAX


def test_die_presets_sind_verschieden():
    werte = [tuple(sorted((k, str(v)) for k, v in p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


def test_hilfetexte_haben_genau_die_namen_der_presets():
    assert set(C.PRESET_HELP) == set(C.PRESETS)


@pytest.mark.parametrize("roh,soll", [("0.1", 0.1), ("0.06", 0.1), ("0.04", 0.0), ("5", 0.2), ("-1", 0.0), ("0.15", 0.1)])
def test_p_rastet_auf_das_gitter_ein(roh, soll):
    assert P.SETTING_SPECS["p_slider"].caster(roh) == soll


@pytest.mark.parametrize("roh,soll", [("11", 10.0), ("-100", -10.0), ("2", 0.0), ("3", 5.0), ("100", 30.0)])
def test_c_rastet_auf_das_gitter_ein(roh, soll):
    assert P.SETTING_SPECS["c_slider"].caster(roh) == soll


def test_tippliste_aus_der_adresszeile():
    cast = P.SETTING_SPECS["tipps_multi"].caster
    assert cast("vstar,ohne,quatsch,ohne") == ["ohne", "vstar"]
    assert len(cast(",".join(C.TIPPS))) == C.MAX_TIPPS
    assert cast("") == []


def test_belohnung_aus_der_adresszeile():
    cast = P.SETTING_SPECS["bel_radio"].caster
    assert cast("DICHT") == "dicht" and cast(" spaerlich ") == "spaerlich"
    with pytest.raises(ValueError):
        cast("mittel")


def test_unsinnige_zahlen_werden_abgelehnt():
    for key in ("p_slider", "c_slider", "k_slider", "ep_slider"):
        for roh in ("abc", "nan", "inf"):
            with pytest.raises(ValueError):
                P.SETTING_SPECS[key].caster(roh)
