"""End-to-end über Streamlits AppTest: Standard, jeder Button, jeder Regler an Minimum und Maximum, jedes Preset, jeder Tipp, beide Belohnungen, leere Auswahl, teuerster Fall (alles am Maximum)."""

import os
import time

import pytest
from streamlit.testing.v1 import AppTest

import sha_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "600"))
klein = pytest.mark.usefixtures("kleine_rechnung")   # siehe conftest.py


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _ok(at):
    assert not at.exception, [str(e) for e in at.exception]


def test_die_seite_zeigt_alle_abschnitte_und_verdikte():
    at = _fresh_app()
    koepfe = [s.value for s in at.subheader]
    for titel in ("1️⃣ Der Tipp ist nur ein Anfangswert", "2️⃣ Welcher Tipp hilft?", "3️⃣ Höhe und Gefälle", "4️⃣ Warum bremst ein Minus?", "🚧 Wo die Annahmen enden"):
        assert titel in koepfe
    assert len(at.success) + len(at.info) + len(at.warning) >= 5      # Gleichschritt, drei Tipps, Karte, Sackgasse
    assert len(at.dataframe) >= 4


@klein
def test_jeder_button_laeuft_durch():
    labels = [b.label for b in _fresh_app().button]
    assert labels
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@klein
@pytest.mark.parametrize("key", ["n_slider"])
@pytest.mark.parametrize("kante", ["min", "max"])
def test_schieberegler_der_seitenleiste_an_den_grenzen(key, kante):
    at = _fresh_app()
    s = at.sidebar.slider(key=key)
    s.set_value(int(s.min if kante == "min" else s.max)).run(timeout=TIMEOUT)
    _ok(at)


@klein
@pytest.mark.parametrize("key,werte", [("p_slider", C.P_WERTE), ("c_slider", C.C_WERTE), ("k_slider", C.K_WERTE), ("ep_slider", C.EP_WERTE)])
@pytest.mark.parametrize("kante", [0, -1])
def test_stufenregler_an_den_grenzen(key, werte, kante):
    at = _fresh_app()
    at.sidebar.select_slider(key=key).set_value(werte[kante]).run(timeout=TIMEOUT)
    _ok(at)


@klein
@pytest.mark.parametrize("seed", [0, C.SEED_MAX])
def test_kleinster_und_groesster_seed(seed):
    at = _fresh_app()
    at.sidebar.number_input(key="seed_input").set_value(seed).run(timeout=TIMEOUT)
    _ok(at)


@klein
@pytest.mark.parametrize("key,kante", [("gs_episoden", "min"), ("gs_episoden", "max"), ("sack_c", "min"), ("sack_c", "max"), ("sack_n", "min"), ("sack_n", "max")])
def test_schieberegler_im_hauptbereich_an_den_grenzen(key, kante):
    at = _fresh_app()
    s = at.slider(key=key)
    s.set_value(int(s.min if kante == "min" else s.max)).run(timeout=TIMEOUT)
    _ok(at)


@klein
@pytest.mark.parametrize("tipp", [t for t in C.TIPPS if t != "ohne"])
def test_jeder_tipp_im_gleichschritt(tipp):
    at = _fresh_app()
    at.selectbox(key="gs_tipp").set_value(tipp).run(timeout=TIMEOUT)
    _ok(at)
    assert any("gleich schlau" in s.value for s in at.success)


@klein
@pytest.mark.parametrize("bel", C.BELOHNUNGEN)
@pytest.mark.parametrize("p", [0.0, 0.2])
def test_beide_belohnungen_und_rutschen(bel, p):
    at = _fresh_app()
    at.sidebar.radio(key="bel_radio").set_value(bel)
    at.sidebar.select_slider(key="p_slider").set_value(p).run(timeout=TIMEOUT)
    _ok(at)


@klein
def test_jeder_tipp_einzeln_im_lernlauf_und_alle_vier_gemischt():
    at = _fresh_app()
    for t in C.TIPPS:
        at.sidebar.multiselect(key="tipps_multi").set_value([t]).run(timeout=TIMEOUT)
        _ok(at)
    at.sidebar.multiselect(key="tipps_multi").set_value(list(C.TIPPS)[: C.MAX_TIPPS]).run(timeout=TIMEOUT)
    _ok(at)


@klein
def test_leere_tippauswahl_zeigt_hinweis_statt_fehler():
    at = _fresh_app()
    at.sidebar.multiselect(key="tipps_multi").set_value([]).run(timeout=TIMEOUT)
    _ok(at)
    assert any("mindestens einen Tipp" in i.value for i in at.info)


@klein
@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft_durch(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    _ok(at)


def test_teuerster_fall_alle_regler_am_maximum_unter_zwei_minuten():
    """Größtes Raster, größtes Rutschen, höchste Episodenzahl, vier Tipps, dichte Belohnung: ohne die Kürzung der Fixture."""
    at = _fresh_app()
    at.sidebar.slider(key="n_slider").set_value(C.N_MAX)
    at.sidebar.select_slider(key="p_slider").set_value(C.P_WERTE[-1])
    at.sidebar.radio(key="bel_radio").set_value("dicht")
    at.sidebar.select_slider(key="ep_slider").set_value(C.EP_WERTE[-1])
    at.sidebar.select_slider(key="c_slider").set_value(C.C_WERTE[-1])
    at.sidebar.select_slider(key="k_slider").set_value(C.K_WERTE[-1])
    at.sidebar.multiselect(key="tipps_multi").set_value(["manhattan", "plus9", "vstar", "zwei"])
    at.slider(key="gs_episoden").set_value(C.GS_EPISODEN_MAX)
    at.slider(key="sack_n").set_value(C.SACK_N_MAX)
    t0 = time.time()
    at.run(timeout=TIMEOUT)
    dauer = time.time() - t0
    _ok(at)
    assert dauer < 120, f"alle Regler am Maximum: {dauer:.0f} s"
