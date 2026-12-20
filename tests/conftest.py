"""Gemeinsame Pfade und Fixtures. BLAS-Threads auf 1 stehen vor dem ersten numpy-Import (Setzen danach wirkt nicht)."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sha_kurve  # noqa: E402
import sha_potenziale  # noqa: E402

KURZ_EPISODEN = 120      # Lernläufe der Oberflächentests
KURZ_GLEICHSCHRITT = 20


@pytest.fixture
def kleine_rechnung(monkeypatch):
    """Oberflächentests bedienen dieselbe App, aber jeder Lernlauf hat höchstens KURZ_EPISODEN Episoden und der Gleichschritt höchstens KURZ_GLEICHSCHRITT: geprüft werden
    Bedienung und Darstellung, keine Zahlen. Die Zahlen prüfen die übrigen Tests; der teuerste Fall und die Standardseite laufen in voller Größe. Zwischenspeicher davor und danach geleert."""
    import streamlit as st

    echt_kurve = sha_kurve.kurve
    echt_gs = sha_potenziale.gleichschritt

    def kurz_kurve(welt, bel, *a, **kw):
        kw["max_episoden"] = min(kw.get("max_episoden", KURZ_EPISODEN), KURZ_EPISODEN)
        return echt_kurve(welt, bel, *a, **kw)

    def kurz_gs(welten, phi_fn, *a, **kw):
        kw["episoden"] = min(kw.get("episoden", KURZ_GLEICHSCHRITT), KURZ_GLEICHSCHRITT)
        return echt_gs(welten, phi_fn, *a, **kw)

    monkeypatch.setattr(sha_kurve, "kurve", kurz_kurve)
    monkeypatch.setattr(sha_potenziale, "gleichschritt", kurz_gs)
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()
