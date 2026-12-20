"""Permalink (Begrenzen, Einrasten), Voreinstellungen und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler der Seitenleiste stehen immer da (kein ausblendbarer Regler), also braucht es das KEPT-Muster hier nicht."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import sha_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (kleinerer Wert bei Gleichstand)."""
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _belohnung(value):
    text = str(value).strip().lower()
    if text not in C.BELOHNUNGEN:
        raise ValueError(value)
    return text


def _tipp_liste(value):
    """Aus der Adresszeile („ohne,manhattan“) eine Liste: nur bekannte Namen, keine Wiederholung, in der Reihenfolge der Auswahlliste, höchstens MAX_TIPPS."""
    gewaehlt = {s for s in str(value).split(",") if s in C.TIPPS}
    return [t for t in C.TIPPS if t in gewaehlt][: C.MAX_TIPPS]


SETTING_SPECS = {
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "p_slider": SettingSpec("p", _naechster(C.P_WERTE), C.DEFAULT_P, C.P_WERTE[0], C.P_WERTE[-1]),
    "bel_radio": SettingSpec("bel", _belohnung, C.DEFAULT_BELOHNUNG),
    "tipps_multi": SettingSpec("tipps", _tipp_liste, list(C.DEFAULT_TIPPS)),
    "c_slider": SettingSpec("c", _naechster(C.C_WERTE), C.DEFAULT_C, C.C_WERTE[0], C.C_WERTE[-1]),
    "k_slider": SettingSpec("k", _naechster(C.K_WERTE), C.DEFAULT_K, C.K_WERTE[0], C.K_WERTE[-1]),
    "ep_slider": SettingSpec("ep", _naechster(C.EP_WERTE), C.DEFAULT_EP, C.EP_WERTE[0], C.EP_WERTE[-1]),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"n": "n_slider", "p": "p_slider", "bel": "bel_radio", "tipps": "tipps_multi", "c": "c_slider", "k": "k_slider", "ep": "ep_slider", "seed": "seed_input"}


def _standard(state_key):
    wert = SETTING_SPECS[state_key].default
    return list(wert) if isinstance(wert, (list, tuple)) else wert


def wert(state_key):
    """Aktueller Wert eines Reglers."""
    if state_key in st.session_state:
        return st.session_state[state_key]
    return _standard(state_key)


def init_session_state_defaults():
    for state_key in SETTING_SPECS:
        if state_key not in st.session_state:
            st.session_state[state_key] = _standard(state_key)


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            if isinstance(value, (list, tuple)):
                value = ",".join(value)
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler."""
    for key, state_key in PRESET_KEYS.items():
        value = C.PRESETS[name][key]
        st.session_state[state_key] = list(value) if isinstance(value, (list, tuple)) else value


def _gleich(a, b) -> bool:
    if isinstance(a, (list, tuple)):
        return sorted(a) == sorted(b)
    return a == b


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos, über alle Regler aus SETTING_SPECS)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(_gleich(wert(state_key), preset[preset_key_of[state_key]]) for state_key in SETTING_SPECS):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispiel laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
