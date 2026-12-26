"""Shaping, das hilft (oder nicht) - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück 4 der Reihe „Reward Design: Die Belohnung ist die Stellschraube“. Ein Tipp (Potenzial) ändert nie, was am Ende das Richtige ist, aber er ist nur der Anfangswert in der Tabelle des Lerners,
und der entscheidet über die Lernzeit.

Lauffähig mit: streamlit run app.py
"""

import os

# BLAS auf einem Thread: muss vor dem ersten numpy-Import stehen (sonst ist die exakte Auswertung bei Überbuchung der Kerne bis zu 40-mal langsamer).
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import streamlit as st  # noqa: E402

import sha_constants as C  # noqa: E402
import sha_evaluation as E  # noqa: E402
import sha_kurve as K  # noqa: E402
import sha_potenziale as X  # noqa: E402
import sha_visualization as V  # noqa: E402
import sha_welt as W  # noqa: E402
from sha_layout import dunkles_design, kopf_css  # noqa: E402
from sha_presets import (  # noqa: E402
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Shaping, das hilft (oder nicht) – Sebastian Hanisch", layout="wide")


def _bel(name: str):
    return X.SPAERLICH if name == "spaerlich" else X.DICHT


@st.cache_resource(show_spinner=False, max_entries=12)
def _welt(n, p, seed):
    return W.neue_welt(n, seed=seed, p=p)


@st.cache_resource(show_spinner=False, max_entries=60)
def _kurve(n, p, seed, bel_name, tipp, ep):
    """Ein Lernlauf (Lauf-Nummer 0, Zufalls-Seed der Seitenleiste) mit dem Tipp in der Belohnung."""
    w = _welt(n, p, seed)
    bel = _bel(bel_name)
    phi = X.tipp_phi(tipp, w, bel)
    return K.kurve(w, bel if phi is None else bel.mit(phi=phi), seed=seed, lauf=0, max_episoden=ep)


@st.cache_resource(show_spinner=False, max_entries=12)
def _kurve_zelle(p, seed, k, c, ep):
    """Ein Lernlauf im Raster der Karte (spärlich) mit dem Tipp c − k · Abstand."""
    w = _welt(C.KARTE_N, p, seed)
    return K.kurve(w, X.SPAERLICH.mit(phi=X.phi_manhattan(w, k, c)), seed=seed, lauf=0, max_episoden=ep)


@st.cache_resource(show_spinner=False, max_entries=8)
def _gleichschritt(n, p, seed, tipp, episoden, bel_name):
    return E.gleichschritt_lauf(n, p, seed, tipp, episoden, bel_name)


def _zeige(art_text):
    art, text = art_text
    getattr(st, art)(text)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in sha_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("💡 Shaping, das hilft (oder nicht)")
st.markdown(
    """
Ein Lagerroboter lernt im Labyrinth den Weg zum Ziel. Man kann ihm einen **Tipp** geben: auf jedem Feld eine Zahl, die sagt, wie gut das Feld ist, zum Beispiel „je näher am Ziel, desto besser“.
Ein solcher Tipp ändert nie, welcher Weg am Ende der beste ist, sofern er im Ziel 0 ist und als Zusatzbelohnung der Form γΦ(s′) − Φ(s) eingebaut wird (Abschnitt 1 und Fachteil). Aber er ändert, **wie schnell der Roboter ihn findet**, denn er ist nichts anderes als die Zahlen, mit denen die Tabelle des Roboters beginnt.
Die Frage dieser Demo: **Hilft ein Tipp dem Roboter beim Lernen?** Das Ergebnis ist überraschend: Der Tipp, den fast jeder zuerst wählt (Minus der Abstand zum Ziel), macht das Lernen im Raster 10 × 10 bei spärlicher Belohnung
**langsamer** und bei dichter Belohnung **schneller** (in kleineren Rastern bremst er nicht bei jeder Rutsch-Rate so deutlich, siehe „Wo die Annahmen enden“).

Weiter unten: **1️⃣ der Tipp ist nur ein Anfangswert**, **2️⃣ welcher Tipp hilft**, **3️⃣ Höhe und Gefälle**, **4️⃣ warum ein Minus bremst**, ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden**,
ein **🔬 Fachteil** mit den vorgerechneten Tabellen und **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/shaping-tipp-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter lernt in einem Labyrinth aus Regalen den Weg zum Ziel. Man kann ihm einen **Tipp** geben, eine Zahl je Feld, etwa „je näher am Ziel, desto besser“. Ist der Tipp im Ziel null, ändert er nicht, welcher Weg am Ende der beste ist. Er ist aber nichts anderes als die Zahlen, mit denen die **Tabelle** des Roboters beginnt, und die entscheiden, wie schnell er lernt.

Liegen diese Zahlen unter dem, was Stehenbleiben einbringt, sieht jeder Stoß gegen ein Regal ein wenig besser aus als etwas Neues zu probieren, und der Roboter kann hängen bleiben. Die Demo vergleicht viele Tipps, Höhen und Gefälle und zeigt, wann ein Tipp bremst und wann er hilft.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/shaping-tipp-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("Wörter, die gleich vorkommen", expanded=True):
    st.markdown(
        """
* **Belohnung:** Was der Roboter für einen Schritt bekommt. **Spärlich:** nur das Erreichen des Ziels zählt (+10). **Dicht:** zusätzlich −1 für jeden Schritt.
* **Tipp** (Fachwort: *Potenzial*): eine Zahl je Feld, die sagt, wie gut das Feld ist. Im Ziel selbst ist der Tipp immer 0.
* **Tabelle des Roboters** (Fachwort: *Q-Tabelle*): für jedes Feld und jede Richtung eine Zahl, wie gut der Roboter sie einschätzt. **Anfangswert:** die Zahlen, mit denen die Tabelle beginnt.
* **Episode:** ein Versuch vom Start bis zum Ziel (oder bis die Zeit abgelaufen ist). **Fertig** heißt: Der Roboter, der jetzt immer die beste Richtung seiner Tabelle wählt, erreicht das Ziel mit einem (abgezinsten, über das Rutschen gemittelten) Wert von mindestens 95 % des bestmöglichen Wertes am Start; das wird exakt gerechnet, nicht ausprobiert.
* **Stoß:** Der Roboter läuft gegen ein Regal oder den Rand und bleibt stehen. **Rutschen p:** mit dieser Wahrscheinlichkeit läuft er quer zur gewünschten Richtung.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Beispiel zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🌍 Die Aufgabe")
    n = st.slider("Raster (n × n Felder)", *bounds("n_slider"), key="n_slider", help="Größe des Labyrinths. Die vorgerechneten Tabellen gelten für 10 × 10 (die Karte in Abschnitt 3 für 8 × 8); bei kleineren Rastern ändert sich die Größe der Effekte, bei 6 × 6 fällt „bremst“ teils weg (Hinweis unter den Verdikten).")
    p = st.select_slider("Rutschen p", options=list(C.P_WERTE), key="p_slider", format_func=lambda x: E.zahl(x, 1),
                         help="Wahrscheinlichkeit, dass der Roboter quer zur gewählten Richtung läuft (je zur Hälfte nach links und rechts, nie rückwärts).")
    bel_name = st.radio("Belohnung", options=list(C.BELOHNUNGEN), format_func=lambda b: C.BELOHNUNG_NAMEN[b], key="bel_radio",
                        help="Spärlich: nur das Ziel zählt. Dicht: jeder Schritt kostet 1, das Ziel bringt 10. Gelernt wird mit dieser Belohnung; gemessen wird immer an der spärlichen (Ziel erreichen). Die Abschnitte 3 und 4 rechnen immer mit spärlicher Belohnung.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Bestimmt Labyrinth und alle Würfe des Roboters.")
    st.button("🎲 Neues Labyrinth", width="stretch", on_click=randomize_seed)
    st.header("💡 Die Tipps")
    gewaehlt = st.multiselect("Tipps im Vergleich (höchstens 4)", options=list(C.TIPPS), format_func=lambda t: C.TIPPS[t][0], key="tipps_multi", max_selections=C.MAX_TIPPS,
                              help="Für Abschnitt 2: Jeder gewählte Tipp bekommt einen eigenen Lernlauf, alle im selben Labyrinth.")
    ep = st.select_slider("Episoden je Lernlauf (höchstens)", options=list(C.EP_WERTE), key="ep_slider", format_func=lambda x: E.zahl(x),
                          help="Obergrenze der Episoden für die Lernläufe in Abschnitt 2 und 3. Wer bis dahin nicht fertig ist, wird als „nicht fertig“ gezeigt.")
    st.header("📐 Höhe und Gefälle")
    c = st.select_slider("Höhe c", options=list(C.C_WERTE), key="c_slider", format_func=lambda x: E.zahl(x),
                         help="Für Abschnitt 3: Der Tipp ist c − k · Abstand zum Ziel. Die Höhe c verschiebt alle Zahlen gemeinsam nach oben oder unten.")
    k = st.select_slider("Gefälle k", options=list(C.K_WERTE), key="k_slider", format_func=lambda x: E.zahl(x, 2),
                         help="Wie stark der Tipp mit dem Abstand zum Ziel abfällt. k = 0: derselbe Wert überall.")

tipps = [t for t in C.TIPPS if t in gewaehlt]
sync_query_params({"n_slider": int(n), "p_slider": float(p), "bel_radio": bel_name, "tipps_multi": tipps, "c_slider": float(c), "k_slider": float(k), "ep_slider": int(ep), "seed_input": int(seed)})
bel = _bel(bel_name)
welt = _welt(int(n), float(p), int(seed))

# --- 1. Der Tipp ist nur ein Anfangswert -----------------------------------------------------------------------------------------------------------------

st.subheader("1️⃣ Der Tipp ist nur ein Anfangswert")
st.markdown(
    "Zwei Roboter, ein Labyrinth, **dieselben Würfe** (dieselben Zufallsentscheidungen bei jedem Schritt; Fachwort: *im Gleichschritt*). **Roboter A** bekommt den Tipp als **Zusatzbelohnung** bei jedem Schritt "
    "(Tipp des neuen Feldes minus Tipp des alten). **Roboter B** bekommt keinen Zusatz, schreibt aber die Tipp-Zahlen **vorab in seine Tabelle**. Sind die beiden am Ende **gleich schlau**?"
)
g1, g2 = st.columns(2)
with g1:
    gs_tipp = st.selectbox("Tipp", options=[t for t in C.TIPPS if t != "ohne"], format_func=lambda t: C.TIPPS[t][0], key="gs_tipp")
with g2:
    gs_ep = st.slider("Episoden", C.GS_EPISODEN_MIN, C.GS_EPISODEN_MAX, C.GS_EPISODEN_DEFAULT, step=10, key="gs_episoden")
with st.spinner("Beide Roboter lernen im Gleichschritt …"):
    gs = _gleichschritt(int(n), float(p), int(seed), gs_tipp, int(gs_ep), bel_name)
_zeige(E.verdikt_gleichschritt(gs, C.TIPPS[gs_tipp][0], int(gs_ep)))
w1 = gs["welt"]
qa = gs["Q_A"][0, : w1.n].max(axis=1) + gs["phi"]
qb = gs["Q_B"][0, : w1.n].max(axis=1)
lo, hi = float(min(qa.min(), qb.min())), float(max(qa.max(), qb.max()))
f1, f2 = st.columns(2)
with f1:
    st.plotly_chart(V.build_felder(w1, qa, "Roboter A: bester Wert je Feld (Tabelle plus Tipp)", lo, hi), width="stretch", key="felder_a")
with f2:
    st.plotly_chart(V.build_felder(w1, qb, "Roboter B: bester Wert je Feld (Tabelle)", lo, hi), width="stretch", key="felder_b")
st.caption(
    "Jedes Feld zeigt den besten Wert, den der Roboter für dieses Feld in seiner Tabelle hat (S = Start, Z = Ziel, grau = Regal). Bei Roboter A steht der Tipp noch dazu, damit die Zahlen vergleichbar sind. "
    "**Botschaft: Shaping mit einem Tipp und ein Anfangswert in der Tabelle sind dieselbe Rechnung.**"
)
with st.expander("Die Zahlen dazu"):
    st.markdown(
        f"* Verglichen wurde nach jedem einzelnen Schritt der geänderte Tabelleneintrag und nach jeder Episode die ganze Tabelle: {E.zahl(gs['schritte_verglichen'])} Vergleiche in {int(gs_ep)} Episoden.\n"
        f"* Größter Unterschied zwischen den beiden Tabellen (A plus Tipp gegen B): {E.zahl_kurz(E.groesste_abweichung(gs))}.\n"
        f"* Läufe, die auseinanderlaufen (die Roboter wählen an einem Gleichstand verschieden): {int(gs['divergiert'].sum())} von 1. "
        f"Gleichstände gelten bei einem Abstand der besten Werte unter {E.zahl_kurz(C.TOLERANZ)} als Gleichstand; ohne diese Toleranz entscheiden Rechenfehler in der letzten Stelle, und die Roboter laufen je nach Tipp auseinander (kein Fehler der Gleichung).\n"
        "* **Voraussetzung:** Der Tipp ist im Ziel 0. Sonst unterscheiden sich die Tabellen schon beim ersten Zielschritt um α · γ · g (g: der Tipp im Ziel) und später um bis zu γ · g."
    )

st.markdown("---")

# --- 2. Welcher Tipp hilft? ------------------------------------------------------------------------------------------------------------------------------

st.subheader("2️⃣ Welcher Tipp hilft?")
st.markdown(
    f"**Oben:** ein Lernlauf je Tipp im selben Labyrinth (Raster {int(n)} × {int(n)}, Rutschen {E.zahl(p, 1)}, Zufalls-Seed {int(seed)}), höchstens {E.zahl(ep)} Episoden. Die Linie zeigt, wie gut die beste Richtung nach jeder Episode ist "
    "(1 = so gut wie möglich); ab der gestrichelten Linie (95 %) ist der Roboter **fertig**. Ein ✕ am Ende heißt: bis zur Obergrenze nicht fertig. **Unten:** dieselbe Frage über **100 Läufe** (20 Labyrinthe, je 5 Wiederholungen), vorgerechnet."
)
if not tipps:
    st.info("Bitte mindestens einen Tipp in der Seitenleiste wählen.")
else:
    kurven = {}
    with st.spinner("Rechne die Lernläufe …"):
        for t in tipps:
            kurven[t] = _kurve(int(n), float(p), int(seed), bel_name, t, int(ep))
    st.plotly_chart(V.build_guete(kurven, int(ep)), width="stretch", key="guete")
    zeilen = []
    for t in tipps:
        r = kurven[t]
        zeilen.append({"Tipp": C.TIPPS[t][0], "Was der Tipp ist": C.TIPPS[t][1], "Dieser Lauf": f"nicht fertig nach {E.zahl(ep)} Episoden" if r["zensiert"] else f"fertig nach {E.zahl(r['episoden'])} Episoden"})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("Ein einzelner Lauf ist nur ein Beispiel: dasselbe Labyrinth, andere Würfe, anderes Ergebnis. Ob ein Tipp **im Mittel** hilft, zeigt die Statistik darunter.")

    tz = E.tipp_zeilen(C.TABELLE_N, float(p), bel_name, tipps)
    ohne = E.zeile_phi(C.TABELLE_N, float(p), bel_name, "ohne")
    median_ohne = E.statistik(ohne)["median"] if ohne else None
    st.markdown(f"**Vorgerechnet:** Raster {C.TABELLE_N} × {C.TABELLE_N}, Rutschen {E.zahl(p, 1)}, {C.BELOHNUNG_NAMEN[bel_name]}; Median der Episoden bis fertig über {C.LAEUFE_JE_ZEILE} Läufe, Obergrenze {E.zahl(C.OBERGRENZE_TABELLE)}.")
    if any(z["stat"] is not None for z in tz):
        st.plotly_chart(V.build_balken(tz, median_ohne), width="stretch", key="balken")
    for art_text in E.verdikt_tipps(C.TABELLE_N, float(p), bel_name, tipps):
        _zeige(art_text)
    hinweis = E.raster_hinweis(int(n), float(p))
    if hinweis:
        st.info(hinweis)
    if bel_name == "spaerlich" and "weg" in tipps and "manhattan" in tipps:
        wf = E.weg_gegen_abstand(float(p))
        if wf:
            st.caption(wf)
    st.caption(
        "Der Median ist exakt, solange weniger als die Hälfte der Läufe die Obergrenze erreicht; bei der Hälfte oder mehr ist er nur eine untere Schranke („≥“). Mittelwerte sind bei Abbrüchen immer nur untere Schranken und stehen deshalb nicht da. "
        f"Einordnung nach dem Faktor des Medians: ab dem {E.zahl(E.FAKTOR_LANGSAMER * (1 + E.BAND), 1)}-fachen „bremst“, bis zum {E.zahl(E.FAKTOR_SCHNELLER * (1 - E.BAND), 2)}-fachen „hilft“, "
        f"zwischen dem {E.zahl(E.FAKTOR_SCHNELLER * (1 + E.BAND), 2)}- und dem {E.zahl(E.FAKTOR_LANGSAMER * (1 - E.BAND), 1)}-fachen „keine eindeutige Wirkung“, dazwischen je ein Band „Grenzfall“. "
        f"Erreichen mindestens {E.ABBRUCH_MEHR} Läufe mehr als ohne Tipp die Obergrenze, steht „langer Schwanz“, auch wenn der Median unauffällig ist. "
        "Die Zahlen sind eine Zufallsfolge des Lerners auf 20 Labyrinthen; mit anderen Folgen auf denselben Labyrinthen ändern sich die Faktoren (die Spannen stehen im Text)."
    )

st.markdown("---")

# --- 3. Höhe und Gefälle ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("3️⃣ Höhe und Gefälle")
st.markdown(
    f"Tipp = **c − k · Abstand zum Ziel**. Das Gefälle k sagt, wie stark der Tipp zum Ziel hin ansteigt, die Höhe c verschiebt alle Zahlen gemeinsam. Die Karte zeigt den Median der Episoden bis fertig "
    f"(Raster {C.KARTE_N} × {C.KARTE_N}, Rutschen {E.zahl(p, 1)}, **spärliche** Belohnung, 100 Läufe je Feld der Karte, Obergrenze {E.zahl(C.OBERGRENZE_KARTE)}; in Klammern: Läufe, die die Obergrenze erreichten). "
    "Grün ist schnell, rot langsam. Das Feld **c = 0, k = 0** (Tipp überall 0) ist das Lernen ohne Tipp. Höhe c und Gefälle k stellen Sie in der Seitenleiste ein."
)
med, abb = E.karte_matrix(float(p))
st.plotly_chart(V.build_karte(med, abb, (float(c), float(k)), naiv=(0.0, 1.0)), width="stretch", key="karte")
st.caption("Schwarzes Quadrat: der naive Tipp „Minus der Abstand“ (c = 0, k = 1). Blaue Raute: die Wahl in der Seitenleiste.")
wk = _welt(C.KARTE_N, float(p), int(seed))
phik = X.phi_manhattan(wk, float(k), float(c))
art, text = E.verdikt_karte(wk, X.SPAERLICH, phik, float(p), float(k), float(c))
getattr(st, art)(text)
with st.spinner("Ein Lernlauf mit dieser Wahl …"):
    lauf = _kurve_zelle(float(p), int(seed), float(k), float(c), int(ep))
st.markdown(f"**Ein Lauf live** (Zufalls-Seed {int(seed)}, Raster {C.KARTE_N} × {C.KARTE_N}): " + (f"nicht fertig nach {E.zahl(ep)} Episoden." if lauf["zensiert"] else f"fertig nach {E.zahl(lauf['episoden'])} Episoden."))
pg = E.politik_gleich(wk, X.SPAERLICH, phik)
if pg["gleich"]:
    st.success(f"**Der Weg bleibt derselbe.** Mit und ohne diesen Tipp ist dieselbe Richtung auf jedem Feld die beste (exakt gerechnet, größter Unterschied {E.zahl_kurz(pg['abweichung'])}); "
               f"der Verlust unter der wahren Belohnung ist {E.zahl(pg['verlust'], 4)}. **Die Höhe ändert nichts am Richtigen, aber viel an der Lernzeit (siehe die Karte).**")
else:
    st.warning(f"Mit diesem Tipp ändert sich die beste Richtung (Unterschied {E.zahl_kurz(pg['abweichung'])}, Verlust {E.zahl(pg['verlust'], 4)}). Das dürfte nicht passieren, wenn der Tipp im Ziel 0 ist.")

st.markdown("---")

# --- 4. Warum bremst ein Minus? --------------------------------------------------------------------------------------------------------------------------

st.subheader("4️⃣ Warum bremst ein Minus?")
st.markdown(
    "Das kleinste Labyrinth mit einer **Sackgasse**: oben links ein Feld, aus dem es nur zurück zum Start geht (Norden und Westen sind der Rand, Osten ein Regal). Der Roboter geht einmal hinein und läuft dann "
    "mehrmals gegen das Regal. Rechts steht, was in seiner Tabelle mit dem Wert des **Stoßes** passiert, wenn er mit dem Tipp „Höhe c minus Abstand“ beginnt. Der Tipp in der Sackgasse ist c − 2."
)
s1, s2 = st.columns(2)
with s1:
    sack_c = st.slider("Höhe c", C.SACK_C_MIN, C.SACK_C_MAX, C.SACK_C_DEFAULT, key="sack_c")
with s2:
    sack_n = st.slider("Zahl der Stöße", C.SACK_N_MIN, C.SACK_N_MAX, C.SACK_N_DEFAULT, key="sack_n")
sk = E.sackgasse(float(sack_c), int(sack_n))
sa, sb = st.columns([1, 2])
with sa:
    st.plotly_chart(V.build_felder(sk["welt"], X.phi_manhattan(sk["welt"], 1.0, float(sack_c)), "Der Tipp auf jedem Feld", beschriftung=True), width="stretch", key="sack_felder")
with sb:
    st.plotly_chart(V.build_sackgasse(sk["verlauf"], sk["phi_sackgasse"], sk["fixpunkt"]), width="stretch", key="sack_verlauf")
_zeige(E.verdikt_sackgasse(sk, float(sack_c), int(sack_n)))
st.caption(
    f"Zusatz in der Sackgasse beim Stoß: {E.zahl(sk['zusatz_stoss'], 2)} (immer (γ − 1) mal der Tipp des Feldes, mit γ = {E.zahl(C.GAMMA, 2)}); beim Hineingehen vom Start: {E.zahl(sk['zusatz_hinein'], 2)}; beim Zurückgehen: {E.zahl(sk['zusatz_zurueck'], 2)}. "
    "**Botschaft:** Liegt der Tipp **unter dem Wert des Stehenbleibens** (hier 0, weil nur das Ziel zählt), wird dem Roboter jeder Stoß ein wenig belohnt, und das Ausprobierte sieht besser aus als das Unbekannte. "
    "Das ist eine **Bedingung** für das Bremsen, nicht schon der ganze Grund: Wie stark der Tipp bremst, hängt auch von seiner Form ab (Vergleich „Minus der Weg“ in Abschnitt 2)."
)

st.markdown("---")

with st.expander("🧮 Beispiel von Hand: die Sackgasse"):
    h0 = E.sackgasse(0.0, 7)
    h10 = E.sackgasse(10.0, 7)
    st.markdown(
        f"""
Das Labyrinth ist 2 × 3 Felder groß: oben links die **Sackgasse**, in der Mitte oben ein Regal, oben rechts das Ziel; unten links der Start, daneben zwei Felder. Belohnung spärlich (Ziel +10), γ = 0,99, Lernrate α = 0,5, ohne Rutschen.
Abstand zum Ziel: Start 3, Sackgasse 2, unten Mitte 2, unten rechts 1.

**Tipp „Minus der Abstand“** (Start −3, Sackgasse −2, …). Roboter B (Anfangswerte = Tipp) geht vom Start nach Norden in die Sackgasse: Q = −3 + 0,5 · (0,99 · (−2) − (−3)) = **−2,49**.
Der Zusatz von Roboter A für denselben Schritt ist 0,99 · (−2) + 3 = +1,02 und sein Eintrag 0,5 · 1,02 = 0,51; mit dem Tipp wieder dazugerechnet −3 + 0,51 = −2,49: **dasselbe**.
Erster Stoß gegen das Regal: Zusatz 0,99 · (−2) + 2 = **+0,02**, Wert −2 + 0,5 · (0,99 · (−2) + 2) = **{E.zahl(h0['verlauf'][1], 2)}** und damit besser als die noch nicht probierten Richtungen (−2).
Nach sieben Stößen: Wert des Stoßes {E.zahl(h0['verlauf'][7], 5)} (er klettert gegen 0, den Wert des Stehenbleibens); der Rückweg zum Start kommt nach einem Versuch nur auf {E.zahl(h0['q_rueckweg'], 5)}.

**Tipp „10 minus Abstand“** (Start 7, Sackgasse 8, …): Zusatz beim Stoß 0,99 · 8 − 8 = **−0,08**, erster Stoß: Wert 8 + 0,5 · (0,99 · 8 − 8) = **{E.zahl(h10['verlauf'][1], 2)}**, schlechter als die unprobierten 8: Der Roboter probiert eine andere Richtung.
Nach sieben Stößen {E.zahl(h10['verlauf'][7], 5)}.

Die Tests `tests/test_algorithm.py` rechnen das nach.
        """
    )

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Der Tipp ist im Ziel 0** | Sonst sind Shaping und Anfangswert nicht mehr dasselbe: die Tabellen weichen schon beim ersten Zielschritt voneinander ab. | Stück 3 der Reihe: der Weg bleibt gleich |
| **Der Tipp hängt nur vom Feld ab** | Ein Tipp, der von der Zeit abhängt, ist kein Anfangswert mehr (Devlin und Kudenko 2012); bei einem Tipp, der von der Richtung abhängt, gilt die Invarianz nicht von selbst (Wiewiora, Cottrell und Elkan 2003). Beides ist hier nicht gebaut. | – |
| **Q-Lernen mit Tabelle, α = {C.ALPHA}, ε = {C.EPS}, γ = {C.GAMMA}** | Die Gleichung gilt für Q-Lernen mit Tabelle (Wiewiora 2003). Sarsa, Netze und andere Lernraten sind nicht gemessen. | – |
| **Raster {C.TABELLE_N} × {C.TABELLE_N} (Karte {C.KARTE_N} × {C.KARTE_N}), Regale mit 22 % Wahrscheinlichkeit je Feld, Rutschen quer zur Richtung bis 0,2** | Die Zahlen gelten für diese Labyrinthe (20 je Tabelle) und eine Zufallsfolge des Lerners; mit anderen Folgen ändern sich die Faktoren. Gemessen von 6 × 6 bis 10 × 10: Gefälle im Wertebereich schneller, Minus der Abstand langsamer, außer bei 6 × 6 mit Rutschen 0,2 (dort ist die Richtung nicht gesichert). Die Größe ist nicht übertragbar: bei 8 × 8 und 6 × 6 erreicht „bremst“ teils nicht die Schwelle. | – |
| **Spärliche Belohnung: nur das Ziel; dicht: −1 je Schritt** | Gemessen ist nur die Messlatte „Ziel erreichen“. Andere Belohnungen (Strafen, Boni) sind nicht gemessen. | Stücke 5 bis 7 der Reihe |

**Weiter in der Reihe:** [Value Iteration](https://sebastianhanisch-value-iteration-demo.streamlit.app/) und [Q-Learning](https://sebastianhanisch-q-learning-demo.streamlit.app/) erklären die Verfahren, die hier laufen.
"""
)

with st.expander("🔬 Fachteil: Messungen, Abbrüche und Voraussetzungen"):
    st.markdown(
        """
**Aussage (Wiewiora 2003):** Ein Q-Lerner mit Zusatzbelohnung F = γΦ(s′) − Φ(s) und Anfangswerten 0 und ein Q-Lerner ohne Zusatz mit Anfangswerten Q₀(s, a) = Φ(s) haben bei **derselben Erfahrungsfolge**
zu jedem Zeitpunkt Tabellen, die sich in jedem Eintrag genau um Φ(s) unterscheiden, und damit dieselben Entscheidungen (gierig, ε-gierig, Boltzmann). Bewiesen ist das für Q-Lernen mit Tabelle und gleicher Lernrate.
**Beweisidee in drei Zeilen:** Setzt man Q_A = Q_B − Φ in die Aktualisierung von A ein, hebt sich der Zusatz γΦ(s′) − Φ(s) gegen die Verschiebung der Tabelle genau auf. Im Ziel (kein Nachfolgewert) bleibt ein Rest γ·Φ(Ziel), deshalb **Φ(Ziel) = 0**.
**Wert des Stehenbleibens:** Er ist r/(1 − γ), r = Belohnung je Schritt (spärlich 0, dicht −100). Läuft der Roboter gegen ein Regal, bleibt er auf dem Feld; der Zusatz ist dann (γ − 1)·Φ(s).
Liegt der Tipp **unter diesem Wert**, steigt der Wert des Stoßes schon beim ersten Stoß über den der unprobierten Richtungen, wiederholte Stöße führen ihn gegen r/(1 − γ), und der gierige Roboter kann dabei bleiben (Einsperrung), bis Zufall oder ein Wert vom Ziel her ihn befreit.
Das ist eine **Deutung** und eine **Bedingung**, kein Beweis für jeden Abbruch: „Minus der Weg“ liegt auf denselben Feldern darunter wie „Minus der Abstand“ und bremst doch deutlich weniger (mit drei Zufallsfolgen bei jeder Rutsch-Rate unter der Spanne von „Minus der Abstand“, bei Rutschen 0,1 aber in einer Folge bis zum 3,1-Fachen; siehe die Tabelle unten und Abschnitt 2); die Form des Tipps zählt auch.
        """
    )
    st.markdown(f"**Alle vorgerechneten Zeilen dieser Einstellung** (Raster {C.TABELLE_N} × {C.TABELLE_N}, Rutschen {E.zahl(p, 1)}, {C.BELOHNUNG_NAMEN[bel_name]}, 100 Läufe, Obergrenze {E.zahl(C.OBERGRENZE_TABELLE)}):")
    st.dataframe([{k_.replace("_", " "): v for k_, v in z.items()} for z in E.phi_tabelle(C.TABELLE_N, float(p), bel_name)], hide_index=True, width="stretch")
    st.caption("Vielfaches: Median mit Tipp geteilt durch Median ohne Tipp. „Anteil unter Stehenbleiben“: Anteil der Felder, auf denen der Tipp unter dem Wert des Stehenbleibens liegt. "
               "„Anteil mindestens V*“: Anteil der Felder, auf denen der Tipp mindestens so hoch ist wie der wahre Wert. Trainingsschritte: Mittel über die Läufe (bei Abbruch bis zur Obergrenze).")

    ab = E.abbruch_bericht(C.TABELLE_N, 0.0)
    if ab is not None:
        st.markdown("**Die Abbrüche sind lange Schwänze, kein „nie“.**")
        kat = ab["kategorien"]
        text = (f"Beim Tipp „Minus der Abstand“ (spärlich, Rutschen 0, Raster {C.TABELLE_N} × {C.TABELLE_N}) erreichten {ab['abbrueche']} von 100 Läufen die Obergrenze {E.zahl(ab['obergrenze'])}. "
                f"Zustand der gierigen Politik dort: in {kat['stoss']} Läufen läuft sie fast nur gegen Regal oder Rand (mindestens 90 % der erwarteten Besuche in Stoß-Feldern) und erreicht das Ziel nie, "
                f"in {kat['kreisen']} kreist sie ohne Stoß (höchstens 10 % Stoß-Besuche) und erreicht das Ziel nie, in {kat['gemischt']} gemischt, in {kat['erreicht']} erreicht sie das Ziel, aber nicht gut genug.")
        if ab["ende"] is not None and ab["ende"]["fertig"]:
            e = ab["ende"]
            text += (f" Mit derselben Würfelfolge und Obergrenze {E.zahl(e['cap'])} werden {e['fertig']} dieser {e['von']} Läufe doch noch fertig, nach {E.zahl(e['minimum'])} bis {E.zahl(e['maximum'])} Episoden "
                     f"(Median {E.zahl(e['median'])}).")
        elif ab["ende"] is not None:
            text += f" Mit Obergrenze {E.zahl(ab['ende']['cap'])} wird keiner dieser Läufe fertig."
        c40 = ab.get("cap40")
        if c40 is not None:
            k40 = c40["kategorien"]
            text += (f" **Die Zählung hängt an der Obergrenze:** bei {E.zahl(c40['cap'])} statt {E.zahl(ab['obergrenze'])} sind {c40['fertig']} dieser {c40['von']} Läufe fertig, und von den übrigen {c40['offen']} laufen "
                     f"{k40['stoss']} fast nur gegen Regal oder Rand, {k40['kreisen']} kreisen, {k40['gemischt']} gemischt, {k40['erreicht']} erreichen das Ziel, aber nicht gut genug.")
        st.markdown(text)
        w_text = E.weg_gegen_abstand(0.0)
        if w_text:
            st.markdown("**Minus der Weg, p = 0:** " + w_text)

    sch = E.schritt_tabelle()
    if sch:
        st.markdown("**Der Schrittabzug und der Tipp „Minus der Abstand“** (spärlich mit Abzug r je Schritt, Ziel +10, Raster 10 × 10, Rutschen 0). Der Wert des Stehenbleibens ist 100 · r; ein Stoß wird bezahlt, wo der Tipp darunter liegt. Die Zeile r = 0 ist eine zweite Messung mit anderen Würfen als die Haupttabelle (daher 380 statt 417,5 ohne Tipp und 1 737,5 statt 1 075 mit Tipp). Der Median ohne Tipp fällt schon beim ersten Abzug von 380 auf 61 bis 69: gegen diesen Nullstart bremst der Tipp bei kleinem Abzug am stärksten.")
        st.dataframe([{"Abzug r": E.zahl(s["r"], 2), "Wert des Stehenbleibens": E.zahl(s["stehenbleiben"]), "Median ohne Tipp (Abbrüche)": f"{E.median_text(s['ohne'])} ({s['ohne']['abbrueche']})",
                       "Median mit Tipp (Abbrüche)": f"{E.median_text(s['mit'])} ({s['mit']['abbrueche']})"} for s in sch], hide_index=True, width="stretch")
    dt = E.dicht_tabelle()
    if dt:
        st.markdown("**Dichte Belohnung, Tipp „c − Abstand“** (−1 je Schritt, Ziel +10, Raster 10 × 10, Rutschen 0). Der Wert des Stehenbleibens ist −100, der größte Wert eines Feldes 9.")
        st.dataframe([{"Höhe c": "ohne Tipp" if z["c"] is None else E.zahl(z["c"]), "Tipp von … bis": "–" if z["phi_min"] is None else f"{E.zahl(z['phi_min'])} bis {E.zahl(z['phi_max'])}",
                       "Median (Abbrüche)": f"{E.median_text(z['stat'])} ({z['stat']['abbrueche']})"} for z in dt], hide_index=True, width="stretch")
    st.markdown(
        """
**Quellen** (nur als gelesene Sätze, Beweise nicht durchgearbeitet): Ng, Harada und Russell (1999): Zusatz F = γΦ(s′) − Φ(s) lässt die beste Politik unverändert (Satz 1, Korollar 2); der Satz sagt nichts über die Lerngeschwindigkeit; ihre Lernversuche (Abschnitt 4: Raster 10 × 10, −1 je Schritt, Sarsa, 40 Läufe) berichten laut Text eine deutliche Beschleunigung durch die Potenziale (nur aus einer Abbildung, nicht nachgerechnet).
Wiewiora (2003, JAIR 19): Äquivalenz mit dem Anfangswert für Q-Lernen mit Tabelle; die Note warnt selbst vor schlechter Wahl des Potenzials. Devlin und Kudenko (2012): zeitabhängige Potenziale. Wiewiora, Cottrell und Elkan (2003): Potenziale, die von der Richtung abhängen; die Invarianz gilt dann nicht von selbst.
**Eigene Ergänzung, nicht aus den Quellen:** die Behandlung des absorbierenden Ziels (Φ(Ziel) = 0; ohne diese Bedingung weicht die Tabelle um α · γ · g beim ersten Zielschritt ab, später um bis zu γ · g, geprüft im Test) und die Regel „Wert des Stehenbleibens“.
Die Wahl der Tipps, die Messlatte, die Regel „Wert des Stehenbleibens“ und alle Zahlen dieser Seite sind eigene Messungen mit SplitMix64 (`sha_rng.py`), keine Zahlen aus der Literatur.
        """
    )

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/shaping-tipp-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein Labyrinth mit absorbierendem Ziel, einer Belohnung (spärlich oder dicht), Rutschen mit Wahrscheinlichkeit $p$ und ein Tipp $\Phi$ mit $\Phi(\text{Ziel}) = 0$. Der Lerner ist Q-Learning mit Tabelle. Gesucht ist, wie viele Episoden er bis zur Zielgüte braucht und wie das vom Anfangswert $\Phi$ abhängt.

| Symbol | Bedeutung |
|---|---|
| $s$, $s'$, $a$, $r$ | Feld, Folgefeld, gewählte Richtung, Belohnung des Schrittes |
| $\Phi(s)$ | Tipp (Potenzial) des Feldes $s$; im Ziel 0 |
| $F(s,s')$ | Zusatzbelohnung des Tipps beim Schritt von $s$ nach $s'$ |
| $Q_A$, $Q_B$ | Tabelle des Roboters mit Zusatzbelohnung bzw. mit dem Tipp als Anfangswert |
| $\alpha$, $\gamma$, $\varepsilon$ | Lernrate, Abzinsung, Anteil zufälliger Richtungswahl |
| $r_{\text{Schritt}}$ | Belohnung je Schritt (spärlich 0, dicht −1); $r_{\text{Schritt}}/(1-\gamma)$ ist der Wert des Stehenbleibens |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/shaping-tipp-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben ist ein Labyrinth als Markow-Entscheidungsproblem mit Zuständen $s$ (Felder), Aktionen $a$ (vier Richtungen), Übergängen $P$ (mit Rutschen), Belohnung $r(s,a,s')$, Abzinsung $\gamma$ und absorbierendem Ziel,
dazu ein Tipp $\Phi : S \to \mathbb{R}$ mit $\Phi(\text{Ziel}) = 0$. Gesucht ist, wie viele Episoden ein Q-Lerner bis zur Zielgüte braucht.

| Symbol | Bedeutung |
|---|---|
| $\Phi(s)$ | Tipp (Potenzial) des Feldes $s$ |
| $F(s,s') = \gamma\,\Phi(s') - \Phi(s)$ | Zusatzbelohnung des Shapings |
| $Q_A,\ Q_B$ | Tabelle des Roboters mit Zusatz ($Q_A(0)=0$) bzw. ohne Zusatz mit $Q_B(0)(s,a)=\Phi(s)$ |
| $\alpha,\ \varepsilon$ | Lernrate und Erkundungsrate |
| $r_{\text{Schritt}}$ | Belohnung je Schritt (spärlich $0$, dicht $-1$) |

**Aktualisierung (Q-Lernen mit Tabelle):** $Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + F + \gamma \max_{a'} Q(s',a') - Q(s,a)\big]$, im Ziel ohne den Term $\gamma \max Q$.

**Äquivalenz** (Wiewiora 2003): Bei gleicher Erfahrungsfolge gilt zu jedem Zeitpunkt
$$Q_A(s,a) = Q_B(s,a) - \Phi(s).$$
Einsetzen in die Aktualisierung von $A$: $Q_B - \Phi(s) + \alpha\big[r + \gamma\Phi(s') - \Phi(s) + \gamma\max Q_B(s',\cdot) - \gamma\Phi(s') - Q_B + \Phi(s)\big] = Q_B - \Phi(s) + \alpha\big[r + \gamma\max Q_B(s',\cdot) - Q_B\big]$. Im Ziel bleibt $\gamma\Phi(\text{Ziel})$ übrig.

**Stoß.** Bei $s' = s$ ist $F = (\gamma - 1)\Phi(s)$. Der Wert des Stoßes (Roboter $B$, vorher alle Werte des Feldes gleich $\Phi(s)$) ist nach dem ersten Stoß
$$Q_B = \Phi(s) + \alpha(1-\gamma)\Big(\tfrac{r_{\text{Schritt}}}{1-\gamma} - \Phi(s)\Big),$$
also größer als $\Phi(s)$ genau dann, wenn $\Phi(s) < r_{\text{Schritt}}/(1-\gamma)$ (dem **Wert des Stehenbleibens**). Liegt $\Phi(s)$ darunter, ist die gestoßene Richtung damit die beste, und wiederholte Stöße führen $Q_B$ gegen $r_{\text{Schritt}}/(1-\gamma)$.
Liegt $\Phi(s)$ darüber, sinkt der Eintrag unter die unprobierten Richtungen; solange diese bei $\Phi(s)$ bleiben, nähert er sich bei wiederholten Stößen $r_{\text{Schritt}} + \gamma\,\Phi(s)$.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
