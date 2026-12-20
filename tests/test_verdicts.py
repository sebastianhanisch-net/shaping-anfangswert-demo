"""Verdikte: jede Schwelle an beiden Seiten, jeder Zweig, auf selbstgebauten Tabellen (keine Messdaten nötig); dazu: keine Schwelle der Anzeige liegt in den echten Zeilen auf der Messerschneide."""

from pathlib import Path

import numpy as np
import pytest

import sha_constants as C
import sha_evaluation as E
import sha_welt as W


def _zeile(median, abbrueche=0, n=100):
    eps = [float(median)] * (n - abbrueche) + [20000.0] * abbrueche
    return dict(eps=eps, cens=[False] * (n - abbrueche) + [True] * abbrueche, schritte=[1.0] * n)


@pytest.fixture
def tab(monkeypatch):
    def setze(zeilen, bel="spaerlich", n=10, p=0.0):
        monkeypatch.setattr(E, "tabellen", lambda: {f"phi|N{n}|p{p}": {f"{bel}|{k}": v for k, v in zeilen.items()}})
        monkeypatch.setattr(E, "streuung", lambda: {})
    return setze


# ---------------------------------------------------------------------------------------------------------------- Schwellen
@pytest.mark.parametrize("f,soll", [(2.2, "bremst"), (2.2001, "bremst"), (100.0, "bremst"), (2.1999, "grenze"), (2.0, "grenze"), (1.8001, "grenze"), (1.8, "aehnlich"), (1.0, "aehnlich"),
                                    (0.5501, "aehnlich"), (0.55, "aehnlich"), (0.5499, "grenze"), (0.5, "grenze"), (0.4501, "grenze"), (0.45, "hilft"), (0.001, "hilft")])
def test_urteil_faktor_an_beiden_seiten_der_schwellen_und_der_baender(f, soll):
    # Um die Schwellen 2 und 0,5 liegt ein Band von ±10 %: dort steht „Grenzfall“. Die Randwerte 2,2 / 1,8 / 0,55 / 0,45 hier sind Rechengrenzen der Funktion, keine Messwerte.
    assert E.urteil_faktor(f) == soll


def test_faktor_ohne_vergleichswert_ist_unendlich_statt_fehler():
    assert E.faktor(10.0, 0.0) == float("inf") and E.faktor(10.0, 5.0) == 2.0


@pytest.mark.parametrize("median,art", [(300, "warning"), (210, "info"), (150, "info"), (60, "info"), (50, "info"), (40, "success"), (10, "success")])
def test_verdikt_tipps_art_folgt_dem_faktor(tab, median, art):
    tab({"ohne": _zeile(100), "manhattan": _zeile(median)})
    z = E.verdikt_tipps(10, 0.0, "spaerlich", ["ohne", "manhattan"])
    assert [a for a, _ in z] == ["info", art]


def test_verdikt_tipps_nennt_abbrueche_und_untere_schranke(tab):
    tab({"ohne": _zeile(100), "manhattan": _zeile(20000, abbrueche=60)})
    (_, t0), (art, t1) = E.verdikt_tipps(10, 0.0, "spaerlich", ["ohne", "manhattan"])
    assert art == "warning" and "mindestens" in t1 and "60 von 100" in t1 and "bremst" in t1
    assert "Vergleichswert" in t0


def test_untere_schranke_beginnt_bei_der_haelfte_der_abbrueche():
    assert E.statistik(_zeile(10, abbrueche=49))["untere_schranke"] is False
    assert E.statistik(_zeile(10, abbrueche=50))["untere_schranke"] is True


def test_verdikt_tipps_ohne_vorgerechnete_zeile_sagt_das(tab):
    tab({"ohne": _zeile(100)})
    (_, t0), (art, t1) = E.verdikt_tipps(10, 0.0, "spaerlich", ["ohne", "vstar"])
    assert art == "info" and "nicht vorgerechnet" in t1
    z = E.verdikt_tipps(8, 0.2, "spaerlich", ["ohne"])
    assert z[0][0] == "info" and "nicht vorgerechnet" in z[0][1]


def test_zahlenformat():
    assert E.zahl(1234567) == "1 234 567" and E.zahl(2.5, 1) == "2,5" and E.zahl(-3.25, 2) == "-3,25" and E.zahl(0) == "0"
    assert E.zahl_kurz(0) == "0" and E.zahl_kurz(5.8e-13) == "5,8e-13" and E.zahl_kurz(2e-9) == "2,0e-9"


# ---------------------------------------------------------------------------------------------------------------- Gleichschritt
def _res(abw=1e-13, div=False, luecke=1e-12):
    return dict(max_abw_schritt=abw, max_abw_tabelle=np.array([abw / 2, abw]), schritte_verglichen=12345, divergiert=np.array([div]), div_episode=np.array([3 if div else -1]),
                div_luecke=np.array([luecke if div else np.nan]))


def test_verdikt_gleichschritt_drei_zweige():
    art, text = E.verdikt_gleichschritt(_res(), "Minus der Abstand", 100)
    assert art == "success" and "gleich schlau" in text and "12 345" in text
    art, text = E.verdikt_gleichschritt(_res(abw=1e-6), "x", 100)
    assert art == "warning" and "mehr als die Toleranz" in text
    art, text = E.verdikt_gleichschritt(_res(div=True), "x", 100)
    assert art == "warning" and "Gleichstand" in text and "Episode 4" in text


def test_toleranz_grenze_gleichschritt():
    assert E.verdikt_gleichschritt(_res(abw=C.TOLERANZ), "x", 10)[0] == "success"
    assert E.verdikt_gleichschritt(_res(abw=C.TOLERANZ * 1.01), "x", 10)[0] == "warning"


# ---------------------------------------------------------------------------------------------------------------- Sackgasse
@pytest.mark.parametrize("c,wahl,art", [(-3, "Stoß", "warning"), (0, "Stoß", "warning"), (1, "Stoß", "warning"), (2, "gleich", "info"), (3, "anderes", "success"), (10, "anderes", "success")])
def test_verdikt_sackgasse_folgt_dem_vorzeichen_des_tipps(c, wahl, art):
    s = E.sackgasse(float(c), 7)
    assert s["wahl"] == wahl
    a, text = E.verdikt_sackgasse(s, float(c), 7)
    assert a == art and ("unter 0" in text) == (wahl == "Stoß")


# ---------------------------------------------------------------------------------------------------------------- Karte
def test_verdikt_karte_ohne_zelle_nennt_nur_die_lage(monkeypatch):
    monkeypatch.setattr(E, "tabellen", lambda: {})
    monkeypatch.setattr(E, "streuung", lambda: {})
    w = W.neue_welt(8, seed=9100)
    from sha_potenziale import SPAERLICH, phi_manhattan
    art, text = E.verdikt_karte(w, SPAERLICH, phi_manhattan(w, 1.0, 0.0), 0.0, 1.0, 0.0)
    assert art == "info" and "Stehenbleibens" in text


def test_verdikt_karte_arten(monkeypatch):
    karte = {"k=0.0|c=0.0": _zeile(100), "k=1.0|c=0.0": _zeile(300), "k=1.0|c=10.0": _zeile(40), "k=0.5|c=5.0": _zeile(120)}
    monkeypatch.setattr(E, "tabellen", lambda: {f"karte|N{C.KARTE_N}|p0.0": karte})
    monkeypatch.setattr(E, "streuung", lambda: {})
    w = W.neue_welt(C.KARTE_N, seed=9100)
    from sha_potenziale import SPAERLICH, phi_manhattan
    arten = {(k, c): E.verdikt_karte(w, SPAERLICH, phi_manhattan(w, k, c), 0.0, k, c)[0] for (k, c) in [(1.0, 0.0), (1.0, 10.0), (0.5, 5.0)]}
    assert arten == {(1.0, 0.0): "warning", (1.0, 10.0): "success", (0.5, 5.0): "info"}


# ---------------------------------------------------------------------------------------------------------------- echte Zeilen
def _alle_faktoren():
    """(Tabelle, Zeile, Faktor gegen die Zeile ohne Tipp) für alle Zeilen der Tipp-Tabellen und der Karten."""
    aus = []
    for schluessel, zeilen in E.tabellen().items():
        if schluessel.startswith("phi|"):
            for name, z in zeilen.items():
                bel, tipp = name.split("|")
                if tipp != "ohne":
                    aus.append((schluessel, name, E.faktor(E.statistik(z)["median"], E.statistik(zeilen[f"{bel}|ohne"])["median"])))
        elif schluessel.startswith("karte|"):
            ref = E.statistik(zeilen["k=0.0|c=0.0"])["median"]
            for name, z in zeilen.items():
                if name != "k=0.0|c=0.0":
                    aus.append((schluessel, name, E.faktor(E.statistik(z)["median"], ref)))
    return aus


def test_die_echten_zeilen_haben_urteile_aller_arten_und_die_grenzfaelle_sind_benannt():
    faktoren = _alle_faktoren()
    assert len(faktoren) > 150
    arten = {E.urteil_faktor(f) for _, _, f in faktoren}
    assert {"bremst", "hilft", "aehnlich", "grenze"} <= arten


def test_kein_echter_faktor_liegt_dicht_an_einer_bandkante():
    """Die Bänder haben selbst Kanten (1,8 / 2,2 / 0,45 / 0,55). Ein Messwert, der um 0,1 % darüber oder darunter anders eingeordnet würde, wäre auf Linux-CI
    nicht gesichert. Die Tabelle ist eine eingefrorene Datei (die CI rechnet sie nicht neu); ein Neumessen mit anderer Rechengenauigkeit dürfte aber keine Einordnung kippen."""
    schlecht = [(t, n, round(f, 4)) for t, n, f in _alle_faktoren() if E.urteil_faktor(f * 0.999) != E.urteil_faktor(f * 1.001)]
    assert not schlecht, schlecht


# ---------------------------------------------------------------------------------------------------------------- Zahlenformat: Halbwerte
def test_halbe_werte_werden_aufgerundet_und_medians_zeigen_die_halbe_stelle():
    assert E.zahl(282.5) == "283" and E.zahl(417.5) == "418" and E.zahl(1312.5) == "1 313" and E.zahl(0.5) == "1" and E.zahl(-0.0) == "0"
    assert E.zahl_med(417.5) == "417,5" and E.zahl_med(282.0) == "282" and E.zahl_med(1312.5) == "1 312,5"
    assert E.zahl(float("inf")) == "unendlich"


def test_stoss_text_im_singular():
    assert E.stoss_text(1) == "1 Stoß" and E.stoss_text(7) == "7 Stößen"
    s = E.sackgasse(0.0, 1)
    assert "nach 1 Stoß " in E.verdikt_sackgasse(s, 0.0, 1)[1] and "1 Stößen" not in E.verdikt_sackgasse(s, 0.0, 1)[1]


# ---------------------------------------------------------------------------------------------------------------- Abbruchanteil geht in das Urteil ein
@pytest.mark.parametrize("mehr,soll", [(0, "aehnlich"), (E.ABBRUCH_MEHR - 1, "aehnlich"), (E.ABBRUCH_MEHR, "schwanz"), (E.ABBRUCH_MEHR + 10, "schwanz")])
def test_urteil_mit_abbruchanteil(mehr, soll):
    assert E.urteil_faktor(1.2, mehr) == soll


def test_bremst_hat_vorrang_und_schwanz_gilt_auch_bei_schnellem_median():
    assert E.urteil_faktor(3.0, 40) == "bremst" and E.urteil_faktor(0.3, 20) == "schwanz" and E.urteil_faktor(0.3, 14) == "hilft"


def test_verdikttext_nennt_den_langen_schwanz_und_die_abbrueche_beider_zeilen(tab):
    tab({"ohne": _zeile(100, abbrueche=1), "manhattan": _zeile(150, abbrueche=24)})
    (_, _), (art, text) = E.verdikt_tipps(10, 0.0, "spaerlich", ["ohne", "manhattan"])
    assert art == "warning" and "langen Schwanz" in text and "23 Läufe mehr" in text and "(1)" in text and "keine eindeutige Wirkung" not in text


def test_kein_urteil_ohne_eindeutige_wirkung_bei_vielen_abbruechen(tab):
    tab({"ohne": _zeile(100), "manhattan": _zeile(150, abbrueche=14)})
    (_, _), (art, text) = E.verdikt_tipps(10, 0.0, "spaerlich", ["ohne", "manhattan"])
    assert art == "info" and "keine eindeutige Wirkung" in text and "14 von 100" in text


def test_der_wortlaut_kaum_ein_unterschied_kommt_nirgends_vor(tab):
    tab({"ohne": _zeile(100), "manhattan": _zeile(150)})
    assert "kaum ein Unterschied" not in " ".join(t for _, t in E.verdikt_tipps(10, 0.0, "spaerlich", ["ohne", "manhattan"]))
    assert "kaum ein Unterschied" not in (Path(__file__).resolve().parent.parent / "sha_evaluation.py").read_text(encoding="utf-8")


def test_verdikt_karte_mit_langem_schwanz(monkeypatch):
    karte = {"k=0.0|c=0.0": _zeile(100, abbrueche=1), "k=0.25|c=0.0": _zeile(150, abbrueche=24)}
    monkeypatch.setattr(E, "tabellen", lambda: {f"karte|N{C.KARTE_N}|p0.1": karte})
    monkeypatch.setattr(E, "streuung", lambda: {})
    w = W.neue_welt(C.KARTE_N, seed=9100)
    from sha_potenziale import SPAERLICH, phi_manhattan
    art, text = E.verdikt_karte(w, SPAERLICH, phi_manhattan(w, 0.25, 0.0), 0.1, 0.25, 0.0)
    assert art == "warning" and "langen Schwanz" in text and "23 Läufe mehr" in text


def test_in_den_echten_zeilen_steht_kein_grenzwert_des_abbruchanteils_auf_der_messerschneide():
    schlecht = []
    for p in C.P_WERTE:
        for t in C.TIPPS_SPAERLICH:
            for z in E.tipp_zeilen(10, p, "spaerlich", [t]):
                if z["urteil"] and z["urteil"] != "bremst" and E.ABBRUCH_MEHR - 1 <= z["mehr"] <= E.ABBRUCH_MEHR + 1:
                    schlecht.append((p, t, z["mehr"]))
        med, abb = E.karte_matrix(p)
        ref = abb[0, C.C_WERTE.index(0.0)]
        for i in range(abb.shape[0]):
            for j in range(abb.shape[1]):
                if E.faktor(med[i, j], med[0, C.C_WERTE.index(0.0)]) < 2.2 and E.ABBRUCH_MEHR - 1 <= abb[i, j] - ref <= E.ABBRUCH_MEHR + 1:
                    schlecht.append((p, i, j, int(abb[i, j] - ref)))
    assert not schlecht, schlecht


def test_echte_zeilen_mit_vielen_abbruechen_stehen_nie_als_unauffaellig():
    for p in C.P_WERTE:
        for z in E.tipp_zeilen(10, p, "spaerlich", C.TIPPS_SPAERLICH[1:]):
            if z["mehr"] >= E.ABBRUCH_MEHR:
                assert z["urteil"] in ("bremst", "schwanz"), (p, z["tipp"])
    for p in C.P_WERTE:
        w = W.neue_welt(C.KARTE_N, seed=9100, p=p)
        from sha_potenziale import SPAERLICH, phi_manhattan
        for k in C.K_WERTE:
            for c in C.C_WERTE:
                art, _ = E.verdikt_karte(w, SPAERLICH, phi_manhattan(w, k, c), p, k, c)
                st, ref = E.statistik(E.karte_zelle(p, k, c)), E.statistik(E.karte_zelle(p, 0.0, 0.0))
                if st["abbrueche"] - ref["abbrueche"] >= E.ABBRUCH_MEHR:
                    assert art == "warning", (p, k, c)
