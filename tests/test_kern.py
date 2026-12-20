"""Die vier Kern-Dateien (sha_rng, sha_welt, sha_loeser, sha_lerner) sind wortgleiche Kopien des gemeinsamen Kerns der Reihe (nur die Präfixe der Modulnamen sind ersetzt).
Geprüft über die Prüfsumme des Textes (Zeilenenden vereinheitlicht, Modulnamen zurückersetzt); dazu die Zahlen der früheren Messreihe als Gegenprobe der Zufallsquelle."""

import hashlib
from pathlib import Path

import pytest

import sha_potenziale as X
import sha_welt as W

WURZEL = Path(__file__).resolve().parent.parent
SOLL = {
    "rng": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186",
    "welt": "420e5d031891e0c5cdf60fe2a36ae0497cc3e79c62c54ea7a700675324b72915",
    "loeser": "c457b197468502a6f7df51e4fb7dd60a56e03e680c11ccb1cdc7f5927e20c696",
    "lerner": "34bf57d265e5d22ee68465d2dd422140434e79899a56bf01892d5637a3cf4bbb",
}


@pytest.mark.parametrize("name", list(SOLL))
def test_kern_datei_ist_unveraenderte_kopie(name):
    text = (WURZEL / f"sha_{name}.py").read_text(encoding="utf-8")
    for n in SOLL:
        text = text.replace(f"sha_{n}", f"rw_{n}")
    text = text.replace("\r\n", "\n")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SOLL[name]


def test_zufallsquelle_reproduziert_die_messreihe_des_kerns():
    # Labyrinthe 9600 bis 9604 (6 × 6, Rutschen 0,1), Zufalls-Seed 5, Obergrenze 3000: Episoden bis fertig ohne Tipp, mit −Abstand, mit V*
    ws = [W.neue_welt(6, seed=9600 + j, p=0.1) for j in range(5)]
    for tipp, soll in [("ohne", [40, 110, 27, 48, 28]), ("manhattan", [55, 43, 39, 42, 2075]), ("vstar", [7, 5, 2, 1, 7])]:
        f = X.tipp_funktion(tipp)
        from sha_lerner import lerne
        from sha_potenziale import SPAERLICH
        bels = SPAERLICH if f is None else [SPAERLICH.mit(phi=f(w)) for w in ws]
        r = lerne(ws, bels, seed=5, max_episoden=3000)
        assert [int(e) for e in r["episoden"]] == soll, tipp
