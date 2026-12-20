"""Lernkurve EINES Laufs (Güte der gierigen Politik gegen die Episoden) mit den Würfen des Kerns.

`kurve` ist eine Kopie der Schleife aus `sha_lerner.lerne` für genau einen Lauf (Nummer `lauf`), mit dem Unterschied, dass bei jedem Prüfschritt die Güte
G = V_pi(Start) / V*(Start) unter der Messbelohnung (exakt, gierige Politik mit der festen Priorität des Kerns) aufgezeichnet wird. Für denselben Seed, dieselbe
Lauf-Nummer und dieselbe Welt gibt `kurve(...)['episoden']` dieselbe Zahl wie `sha_lerner.lerne(...)['episoden'][0]`, und `Q` ist bitgleich (Test)."""

from typing import Optional

import numpy as np

import sha_lerner as Lr
import sha_loeser as L
import sha_rng as rng
from sha_welt import rutsch_richtung

TIE = Lr.TIE


def kurve(welt, bel, seed: int = 0, lauf: int = 0, alpha: float = 0.5, eps: float = 0.1, q0=0.0, episodenlaenge: Optional[int] = None, max_episoden: int = 2000,
          anteil: float = 0.95, mess=Lr.MESS_STANDARD, nach_ziel_weiter: bool = False) -> dict:
    """Rückgabe: dict mit episoden (erste Episode, in der G >= anteil; max_episoden bei Abbruch), zensiert, pruef (Episodennummern der Prüfungen),
    guete (G dort), Q (S, 4), schritte, vstar (V*(Start) der Messbelohnung)."""
    st = Lr.Stapel([welt], bel, mess)
    S = welt.n
    bel0 = bel if not isinstance(bel, (list, tuple)) else bel[0]
    gamma = bel0.gamma
    Tep = welt.standard_horizont if episodenlaenge is None else int(episodenlaenge)
    lid = np.uint64(lauf)
    Q = np.full((S, 4), float(q0)) if not callable(q0) else np.repeat(np.asarray(q0(welt, bel0), float)[:, None], 4, axis=1)
    prio = rng.uniform(seed, rng.STROM_PRIORITAET, lid, np.arange(S * 4)).reshape(S, 4)
    vstar = float(L.politik_iteration(welt, mess).V[welt.start])
    ziel_wert = anteil * vstar - 1e-12
    tau = np.arange(Tep)
    pruef, guete = [], []
    schritte = 0

    def pruefen():
        pi = Lr.gierige_politik(Q, prio)
        v = L.bewerte(welt, mess, pi)[welt.start]
        return pi, float(v)

    pi, v = pruefen()
    pruef.append(0)
    guete.append(v / vstar)
    first = 0 if v >= ziel_wert else -1
    ep = 0
    while ep < max_episoden and (first < 0 or nach_ziel_weiter):
        zaehler = np.uint64(ep) * np.uint64(Tep) + tau.astype(np.uint64)
        u_eps = rng.uniform(seed, rng.STROM_ERKUNDEN, lid, zaehler)
        a_rnd = rng.ganzzahl(seed, rng.STROM_ZUFALLSAKTION, lid, zaehler, 4)
        u_rut = rng.uniform(seed, rng.STROM_RUTSCHEN, lid, zaehler)
        z4 = zaehler[:, None] * np.uint64(4) + np.arange(4, dtype=np.uint64)[None, :]
        u_tie = rng.uniform(seed, rng.STROM_TIEBREAK, lid, z4)
        s = int(welt.start)
        for t in range(Tep):
            q = Q[s]
            gr = int(np.where(q >= q.max() - TIE, u_tie[t], -1.0).argmax())
            a = int(a_rnd[t]) if u_eps[t] < eps else gr
            d = int(rutsch_richtung(np.array(a), u_rut[t], welt.p, welt.rutschen))
            s2 = int(st.bew[0, s, d])
            r = st.Rsd[0, s, d]
            term = bool(st.end[0, s2])
            tgt = r + gamma * (0.0 if term else Q[s2].max())
            Q[s, a] += alpha * (tgt - Q[s, a])
            schritte += 1
            s = s2
            if term:
                break
        ep += 1
        if Lr._pruefschritt(ep):
            pi, v = pruefen()
            pruef.append(ep)
            guete.append(v / vstar)
            if first < 0 and v >= ziel_wert:
                first = ep
    zens = first < 0
    return dict(episoden=(max_episoden if zens else first), zensiert=zens, pruef=np.array(pruef), guete=np.array(guete), Q=Q, schritte=schritte, vstar=vstar)
