"""Tabellarisches Q-Learning für den Reward-Design-Kern, vektorisiert über viele unabhängige Läufe (Labyrinth x Wiederholung) im Gleichschritt.

Jeder Lauf hat seine Welt, seine Q-Tabelle und seine Zufallswürfe aus dem zählerbasierten SplitMix64 (sha_rng): die Würfe eines Laufs hängen nur von
(Zufalls-Seed, Strom, Lauf-Nummer, Zähler) ab, nicht von den anderen Läufen im Stapel. Ein Lauf mit Nummer j gibt allein oder im Stapel dasselbe Ergebnis.

Verfahren: ε-gieriges Q-Learning, Schrittweite alpha (konstant), Abzinsung gamma = bel.gamma, Anfangswert q0 (Zahl, oder Funktion (welt, bel) -> (S,) oder
(S, 4)). Episoden beginnen am Start, enden im Endzustand oder nach `episodenlaenge` Schritten (der Abbruch zählt nicht als Endzustand: es wird weiter
aufgezinst). Gierige Wahl im Training: zufälliger Tie-Break (Gleichstand = Q >= Maximum - 1e-9) aus eigenem Strom; ε-Münze, Zufallsaktion und Rutschen haben je
einen eigenen Strom.

Maß „Episoden bis zur Zielgüte“: gierige Politik (fester Tie-Break je Lauf: Priorität je (Zustand, Aktion) aus eigenem Strom) mit exakt ausgewerteter Güte
V_pi(Start) >= anteil * V*(Start) unter der MESSBELOHNUNG (Standard: nur Ziel +10, gamma 0,99, Schritt 0), V* aus Politik-Iteration. Nach jeder Episode bis 100,
danach alle 5 bis 1000, alle 25 bis 10000, alle 100 darüber (die Auflösung wächst mit der Größenordnung). Obergrenze `max_episoden`: wer sie erreicht, ist
„zensiert“ und bekommt den Wert max_episoden (untere Schranke); die Abbrüche werden gezählt."""

from typing import Callable, Optional, Sequence

import numpy as np

import sha_rng as rng
from sha_loeser import TOL, politik_iteration
from sha_welt import Belohnung, Welt, rutsch_richtung

TIE = 1e-9
MESS_STANDARD = Belohnung(schritt=0.0, ziel=10.0, gamma=0.99)


def _pruefschritt(ep: int) -> bool:
    if ep < 100:
        return True
    if ep <= 1000:
        return ep % 5 == 0
    if ep <= 10000:
        return ep % 25 == 0
    return ep % 100 == 0


class Stapel:
    """Gepolsterte Tabellen für viele Läufe: bewegung (N, Smax, 4), Belohnung (N, Smax, 4) je tatsächlicher Richtung, P (N, Smax, 4, Smax), Endzustände."""

    def __init__(self, welten: Sequence[Welt], bel, mess: Belohnung):
        self.welten = list(welten)
        bels = [bel] * len(self.welten) if isinstance(bel, Belohnung) else list(bel)
        if len(bels) != len(self.welten) or len({b.gamma for b in bels}) != 1:
            raise ValueError("Belohnung je Lauf: gleiche Anzahl wie Welten und gleiches gamma")
        N = len(self.welten)
        Smax = max(w.n for w in self.welten)
        self.N, self.Smax = N, Smax
        art = {w.rutschen for w in self.welten}
        if len(art) != 1:
            raise ValueError("Alle Läufe eines Stapels brauchen dieselbe Rutschregel")
        self.art = art.pop()
        self.bew = np.zeros((N, Smax, 4), dtype=np.int64)
        self.Rsd = np.zeros((N, Smax, 4))
        self.Rmess = np.zeros((N, Smax, 4))
        self.P = np.zeros((N, Smax, 4, Smax))
        self.end = np.ones((N, Smax), dtype=bool)
        self.start = np.zeros(N, dtype=np.int64)
        self.p = np.zeros(N)
        cache = {}
        for i, w in enumerate(self.welten):
            key = (id(w), id(bels[i]))
            if key not in cache:
                S = w.n
                bew = np.tile(np.arange(Smax)[:, None], (1, 4))
                bew[:S] = w.bewegung
                R = np.zeros((Smax, 4))
                R[:S] = bels[i].tabelle(w)
                Rm = np.zeros((Smax, 4))
                Rm[:S] = mess.tabelle(w)
                Pp = np.zeros((Smax, 4, Smax))
                Pp[:S, :, :S] = w.P
                for s in range(S, Smax):
                    Pp[s, :, s] = 1.0
                end = np.ones(Smax, dtype=bool)
                end[:S] = w.endzustand
                cache[key] = (bew, R, Rm, Pp, end)
            bew, R, Rm, Pp, end = cache[key]
            self.bew[i], self.Rsd[i], self.Rmess[i], self.P[i], self.end[i] = bew, R, Rm, Pp, end
            self.start[i] = w.start
            self.p[i] = w.p
        # erwartete Belohnung der Messbelohnung je (s, a)
        self.Wm = [w.W for w in self.welten]
        self.Rmess_a = np.stack([self.Rmess[i] @ self.welten[i].W.T for i in range(N)])


def optimum_wert(welten: Sequence[Welt], mess: Belohnung) -> np.ndarray:
    """V*(Start) je Lauf unter der Messbelohnung (Politik-Iteration, gamma < 1)."""
    cache = {}
    out = []
    for w in welten:
        if id(w) not in cache:
            cache[id(w)] = float(politik_iteration(w, mess).V[w.start])
        out.append(cache[id(w)])
    return np.array(out)


def gierige_politik(Q: np.ndarray, prio: np.ndarray) -> np.ndarray:
    """Fester Tie-Break: unter den Aktionen mit Q >= Maximum - TIE die mit der größten Priorität. Q, prio (..., 4)."""
    mask = Q >= Q.max(axis=-1, keepdims=True) - TIE
    return np.where(mask, prio, -1.0).argmax(axis=-1)


def _wert_start_stapel(st: Stapel, idx: np.ndarray, pi: np.ndarray, gamma_m: float) -> np.ndarray:
    """V_pi(Start) je Lauf in idx unter der Messbelohnung, exakt (gestapeltes lineares System)."""
    n = len(idx)
    ar = np.arange(st.Smax)
    Ppi = st.P[idx[:, None], ar[None, :], pi]            # (n, S, S)
    rpi = st.Rmess_a[idx[:, None], ar[None, :], pi]      # (n, S)
    M = np.eye(st.Smax)[None] - gamma_m * Ppi
    V = np.linalg.solve(M, rpi[..., None])[..., 0]
    return V[np.arange(n), st.start[idx]]


def lerne(welten: Sequence[Welt], bel, seed: int = 0, lauf_ids: Optional[Sequence[int]] = None, alpha: float = 0.5, eps: float = 0.1,
          q0=0.0, episodenlaenge: Optional[int] = None, max_episoden: int = 20000, mess: Belohnung = MESS_STANDARD, anteil: float = 0.95,
          stop: bool = True, protokoll: Optional[Callable] = None) -> dict:
    """Q-Learning für alle Läufe im Gleichschritt. Rückgabe dict: episoden (N,) Episoden bis zur Zielgüte (max_episoden bei Abbruch), zensiert (N,) bool,
    schritte (N,) Umgebungsschritte im Training bis dahin, Q (N, Smax, 4) Tabellen am Ende (bei stop: Stand bei Erreichen der Zielgüte je Lauf wird NICHT
    eingefroren, der Lauf wird aber nicht weiter trainiert), gierig (N, Smax) letzte gierige Politik."""
    st = Stapel(welten, bel, mess)
    N, Smax = st.N, st.Smax
    if lauf_ids is None:
        lauf_ids = np.arange(N)
    lauf_ids = np.asarray(lauf_ids, dtype=np.uint64)
    if len(lauf_ids) != N:
        raise ValueError("lauf_ids braucht einen Eintrag je Welt")
    Tep = np.array([w.standard_horizont for w in welten]) if episodenlaenge is None else np.full(N, int(episodenlaenge))
    Tmax = int(Tep.max())
    bel0 = bel if isinstance(bel, Belohnung) else bel[0]
    gamma = bel0.gamma
    Q = np.zeros((N, Smax, 4))
    for i, w in enumerate(welten):
        if callable(q0):
            v = np.asarray(q0(w, bel[i] if not isinstance(bel, Belohnung) else bel), dtype=float)
            Q[i, :w.n, :] = v[:, None] if v.ndim == 1 else v
        else:
            Q[i, :, :] = float(q0)
    prio = np.stack([rng.uniform(seed, rng.STROM_PRIORITAET, lauf_ids[i], np.arange(Smax * 4)).reshape(Smax, 4) for i in range(N)])
    vstar = optimum_wert(welten, mess)
    ziel_wert = anteil * vstar - 1e-12
    gm = mess.gamma
    done = np.zeros(N, dtype=bool)
    first = np.full(N, -1, dtype=np.int64)
    schritte = np.zeros(N, dtype=np.int64)
    gierig = np.zeros((N, Smax), dtype=np.int64)

    def pruefen(idx):
        pi = gierige_politik(Q[idx], prio[idx])
        gierig[idx] = pi
        v = _wert_start_stapel(st, idx, pi, gm)
        return v >= ziel_wert[idx]

    if stop:
        ok = pruefen(np.arange(N))
        done[ok] = True
        first[ok] = 0
    ep = 0
    tau = np.arange(Tmax)
    while ep < max_episoden and not done.all():
        idx = np.flatnonzero(~done)
        n = len(idx)
        lid = lauf_ids[idx][:, None]
        zaehler = np.uint64(ep) * np.uint64(Tmax) + tau[None, :].astype(np.uint64)           # (1, Tmax)
        u_eps = rng.uniform(seed, rng.STROM_ERKUNDEN, lid, zaehler)                         # (n, Tmax)
        a_rnd = rng.ganzzahl(seed, rng.STROM_ZUFALLSAKTION, lid, zaehler, 4)
        u_rut = rng.uniform(seed, rng.STROM_RUTSCHEN, lid, zaehler)
        z4 = (zaehler[..., None] * np.uint64(4) + np.arange(4, dtype=np.uint64)[None, None, :])  # (1, Tmax, 4)
        u_tie = rng.uniform(seed, rng.STROM_TIEBREAK, lid[..., None], z4)                    # (n, Tmax, 4)
        s = st.start[idx].copy()
        alive = np.ones(n, dtype=bool)
        pp = st.p[idx]
        tep = Tep[idx]
        ar_n = np.arange(n)
        for t in range(Tmax):
            alive &= t < tep
            if not alive.any():
                break
            q = Q[idx, s]
            gr = np.where(q >= q.max(axis=1, keepdims=True) - TIE, u_tie[:, t, :], -1.0).argmax(axis=1)
            a = np.where(u_eps[:, t] < eps, a_rnd[:, t], gr)
            d = rutsch_richtung(a, u_rut[:, t], pp, st.art)
            s2 = st.bew[idx, s, d]
            r = st.Rsd[idx, s, d]
            term = st.end[idx, s2]
            tgt = r + gamma * Q[idx, s2].max(axis=1) * (~term)
            old = Q[idx, s, a]
            upd = alive
            Q[idx[upd], s[upd], a[upd]] = (old + alpha * (tgt - old))[upd]
            schritte[idx[upd]] += 1
            alive = alive & ~term
            s = s2
        ep += 1
        if stop and _pruefschritt(ep):
            ok = pruefen(idx)
            neu = idx[ok]
            done[neu] = True
            first[neu] = ep
        if protokoll is not None and ep % 500 == 0:
            protokoll(ep, int(done.sum()), N)
    zens = ~done
    first[zens] = max_episoden if stop else ep
    if not stop:
        pruefen(np.arange(N))
    return dict(episoden=first, zensiert=zens if stop else np.zeros(N, bool), schritte=schritte, Q=Q, gierig=gierig, vstar=vstar)
