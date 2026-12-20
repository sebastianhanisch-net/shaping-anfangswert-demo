"""Tipps (Potenziale Φ), Wert des Stehenbleibens, Gleichschritt zweier Lerner und Messung „Episoden bis Zielgüte“ für die Demo „Shaping, das hilft (oder nicht)“.

Aufbauend auf dem Kern (sha_rng, sha_welt, sha_loeser, sha_lerner; wortgleiche Kopie des Reward-Design-Kerns). Hier steht nur, was die Demo zusätzlich braucht:

  * Potenziale Φ je Welt. Immer Φ(Ziel) = 0 (Voraussetzung der Äquivalenz Q' = Q - Φ; sonst wirkt ein Abzug beim Betreten des Ziels).
  * `wert_stehenbleiben`: r_Schritt / (1 - γ), der Wert eines Roboters, der dauernd gegen ein Regal läuft (spärlich 0, dicht -100).
  * `stoss_zusatz`: der Zusatz γΦ(s) - Φ(s) beim Stoß gegen Regal oder Rand.
  * `gleichschritt`: Lerner A (Tipp als Zusatzbelohnung, Q₀ = 0) und Lerner B (ohne Zusatz, Q₀(s, a) = Φ(s)) mit DEMSELBEN Zufallsstrom im Gleichschritt.
  * `messe`, `zusammen`, `welten20`: Episoden bis Zielgüte über 20 Labyrinthe x 5 Wiederholungen."""

import numpy as np

import sha_lerner as Lr
import sha_loeser as L
import sha_rng as rng
import sha_welt as W

SPAERLICH = W.Belohnung(schritt=0.0, ziel=10.0)
DICHT = W.Belohnung(schritt=-1.0, ziel=10.0)
TIE = Lr.TIE
STROM_TIPP_ZUFALL = rng.STROM_DATEN      # eigener Strom für das Zufalls-Potenzial (nicht der Strom des Lerners)


# ---------------------------------------------------------------------------------------------------------------- Potenziale
def _ziel0(w, phi):
    phi = np.array(phi, dtype=float)
    phi[w.ziel] = 0.0
    return phi


def vstar(w, bel=SPAERLICH):
    """V* der Aufgabe (Politik-Iteration), im Ziel 0."""
    return _ziel0(w, L.politik_iteration(w, bel).V)


def phi_null(w):
    return np.zeros(w.n)


def phi_manhattan(w, k=1.0, c=0.0):
    """c - k·Manhattan (Ziel: 0). k = 1, c = 0: das naive „Abstand zum Ziel als Minus“."""
    return _ziel0(w, c - k * w.manhattan)


def phi_entfernung(w):
    """Minus die Zahl der Schritte des kürzesten Weges zum Ziel (Regale berücksichtigt)."""
    return _ziel0(w, -w.entfernung.astype(float))


def phi_frei(w, gamma=0.99, ziel=10.0, schritt=0.0):
    """Wert der Aufgabe im LEEREN Raster (ohne Regale) für Manhattan-Abstand m: r·(1 - γ^(m-1))/(1 - γ) + (r + ziel)·γ^(m-1).
    Spärlich (r = 0): ziel·γ^(m-1). Regale machen Wege nur länger, also liegt V* darunter oder gleich."""
    m = np.maximum(w.manhattan - 1, 0)
    g = gamma ** m
    return _ziel0(w, schritt * (1.0 - g) / (1.0 - gamma) + (schritt + ziel) * g)


def phi_skaliert(w, hoehe=10.0):
    """Manhattan linear auf den Wertebereich 0..hoehe skaliert: Φ = hoehe·(1 - m/m_max)."""
    return _ziel0(w, hoehe * (1.0 - w.manhattan / w.manhattan.max()))


def phi_vstar(w, faktor=1.0, bel=SPAERLICH):
    return _ziel0(w, faktor * vstar(w, bel))


def phi_zufall(w, seed=0, spanne=50.0):
    """Zufälliges Potenzial U(-spanne, spanne): eigener Strom STROM_TIPP_ZUFALL, nicht der des Lerners."""
    u = rng.uniform(seed, STROM_TIPP_ZUFALL, w.seed, np.arange(w.n))
    return _ziel0(w, (2 * u - 1) * spanne)


def c_optimistisch(w, k=1.0, bel=SPAERLICH):
    """Kleinstes c, bei dem Φ = c - k·m überall (außer Ziel) mindestens V* der Aufgabe ist: max_s (V*(s) + k·m(s))."""
    v = L.politik_iteration(w, bel).V
    nz = np.arange(w.n) != w.ziel
    return float(np.max(v[nz] + k * w.manhattan[nz]))


def anteil_ueber(w, phi, bel=SPAERLICH, tol=1e-9):
    """Anteil der Zustände (ohne Ziel) mit Φ(s) >= V*(s)."""
    v = L.politik_iteration(w, bel).V
    nz = np.arange(w.n) != w.ziel
    return float(np.mean(phi[nz] >= v[nz] - tol))


def wert_stehenbleiben(bel):
    """Wert eines Roboters, der dauernd gegen ein Regal läuft: r_Schritt / (1 - γ) (spärlich 0, dicht -100 bei γ = 0,99)."""
    return float(bel.schritt) / (1.0 - bel.gamma)


def anteil_unter_stehenbleiben(w, phi, bel, tol=1e-9):
    """Anteil der Zustände (ohne Ziel), in denen Φ(s) unter dem Wert des Stehenbleibens liegt (dort wird ein Stoß „bezahlt“)."""
    nz = np.arange(w.n) != w.ziel
    return float(np.mean(phi[nz] < wert_stehenbleiben(bel) - tol))


def stoss_zusatz(w, phi, gamma=0.99):
    """Zusatz γΦ(s) - Φ(s) beim Stoß je Zustand (aus der Belohnungstabelle des Kerns gelesen: Zustand s, Richtung gegen Regal oder Rand)."""
    bel = W.Belohnung(schritt=0.0, ziel=0.0, gamma=gamma, phi=phi)
    R = bel.tabelle(w)
    stoss = (w.bewegung == np.arange(w.n)[:, None]) & ~w.endzustand[:, None]
    out = np.full(w.n, np.nan)
    for s in range(w.n):
        if stoss[s].any():
            out[s] = R[s, np.flatnonzero(stoss[s])[0]]
    return out


def verlust_unter_wahrer_belohnung(w, bel_wahr, phi):
    """V*(Start) der wahren Belohnung minus Wert der unter der Tipp-Belohnung optimalen Politik (gemessen unter der wahren Belohnung); 0 heißt: gleich gut."""
    opt = L.politik_iteration(w, bel_wahr)
    mit = L.politik_iteration(w, bel_wahr.mit(phi=phi))
    wert = L.bewerte(w, bel_wahr, mit.pi)
    return float(opt.V[w.start] - wert[w.start])


# ---------------------------------------------------------------------------------------------------------------- Messung
def welten20(n, p, anzahl=20, seed0=None, **kw):
    """20 Labyrinthe (Zufalls-Seeds 9000 + 100 N + j) der Größe n mit Rutschen p."""
    seed0 = 9000 + 100 * n if seed0 is None else seed0
    return [W.neue_welt(n, seed=seed0 + j, p=p, **kw) for j in range(anzahl)]


def messe(ws20, phi_fn, seed, bel=SPAERLICH, q0=0.0, cap=20000, wdh=5, lauf_ids=None, protokoll=None, episodenlaenge=None):
    """Episoden bis Zielgüte (95 % der Messbelohnung) für Φ = phi_fn(welt) in der Belohnung (Shaping), Q0 = q0. Läufe: Labyrinth j, Wiederholung r ->
    Lauf-Nummer r·20 + j. Rückgabe wie Lr.lerne."""
    ws = ws20 * wdh
    if phi_fn is None:
        bels = bel
    else:
        cache = {id(w): bel.mit(phi=phi_fn(w)) for w in ws20}
        bels = [cache[id(w)] for w in ws]
    if lauf_ids is not None:
        sel = list(lauf_ids)
        ws = [ws[j] for j in sel]
        bels = bels if isinstance(bels, W.Belohnung) else [bels[j] for j in sel]
    return Lr.lerne(ws, bels, seed=seed, lauf_ids=lauf_ids, q0=q0, max_episoden=cap, protokoll=protokoll, episodenlaenge=episodenlaenge)


def zusammen(r):
    """Median, Zahl der Abbrüche, p10, p90 und Mittel ohne Abbrüche. Median exakt, solange weniger als die Hälfte der Läufe abbricht, sonst untere Schranke."""
    e = np.asarray(r["episoden"], float)
    z = np.asarray(r["zensiert"], bool)
    return dict(median=float(np.median(e)), abbrueche=int(z.sum()), n=int(len(e)), p10=float(np.percentile(e, 10)), p90=float(np.percentile(e, 90)),
                mittel_ohne_abbruch=float(e[~z].mean()) if (~z).any() else float("nan"))


# ---------------------------------------------------------------------------------------------------------------- Gleichschritt
def gleichschritt(welten, phi_fn, seed=0, alpha=0.5, eps=0.1, episoden=200, bel=SPAERLICH, lauf_ids=None, episodenlaenge=None, tie=None):
    """Lerner A (Shaping in der Belohnung, Q0 = 0) und Lerner B (ohne Shaping, Q0(s, a) = Φ(s)) im Gleichschritt mit demselben Zufallsstrom.

    Jeder Lerner führt seinen EIGENEN Zustand (läuft also bei abweichender Aktion auseinander). Verglichen wird nach jedem Schritt der geänderte Eintrag
    (|Q_A - (Q_B - Φ)|) und nach jeder Episode die ganze Tabelle, solange die beiden Läufe noch nicht auseinandergelaufen sind.
    Rückgabe: dict mit max_abw_schritt, max_abw_tabelle (je Episode), schritte_verglichen, divergiert (N,), div_episode, div_schritt, div_luecke (Abstand zwischen
    bestem und zweitbestem Q' im Zustand der Abweichung), Q_A (N, Smax, 4), Q_B, PHI (N, Smax)."""
    ws = list(welten)
    TIE_ = TIE if tie is None else float(tie)
    N = len(ws)
    phis = [phi_fn(w) for w in ws]
    bel_sh = [bel.mit(phi=ph) for ph in phis]
    stA = Lr.Stapel(ws, bel_sh, Lr.MESS_STANDARD)
    stB = Lr.Stapel(ws, bel, Lr.MESS_STANDARD)
    Smax = stA.Smax
    PHI = np.zeros((N, Smax))
    for i, ph in enumerate(phis):
        PHI[i, :ws[i].n] = ph
    QA = np.zeros((N, Smax, 4))
    QB = np.repeat(PHI[:, :, None], 4, axis=2)
    gamma = bel.gamma
    lauf_ids = np.arange(N, dtype=np.uint64) if lauf_ids is None else np.asarray(lauf_ids, dtype=np.uint64)
    Tep = np.array([w.standard_horizont for w in ws]) if episodenlaenge is None else np.full(N, int(episodenlaenge))
    Tmax = int(Tep.max())
    tau = np.arange(Tmax)
    div = np.zeros(N, dtype=bool)
    div_ep = np.full(N, -1)
    div_t = np.full(N, -1)
    div_gap = np.full(N, np.nan)
    max_schritt = 0.0
    max_tab = np.zeros(episoden)
    verglichen = 0
    ar = np.arange(N)
    for ep in range(episoden):
        lid = lauf_ids[:, None]
        zaehler = np.uint64(ep) * np.uint64(Tmax) + tau[None, :].astype(np.uint64)
        u_eps = rng.uniform(seed, rng.STROM_ERKUNDEN, lid, zaehler)
        a_rnd = rng.ganzzahl(seed, rng.STROM_ZUFALLSAKTION, lid, zaehler, 4)
        u_rut = rng.uniform(seed, rng.STROM_RUTSCHEN, lid, zaehler)
        z4 = zaehler[..., None] * np.uint64(4) + np.arange(4, dtype=np.uint64)[None, None, :]
        u_tie = rng.uniform(seed, rng.STROM_TIEBREAK, lid[..., None], z4)
        sA = stA.start.copy()
        sB = stB.start.copy()
        aliveA = np.ones(N, dtype=bool)
        aliveB = np.ones(N, dtype=bool)
        for t in range(Tmax):
            aliveA &= t < Tep
            aliveB &= t < Tep
            if not (aliveA.any() or aliveB.any()):
                break
            res = []
            for (st, Q, s, alive) in ((stA, QA, sA, aliveA), (stB, QB, sB, aliveB)):
                q = Q[ar, s]
                gr = np.where(q >= q.max(axis=1, keepdims=True) - TIE_, u_tie[:, t, :], -1.0).argmax(axis=1)
                a = np.where(u_eps[:, t] < eps, a_rnd[:, t], gr)
                d = W.rutsch_richtung(a, u_rut[:, t], st.p, st.art)
                s2 = st.bew[ar, s, d]
                r = st.Rsd[ar, s, d]
                term = st.end[ar, s2]
                tgt = r + gamma * Q[ar, s2].max(axis=1) * (~term)
                old = Q[ar, s, a]
                upd = alive
                Q[ar[upd], s[upd], a[upd]] = (old + alpha * (tgt - old))[upd]
                res.append((a, s.copy(), s2, term, q))
            (aA, sA0, sA2, tA, qA), (aB, sB0, sB2, tB, qB) = res
            # Abweichung der gewählten Aktion/Zustände (nur wo beide leben und noch nicht auseinandergelaufen)
            beide = aliveA & aliveB & ~div
            neu = beide & ((aA != aB) | (sA0 != sB0))
            if neu.any():
                for i in np.flatnonzero(neu):
                    div[i] = True
                    div_ep[i] = ep
                    div_t[i] = t
                    srt = np.sort(qA[i])[::-1]
                    div_gap[i] = float(srt[0] - srt[1])
            ok = beide & ~neu
            if ok.any():
                i = np.flatnonzero(ok)
                dev = np.abs(QA[i, sA0[i], aA[i]] - (QB[i, sB0[i], aB[i]] - PHI[i, sB0[i]]))
                max_schritt = max(max_schritt, float(dev.max()))
                verglichen += len(i)
            aliveA = aliveA & ~tA
            aliveB = aliveB & ~tB
            sA, sB = sA2, sB2
        ok = ~div
        if ok.any():
            max_tab[ep] = float(np.abs(QA[ok] - (QB[ok] - PHI[ok][:, :, None])).max())
    return dict(max_abw_schritt=max_schritt, max_abw_tabelle=max_tab, schritte_verglichen=verglichen, divergiert=div, div_episode=div_ep, div_schritt=div_t,
                div_luecke=div_gap, Q_A=QA, Q_B=QB, PHI=PHI)


# ---------------------------------------------------------------------------------------------------------------- Tipps nach Schlüssel
def _manhattan(k, c):
    return lambda w, bel: phi_manhattan(w, k, c)


TIPP_FUNKTIONEN = {
    "ohne": None,
    "manhattan": _manhattan(1.0, 0.0),
    "weg": lambda w, bel: phi_entfernung(w),
    "naehe": lambda w, bel: phi_manhattan(w, 1.0, float(w.manhattan.max())),
    "plus10": _manhattan(1.0, 10.0),
    "plus9": _manhattan(1.0, 9.0),
    "skaliert": lambda w, bel: phi_skaliert(w, 10.0),
    "flach": _manhattan(0.25, 5.0),
    "halb": lambda w, bel: phi_vstar(w, 0.5, bel),
    "vstar": lambda w, bel: phi_vstar(w, 1.0, bel),
    "frei": lambda w, bel: phi_frei(w, bel.gamma, bel.ziel, bel.schritt),
    "konst10": _manhattan(0.0, 10.0),
    "optimistisch": lambda w, bel: phi_manhattan(w, 1.0, c_optimistisch(w, 1.0, bel)),
    "zwei": lambda w, bel: phi_vstar(w, 2.0, bel),
}


def tipp_phi(schluessel, w, bel=SPAERLICH):
    """Potenzial des Tipps `schluessel` in der Welt w (None für „ohne Tipp“). Im Ziel immer 0."""
    f = TIPP_FUNKTIONEN[schluessel]
    return None if f is None else f(w, bel)


def tipp_funktion(schluessel, bel=SPAERLICH):
    """Funktion welt -> Potenzial (oder None) für `messe`."""
    f = TIPP_FUNKTIONEN[schluessel]
    return None if f is None else (lambda w, f=f: f(w, bel))
