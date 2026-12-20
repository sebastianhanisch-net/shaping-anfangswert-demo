"""Plotly-Abbildungen der Demo (alle Achsen fest, damit Touch-Scrollen nicht am Diagramm hängt)."""

import numpy as np
import plotly.graph_objects as go

import sha_constants as C

REGAL_FARBE = "#9a9a9a"


def _fest(fig, **layout):
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", yanchor="top", y=-0.2, x=0), **layout)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def felder_matrix(w, werte) -> np.ndarray:
    """Werte je Zustand auf das Raster legen; Regale bleiben NaN."""
    z = np.full((w.zeilen, w.spalten), np.nan)
    for i, (r, c) in enumerate(w.zellen):
        z[r, c] = werte[i]
    return z


def build_felder(w, werte, titel: str, zmin: float | None = None, zmax: float | None = None, beschriftung: bool = True) -> go.Figure:
    """Wert je Feld des Labyrinths; Regale grau, Start (S) und Ziel (Z) markiert."""
    z = felder_matrix(w, werte)
    zmin = float(np.nanmin(z)) if zmin is None else zmin
    zmax = float(np.nanmax(z)) if zmax is None else zmax
    if zmax <= zmin:
        zmax = zmin + 1.0
    fig = go.Figure(go.Heatmap(z=z, zmin=zmin, zmax=zmax, colorscale="Viridis", showscale=False, xgap=1, ygap=1,
                               texttemplate="%{z:.0f}" if beschriftung else None, textfont=dict(size=10), hovertemplate="Zeile %{y}, Spalte %{x}: %{z:.3f}<extra></extra>"))
    sr, sc = w.zellen[w.start]
    zr, zc = w.zellen[w.ziel]
    fig.add_annotation(x=sc, y=sr, text="<b>S</b>", showarrow=False, font=dict(color="#ffffff", size=15), yshift=-11 if beschriftung else 0)
    fig.add_annotation(x=zc, y=zr, text="<b>Z</b>", showarrow=False, font=dict(color="#ffffff", size=15), yshift=-11 if beschriftung else 0)
    fig.update_yaxes(autorange="reversed", showticklabels=False, showgrid=False, scaleanchor="x", constrain="domain")
    fig.update_xaxes(showticklabels=False, showgrid=False, constrain="domain")
    fig.update_layout(title=dict(text=titel, font=dict(size=14)), plot_bgcolor=REGAL_FARBE)
    return _fest(fig, height=330)


def build_guete(kurven: dict, obergrenze: int, ziel: float = C.MESS_ANTEIL) -> go.Figure:
    """Güte der gierigen Politik (Anteil von V*(Start), exakt gerechnet) gegen die Episoden, ein Lauf je Tipp. Waagrechte Linie: die Messlatte 95 %.
    Logarithmische Episodenachse; die Episode 0 steht bei 0,5."""
    fig = go.Figure()
    for tipp, k in kurven.items():
        x = np.maximum(np.asarray(k["pruef"], float), 0.5)
        y = np.asarray(k["guete"], float)
        name = C.TIPP_KURZ[tipp]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, line=dict(color=C.FARBEN[tipp], width=2.2, shape="hv"),
                                 customdata=np.asarray(k["pruef"]), hovertemplate=name + ": Episode %{customdata}, Güte %{y:.3f}<extra></extra>"))
        ende = max(float(k["pruef"][-1]), 0.5)
        fig.add_trace(go.Scatter(x=[ende], y=[y[-1]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(color=C.FARBEN[tipp], size=11, symbol="circle" if not k["zensiert"] else "x", line=dict(color="#222222", width=1))))
    fig.add_hline(y=ziel, line=dict(color="#222222", dash="dash", width=1), annotation_text="Messlatte 95 %", annotation_position="bottom right")
    ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000) if t <= obergrenze]
    fig.update_xaxes(title_text="Episoden (logarithmisch)", type="log", range=[np.log10(0.4), np.log10(obergrenze * 1.15)], tickvals=ticks, ticktext=[str(t) for t in ticks])
    fig.update_yaxes(title_text="Güte der gierigen Politik", range=[-0.03, 1.06])
    return _fest(fig, height=380)


def build_balken(zeilen: list, median_ohne: float | None) -> go.Figure:
    """Median der Episoden bis Zielgüte je Tipp (vorgerechnet, 100 Läufe), logarithmisch; daneben die Zahl der Abbrüche."""
    fig = go.Figure()
    zeilen = [z for z in zeilen if z["stat"] is not None]
    for z in reversed(zeilen):
        st = z["stat"]
        text = f"{'≥ ' if st['untere_schranke'] else ''}{st['median']:g} ({st['abbrueche']} Abbr.)"
        fig.add_trace(go.Bar(y=[C.TIPP_KURZ[z["tipp"]]], x=[st["median"]], orientation="h", marker=dict(color=C.FARBEN[z["tipp"]]), text=[text], textposition="outside",
                             cliponaxis=False, showlegend=False, hovertemplate=C.TIPP_KURZ[z["tipp"]] + ": Median %{x} Episoden<extra></extra>"))
    if median_ohne:
        fig.add_vline(x=median_ohne, line=dict(color="#222222", dash="dash", width=1), annotation_text="ohne Tipp", annotation_position="top")
    fig.update_xaxes(title_text="Median der Episoden bis Zielgüte (logarithmisch)", type="log", range=[0, 5.2])
    fig.update_layout(bargap=0.3)
    return _fest(fig, height=max(200, 70 + 55 * len(zeilen)))


def build_karte(med: np.ndarray, abb: np.ndarray, auswahl: tuple, naiv: tuple = (0.0, 1.0)) -> go.Figure:
    """Karte Höhe c (waagrecht) x Gefälle k (senkrecht): Median der Episoden (vorgerechnet); Farbe logarithmisch, Text: Median und Zahl der Abbrüche (von 100).
    `auswahl` und `naiv` sind (c, k)."""
    xs = [f"{c:g}" for c in C.C_WERTE]
    ys = [f"{k:g}" for k in C.K_WERTE]
    text = [[f"{med[i, j]:g}<br>({abb[i, j]})" for j in range(len(xs))] for i in range(len(ys))]
    fig = go.Figure(go.Heatmap(z=np.log10(med), x=xs, y=ys, colorscale="RdYlGn_r", showscale=False, text=text, texttemplate="%{text}", textfont=dict(size=11), xgap=2, ygap=2,
                               hovertemplate="Höhe %{x}, Gefälle %{y}<extra></extra>"))
    for (c, k), name, symbol, farbe in ((naiv, "naiver Tipp", "square-open", "#000000"), (auswahl, "gewählt", "diamond-open", "#0072b2")):
        if c in C.C_WERTE and k in C.K_WERTE:
            fig.add_trace(go.Scatter(x=[f"{c:g}"], y=[f"{k:g}"], mode="markers", name=name, marker=dict(symbol=symbol, size=44 if name == "gewählt" else 54, color=farbe, line=dict(width=3, color=farbe))))
    fig.update_xaxes(title_text="Höhe c des Tipps (Tipp = c − k · Abstand)", type="category", side="bottom")
    fig.update_yaxes(title_text="Gefälle k", type="category")
    return _fest(fig, height=360)


def build_sackgasse(verlauf: list, phi_sackgasse: float, fixpunkt: float) -> go.Figure:
    """Wert des Stoßes gegen das Regal (Q) nach 0 bis n Stößen; waagrecht der Wert des Unbekannten (der Tipp in der Sackgasse) und der Wert des Stehenbleibens."""
    x = list(range(len(verlauf)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=verlauf, mode="lines+markers", name="Wert des Stoßes", line=dict(color="#d55e00", width=2.2)))
    fig.add_trace(go.Scatter(x=[0, x[-1]], y=[phi_sackgasse, phi_sackgasse], mode="lines", name="Wert des Unbekannten (Tipp in der Sackgasse)", line=dict(color="#0072b2", dash="dash")))
    fig.add_trace(go.Scatter(x=[0, x[-1]], y=[fixpunkt, fixpunkt], mode="lines", name="Wert des Stehenbleibens", line=dict(color="#555555", dash="dot")))
    fig.update_xaxes(title_text="Zahl der Stöße gegen das Regal", dtick=max(1, len(x) // 10))
    fig.update_yaxes(title_text="Wert in der Tabelle")
    return _fest(fig, height=320)
