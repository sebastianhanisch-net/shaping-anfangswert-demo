"""Konstanten der Demo „Shaping, das hilft (oder nicht)“: Regler, Tipps, Voreinstellungen, Messraster der vorgerechneten Tabelle."""

# ---------------------------------------------------------------------------------------------------------------- Vehikel (Kernstandards)
GAMMA = 0.99
ALPHA = 0.5
EPS = 0.1
REGAL_ANTEIL = 0.22
ZIEL_BELOHNUNG = 10.0
MESS_ANTEIL = 0.95          # Messlatte: gierige Politik erreicht mindestens 95 % von V*(Start) der Messbelohnung
TOLERANZ = 1e-9             # Gleichstände (Kern)
OBERGRENZE_TABELLE = 20000  # Obergrenze der Episoden in der vorgerechneten Tabelle
OBERGRENZE_KARTE = 3000
TIPP_ZUFALL_SPANNE = 50.0

# ---------------------------------------------------------------------------------------------------------------- Regler
N_MIN, N_MAX, DEFAULT_N = 6, 10, 10
P_WERTE = (0.0, 0.1, 0.2)
DEFAULT_P = 0.0
BELOHNUNGEN = ("spaerlich", "dicht")
BELOHNUNG_NAMEN = {"spaerlich": "spärlich (nur das Ziel zählt: +10)", "dicht": "dicht (−1 je Schritt, Ziel +10)"}
DEFAULT_BELOHNUNG = "spaerlich"
EP_WERTE = (200, 500, 1000, 1500, 2000)
DEFAULT_EP = 1000
SEED_MAX = 99999
DEFAULT_SEED = 9100
MAX_TIPPS = 4
K_WERTE = (0.0, 0.25, 0.5, 1.0, 2.0)
C_WERTE = (-10.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.0)
DEFAULT_K = 1.0
DEFAULT_C = 0.0
GS_EPISODEN_MIN, GS_EPISODEN_MAX, GS_EPISODEN_DEFAULT = 10, 200, 100
SACK_C_MIN, SACK_C_MAX, SACK_C_DEFAULT = -3, 10, 0
SACK_N_MIN, SACK_N_MAX, SACK_N_DEFAULT = 1, 20, 7

# ---------------------------------------------------------------------------------------------------------------- vorgerechnete Tabelle
TABELLE_N = 10                 # Tabelle der Tipps (Abschnitt 2)
TABELLE_N_KLEIN = 8            # zweite Rastergröße der Tipp-Tabelle (nur p = 0)
KARTE_N = 8                    # Karte Höhe x Gefälle (Abschnitt 3)
LAEUFE_JE_ZEILE = 100          # 20 Labyrinthe x 5 Wiederholungen
SCHRITT_WERTE = (0.0, -0.02, -0.05, -0.1, -0.2, -0.5, -1.0)
DICHT_C_WERTE = (-150.0, -100.0, -50.0, 0.0, 9.0, 30.0, 60.0)

# Tipps: Schlüssel -> (Name, Kurzbeschreibung). Die Funktionen stehen in sha_potenziale.TIPP_FUNKTIONEN.
TIPPS = {
    "ohne": ("Kein Tipp", "Der Roboter beginnt mit leerer Tabelle (alle Werte 0)."),
    "manhattan": ("Minus der Abstand", "Je weiter vom Ziel (Abstand in Feldern: Zeilen plus Spalten, Regale nicht beachtet), desto kleiner die Zahl: −Abstand."),
    "weg": ("Minus der Weg", "Wie „Minus der Abstand“, aber mit der wirklichen Zahl der Schritte um die Regale herum."),
    "naehe": ("Nähe", "Größter Abstand im Raster minus Abstand: dieselbe Form wie „Minus der Abstand“, nur um eine Konstante nach oben geschoben (null am weitesten Feld)."),
    "plus10": ("Minus der Abstand plus 10", "Wie „Minus der Abstand“, um 10 nach oben geschoben."),
    "plus9": ("Minus der Abstand plus 9", "Wie „Minus der Abstand“, um 9 nach oben geschoben (für die dichte Belohnung)."),
    "skaliert": ("Abstand auf 0 bis 10", "Der Abstand wird linear auf den Wertebereich 0 bis 10 gelegt: nahe 10 neben dem Ziel, 0 am weitesten Feld."),
    "flach": ("Flaches Gefälle", "−0,25 · Abstand + 5: ein sanftes Gefälle im Wertebereich."),
    "halb": ("Halbe Lösung", "Die Hälfte des wahren Wertes jedes Feldes (0,5 · V*)."),
    "vstar": ("Die Lösung (V*)", "Der wahre Wert jedes Feldes: das Beste, was der Roboter je erreichen kann."),
    "frei": ("Wert im leeren Raster", "Der Wert, den die Aufgabe ohne Regale und ohne Rutschen hätte (aus dem Abstand gerechnet, ohne die Lösung zu kennen)."),
    "konst10": ("Konstant 10", "Dieselbe Zahl 10 auf jedem Feld (ohne Gefälle)."),
    "optimistisch": ("Gerade noch optimistisch", "Minus der Abstand, so weit nach oben geschoben, dass kein Feld unter seinem wahren Wert liegt."),
    "zwei": ("Doppelte Lösung", "Das Doppelte des wahren Wertes jedes Feldes: deutlich zu hoch gegriffen."),
}
TIPP_KURZ = {  # kurze Namen für Achsen und Legenden
    "ohne": "ohne Tipp", "manhattan": "−Abstand", "weg": "−Weg", "naehe": "Nähe", "plus10": "−Abstand + 10", "plus9": "−Abstand + 9", "skaliert": "Abstand 0…10",
    "flach": "−0,25·Abstand + 5", "halb": "0,5·V*", "vstar": "V*", "frei": "leerer Raster", "konst10": "konstant 10", "optimistisch": "gerade optimistisch", "zwei": "2·V*",
}
TIPPS_SPAERLICH = ("ohne", "manhattan", "weg", "naehe", "plus10", "skaliert", "flach", "halb", "vstar", "frei", "konst10", "optimistisch", "zwei")
TIPPS_DICHT = ("ohne", "manhattan", "plus9")
DEFAULT_TIPPS = ["ohne", "manhattan", "vstar"]
# Zufalls-Seed-Aufschläge je Tabellenzeile (Seed = 100·N + 1000·p + Aufschlag); „ohne“, „manhattan“ und „vstar“ benutzen dieselben Würfe wie die früheren Messreihen.
TABELLEN_AUFSCHLAG = {"ohne": 0, "manhattan": 5, "vstar": 6, "weg": 101, "naehe": 102, "plus10": 103, "skaliert": 104, "konst10": 105, "frei": 106, "optimistisch": 107,
                      "halb": 108, "zwei": 109, "flach": 110}
TABELLEN_AUFSCHLAG_DICHT = {"ohne": 111, "manhattan": 112, "plus9": 113}

# Farben (je Tipp feste Farbe; farbenblindfreundliche Reihe)
FARBEN = {"ohne": "#555555", "manhattan": "#d55e00", "weg": "#cc79a7", "naehe": "#009e73", "plus10": "#56b4e9", "plus9": "#56b4e9", "skaliert": "#0072b2",
          "flach": "#e69f00", "halb": "#117733", "vstar": "#332288", "frei": "#44aa99", "konst10": "#999933", "optimistisch": "#aa4499", "zwei": "#882255"}

# ---------------------------------------------------------------------------------------------------------------- Voreinstellungen
# Schlüssel wie sha_presets.PRESET_KEYS
PRESETS = {
    "Der Tipp, den jeder wählt": dict(n=10, p=0.0, bel="spaerlich", tipps=["ohne", "manhattan", "vstar"], c=0.0, k=1.0, ep=1000, seed=DEFAULT_SEED),
    "Derselbe Tipp, dichte Belohnung": dict(n=10, p=0.0, bel="dicht", tipps=["ohne", "manhattan", "plus9"], c=0.0, k=1.0, ep=1000, seed=DEFAULT_SEED),
    "Nähe statt Abstand": dict(n=10, p=0.0, bel="spaerlich", tipps=["ohne", "manhattan", "naehe"], c=10.0, k=1.0, ep=1000, seed=DEFAULT_SEED),
    "Der Tipp aus dem leeren Raster": dict(n=10, p=0.0, bel="spaerlich", tipps=["ohne", "manhattan", "frei"], c=10.0, k=0.25, ep=1000, seed=DEFAULT_SEED),
    "Die Lösung als Tipp": dict(n=10, p=0.0, bel="spaerlich", tipps=["ohne", "vstar", "halb"], c=10.0, k=0.5, ep=1000, seed=DEFAULT_SEED),
    "Zu hoch gegriffen": dict(n=10, p=0.0, bel="spaerlich", tipps=["ohne", "vstar", "zwei"], c=30.0, k=0.25, ep=1000, seed=DEFAULT_SEED),
}
PRESET_HELP = {
    "Der Tipp, den jeder wählt": "„Je näher am Ziel, desto besser“ als Minus des Abstands, bei spärlicher Belohnung. Vergleich mit keinem Tipp und mit der Lösung als Tipp.",
    "Derselbe Tipp, dichte Belohnung": "Genau derselbe Tipp „Minus der Abstand“, aber mit −1 je Schritt. Hier hilft er.",
    "Nähe statt Abstand": "Dieselbe Form, nur um eine Konstante nach oben geschoben: dieselbe beste Route, ganz andere Lernzeit.",
    "Der Tipp aus dem leeren Raster": "Der Wert, den die Aufgabe ohne Regale hätte: ein Tipp, für den man die Lösung nicht kennen muss.",
    "Die Lösung als Tipp": "Der wahre Wert jedes Feldes und seine Hälfte als Tipp.",
    "Zu hoch gegriffen": "Das Doppelte des wahren Wertes: bei 10 × 10 wird der Roboter von zu viel Optimismus ausgebremst, aber weniger stark als vom Minus (bei 6 × 6 ist es nach der Zusatzmessung umgekehrt).",
}
