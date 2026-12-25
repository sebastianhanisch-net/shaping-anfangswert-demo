# Shaping, das hilft (oder nicht): Der Tipp ist nur ein Anfangswert – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-shaping-anfangswert-demo.streamlit.app/)**

Vierter Teil der Reihe „Reward Design: Die Belohnung ist die Stellschraube“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Das Vehikel ist ein **Lagerroboter im Labyrinth** (Regale, Rutschen mit Wahrscheinlichkeit *p*, Ziel oben rechts), der mit tabellarischem Q-Learning den Weg lernt. Die Demo steht für sich.
Code: [github.com/sebastianhanisch-net/shaping-anfangswert-demo](https://github.com/sebastianhanisch-net/shaping-anfangswert-demo)

## Warum dieses Problem

Wer einem lernenden Roboter einen **Tipp** gibt (eine Zahl je Feld, „je näher am Ziel, desto besser“), ändert nach der Theorie von Ng, Harada und Russell nie, welcher Weg am Ende der beste ist, sofern der Tipp als Potenzial-Zusatz F = γΦ(s′) − Φ(s) eingebaut wird und im Ziel 0 ist (die Behandlung des absorbierenden Ziels ist hier eine eigene Ergänzung, nicht aus den Quellen). Offen bleibt, **wie schnell** der Roboter dort ankommt. Die Demo zeigt zwei Dinge:

1. **Der Tipp ist nichts anderes als der Anfangswert der Tabelle** (Wiewiora 2003). Mit denselben Würfen lernen zwei Roboter, A mit Zusatzbelohnung und B mit Φ als Anfangswert, in jedem Schritt Tabellen, die sich nur um Φ unterscheiden.
2. Deshalb entscheiden **vor allem die Höhe und das Gefälle** des Tipps über die Lernzeit; die Form zählt auch (siehe „Minus der Weg“ unten). Der Tipp, den fast jeder zuerst wählt, „Minus der Abstand zum Ziel“, **bremst bei spärlicher Belohnung** (nur das Ziel zählt) und **beschleunigt bei dichter** (−1 je Schritt), gemessen im Raster 10 × 10 bei allen drei Rutsch-Raten; in den kleineren Rastern 8 × 8 und 6 × 6 erreicht er die Schwelle „bremst“ nicht bei jeder Rutsch-Rate (Abschnitt „Andere Raster“).

Kurz: Bei spärlicher Belohnung, Raster 10 × 10, ohne Rutschen brauchte der Roboter ohne Tipp im Median 417,5 Episoden bis zur Zielgüte, mit „Minus der Abstand“ 1 075 (bei 15 von 100 Läufen nicht fertig innerhalb von 20 000 Episoden; mit drei Zufallsfolgen des Lerners das 2,6- bis 3,8-Fache, siehe unten), mit dem wahren Wert V\* als Tipp 11. Bei dichter Belohnung brauchte derselbe Tipp 3 statt 70. Ein Tipp **im Wertebereich der Aufgabe mit Gefälle** (zum Beispiel 5 − 0,25 · Abstand) braucht 3.

## Modell

* **Welt:** Raster *n* × *n* (6 bis 10), jedes Feld außer Start und Ziel ist mit Wahrscheinlichkeit 22 % ein Regal (Start unten links, Ziel oben rechts); es wird neu gezogen, bis das Ziel erreichbar ist, der tatsächliche Regalanteil weicht deshalb etwas von 22 % ab. Ein Stoß gegen Regal oder Rand lässt den Roboter stehen. Rutschen *p* = 0; 0,1; 0,2: mit dieser Wahrscheinlichkeit läuft der Roboter quer zur gewählten Richtung (je zur Hälfte links und rechts).
* **Belohnung:** spärlich (nur das Ziel +10) oder dicht (−1 je Schritt, Ziel +10). Abzinsung γ = 0,99.
* **Lerner:** Q-Learning mit Tabelle, α = 0,5, ε = 0,1 (ε-gierig), Gleichstände (Abstand der Werte unter 1e-9): im Training entscheidet bei jedem Schritt ein neu gezogener Zufall (eigener Strom), in der Auswertung der gierigen Politik eine feste Zufallsrangfolge je Lauf.
* **Tipps:** 12 Formen plus „Kein Tipp“ (Tabelle unten; für die dichte Belohnung zusätzlich „Minus der Abstand plus 9“), alle im Ziel 0. „Minus der Abstand“ ist −Manhattan-Abstand zum Ziel; „Nähe“ ist größter Abstand minus Abstand; „Die Lösung“ ist V\* der Aufgabe; „Wert im leeren Raster“ ist der Wert, den die Aufgabe ohne Regale und ohne Rutschen hätte (aus dem Abstand gerechnet, bei *p* > 0 also nicht der Wert eines leeren Rasters mit Rutschen).
* **Messlatte „fertig“:** Die gierige Politik der Tabelle erreicht, exakt ausgewertet (lineares Gleichungssystem), mindestens 95 % von V\*(Start) der Messbelohnung (nur das Ziel +10, ohne Tipp). Das gilt auch für den Lerner mit dichter Belohnung: gemessen wird immer an der spärlichen.

## Methodik

* **Zufall:** SplitMix64, zählerbasiert (`sha_rng.py`); jeder Lauf zieht aus eigenen Strömen, also hängt kein Ergebnis von der Reihenfolge der Läufe ab. Das Zufalls-Potenzial nutzt einen eigenen Strom.
* **Messung:** 20 Labyrinthe (Zufalls-Seeds 9000 + 100 *N* + *j*) × 5 Wiederholungen = **100 Läufe je Zeile**, Obergrenze 20 000 Episoden (Karte: 3 000). Ausgewiesen wird der **Median** der Episoden bis fertig und die Zahl der Läufe, die die Obergrenze erreichten („Abbrüche“, in Klammern). **Medianregel:** Der Median ist exakt, solange weniger als die Hälfte der Läufe abbricht; bei der Hälfte oder mehr ist er eine untere Schranke („≥“). Mittelwerte sind bei Abbrüchen immer nur untere Schranken und stehen deshalb nicht in den Tabellen.
* **Wiederholbar:** `python tools/sha_tabellen.py phi 10 0.0` (und `karte`, `schritt`, `dicht`, `abbruch`) ergänzt fehlende Zeilen in `sha_tabelle.json` (zum Neurechnen die Zeilen aus der Datei löschen); `python tools/sha_streuung.py` rechnet die Zusatzmessung mit anderen Zufallsfolgen (`sha_streuung.json`). Die Tests rechnen Stichproben der Läufe einzeln nach.
* **Kern:** `sha_rng.py`, `sha_welt.py`, `sha_loeser.py`, `sha_lerner.py` sind wortgleiche Kopien des gemeinsamen Kerns der Reihe (Prüfsummen-Test).

## Befunde

Alle Zahlen: Median der Episoden bis fertig, in Klammern die Läufe ohne Erfolg bis zur Obergrenze, 100 Läufe je Zelle.

### Welcher Tipp hilft? Raster 10 × 10, spärliche Belohnung

| Tipp | p = 0 | p = 0,1 | p = 0,2 |
|---|---|---|---|
| Kein Tipp | 417,5 (0) | 387,5 (0) | 405 (0) |
| Minus der Abstand | 1 075 (15) | 6 825 (26) | 2 950 (25) |
| Minus der Weg | 467,5 (3) | 470 (7) | 195 (4) |
| Nähe | 165 (2) | 195 (1) | 230 (0) |
| Minus der Abstand plus 10 | 89 (0) | 71 (1) | 165 (2) |
| Abstand auf 0 bis 10 | 4 (1) | 28 (1) | 44 (1) |
| Flaches Gefälle | 3 (0) | 29 (0) | 32 (0) |
| Halbe Lösung | 10 (0) | 8 (0) | 14,5 (0) |
| Die Lösung (V*) | 11 (0) | 8 (0) | 16 (0) |
| Wert im leeren Raster | 17 (0) | 33 (0) | 81,5 (0) |
| Konstant 10 | 120 (0) | 155 (0) | 185 (0) |
| Gerade noch optimistisch | 635 (0) | 665 (0) | 705 (0) |
| Doppelte Lösung | 635 (0) | 670 (0) | 690 (0) |

* **„Minus der Abstand“ bremst bei spärlicher Belohnung** in allen drei Rutsch-Raten: 2,6-, 17,6- und 7,3-mal so viele Episoden wie ohne Tipp, und bei *p* = 0,1 und 0,2 erreicht ein Viertel der Läufe die Obergrenze nicht (26 und 25 von 100; bei *p* = 0: 15). Die Mediane sind bei 25 bis 26 Abbrüchen noch exakt (unter der Hälfte), aber der Median schwankt stark: eine zweite Messung mit anderen Würfen (Abschnitt „Dosis“) gab 1 737,5 statt 1 075. Mit drei verschiedenen Zufallsfolgen des Lerners auf denselben 20 Labyrinthen (`sha_streuung.json`) liegt der Faktor bei *p* = 0 zwischen dem 2,6- und dem 3,8-Fachen, bei *p* = 0,1 zwischen dem 8,9- und dem 17,6-Fachen, bei *p* = 0,2 zwischen dem 7,3- und dem 10,0-Fachen (jedes Mal 11 bis 34 Abbrüche mit Tipp, keiner ohne). Gesichert ist die Größenordnung und die Richtung, nicht die einzelne Zahl.
* **Die Form zählt auch:** „Minus der Weg“ liegt (wie „Minus der Abstand“) auf allen Feldern unter dem Wert des Stehenbleibens und bremst doch deutlich weniger: das 1,1- bis 1,3-Fache bei *p* = 0, das 1,2- bis 3,1-Fache bei *p* = 0,1 und das 0,5- bis 0,7-Fache bei *p* = 0,2 (drei Zufallsfolgen, 3 bis 14 Abbrüche). Bei jeder Rutsch-Rate liegt die ganze Spanne unter der von „Minus der Abstand“; bei *p* = 0,1 reicht sie aber in einer Zufallsfolge bis zum 3,1-Fachen und damit über die Schwelle „bremst“ (das 2,2-Fache). Der Weg um die Regale herum kennt die Sackgassen, das Luftmaß nicht. Der Tipp unter dem Wert des Stehenbleibens ist also eine Bedingung für das Bremsen, nicht schon der ganze Grund.
* **Bei dichter Belohnung hilft derselbe Tipp** (Raster 10 × 10):

| Tipp | p = 0 | p = 0,1 | p = 0,2 |
|---|---|---|---|
| Kein Tipp | 70 (0) | 82 (0) | 97,5 (0) |
| Minus der Abstand | 3 (0) | 22 (0) | 36 (0) |
| Minus der Abstand plus 9 | 5 (0) | 25,5 (0) | 62 (0) |

  Das ist 2,7- bis 23-mal so schnell (Median ohne Tipp geteilt durch Median mit „Minus der Abstand“, je nach *p*). „Minus der Abstand plus 9“ bei *p* = 0,2 (62 gegen 97,5) liegt zwischen dem 0,55- und dem 1,8-fachen: die Anzeige nennt das „keine eindeutige Wirkung“ (der Faktor 0,64 ist dort eine Beschleunigung, aber kleiner als die Schwelle „hilft“).
* **Nicht nur der wahre Wert hilft.** Ein Gefälle im Wertebereich der Aufgabe („Flaches Gefälle“: 5 − 0,25 · Abstand; „Abstand auf 0 bis 10“) braucht bei allen drei Rutsch-Raten 3 bis 44 Episoden gegen 387,5 bis 417,5 ohne Tipp, bis zu 3,6-mal so viele wie V\* (29 gegen 8), obwohl V\* erst bekannt ist, wenn die Aufgabe gelöst ist. Zu hoch gegriffen (Tipp über dem größten möglichen Wert, „Gerade noch optimistisch“, „Doppelte Lösung“) kostet etwa das 1,5- bis 1,7-fache gegenüber keinem Tipp (Raster 10 × 10), im Raster 8 × 8 das 2,8- bis 3,4-fache (430 und 520 gegen 155).
* **Grenzfälle:** Drei Zeilen der Tabelle (10 × 10) liegen nahe an einer Schwelle der Anzeige („bremst“ ab dem 2,2-fachen, „hilft“ bis zum 0,45-fachen, dazwischen ein Band von ±10 % als „Grenzfall“): Nähe bei *p* = 0,1 (195 gegen 387,5, das 0,50-fache), Minus der Weg bei *p* = 0,2 (195 gegen 405, 0,48-fach) und Konstant 10 bei *p* = 0,2 (185 gegen 405, 0,46-fach). Die App nennt sie Grenzfall statt „hilft“.

### Höhe und Gefälle (Karte), Raster 8 × 8, spärlich, Tipp c − k · Abstand

Spalten: Höhe c = −10, 0, 5, 10, 15, 20, 30. *p* = 0 (die Karten für *p* = 0,1 und 0,2 stehen in `sha_tabelle.json` und in der App):

| | c = −10 | c = 0 | c = 5 | c = 10 | c = 15 | c = 20 | c = 30 |
|---|---|---|---|---|---|---|---|
| k = 0,00 | ≥ 3 000 (94) | 167,5 (0) | 38 (0) | 65 (0) | 365 (0) | 570 (0) | 850 (0) |
| k = 0,25 | ≥ 3 000 (83) | 775 (18) | 2 (0) | 2 (0) | 280 (0) | 510 (0) | 815 (0) |
| k = 0,50 | ≥ 3 000 (51) | 600 (17) | 6 (0) | 2 (0) | 195 (0) | 440 (0) | 770 (0) |
| k = 1,00 | 2 312,5 (42) | 635 (17) | 115 (3) | 6 (0) | 64 (0) | 305 (0) | 685 (0) |
| k = 2,00 | 1 650 (30) | 787,5 (21) | 357,5 (6) | 115 (3) | 33 (1) | 120 (0) | 490 (0) |

* Die Zelle k = 0, c = 0 (Tipp überall 0) ist „kein Tipp“. Bei k = 0,25 bis 0,5 und c = 5 bis 10 braucht der Roboter 2 bis 6 Episoden. Mit k = 1 (die Form von „Minus der Abstand“) braucht c = 0 im Median 635 Episoden (17 Läufe nicht fertig), c = 10 nur 6.
* Die Karte ist eine eigene Messung: dieselben 20 Labyrinthe wie die Tabelle 8 × 8 unten, aber eine andere Zufallsfolge des Lerners und Obergrenze 3 000 statt 20 000. Deshalb weichen ihre Zellen von dieser Tabelle ab: k = 0, c = 0 gibt 167,5 statt 155 (ohne Tipp), k = 1, c = 0 gibt 635 (17) statt 795 (2) für „Minus der Abstand“; als nicht fertig zählt hier schon, wer 3 000 Episoden erreicht.
* **Der Weg bleibt derselbe:** Für jede Zelle der Karte (geprüft für zwei Labyrinthe und *p* = 0 und 0,2) ist die beste Richtung auf jedem Feld mit und ohne Tipp dieselbe (exakt gerechnet; die App zeigt es für jede Wahl).

### Warum bremst ein Minus? Der Stoß-Zusatz

(Der Wert des Stehenbleibens heißt in Stück 2, `sparse-dicht-demo`, „Ruhewert“; dort ist gemessen, wie die Lernzeit an diesem Wert kippt.)

Beim Stoß gegen ein Regal bleibt der Roboter stehen, der Zusatz ist dann F = (γ − 1)Φ(s). Liegt Φ(s) **unter dem Wert des Stehenbleibens** r/(1 − γ) (spärlich 0, dicht −100), wird jeder Stoß ein wenig belohnt, und der Wert des Stoßes steigt schon beim ersten Stoß über den der unprobierten Richtungen. Das ist eine **Deutung**, gestützt durch drei Messungen, kein Beweis für jede Abbruchsursache:

* **Handbeispiel Sackgasse** (2 × 3 Felder, ohne Rutschen): Mit Φ = −Abstand ist Q(Start, Norden) nach dem ersten Schritt −2,49 bei beiden Robotern, der erste Stoß hat Zusatz +0,02 und bringt den Wert des Stoßes von −2 auf −1,99 (über die unprobierten −2); mit Φ = 10 − Abstand ist der Zusatz −0,08 und der Wert fällt von 8 auf 7,96. Schwelle genau Φ(Sackgasse) < 0 (c < 2).
* **Lerner in der Sackgasse** (200 Läufe, Zufalls-Seed 11, Episodenlänge 12): Median Episoden bis fertig 5,5 ohne Tipp, 18 mit „Minus der Abstand“, 76 mit c = −3, aber 1 mit c = 10 (keiner nicht fertig).
* **Dosis: Schrittabzug.** Spärlich mit Abzug *r* je Schritt (Wert des Stehenbleibens 100 · *r*), Raster 10 × 10, *p* = 0; „mit“ ist der Tipp „Minus der Abstand“:

| Abzug r | Wert des Stehenbleibens | ohne Tipp | mit Tipp |
|---|---|---|---|
| 0,00 | 0 | 380 (0) | 1 737,5 (16) |
| -0,02 | -2 | 61 (0) | 982,5 (7) |
| -0,05 | -5 | 62,5 (0) | 305 (2) |
| -0,10 | -10 | 61 (0) | 89,5 (2) |
| -0,20 | -20 | 64 (0) | 4 (0) |
| -0,50 | -50 | 66 (0) | 3 (3) |
| -1,00 | -100 | 69 (0) | 2 (0) |

  Je tiefer der Wert des Stehenbleibens unter dem Tipp, desto weniger Episoden braucht der Tipp. Gegen den Nullstart bremst er am stärksten bei einem kleinen Abzug (r = −0,02: 982,5 gegen 61, das 16-Fache), denn der Roboter ohne Tipp fällt schon beim ersten Abzug von 380 auf 61 Episoden; ab −0,2 (Wert des Stehenbleibens −20) hilft er.
* **Dichte Belohnung, Tipp c − Abstand** (Wert des Stehenbleibens −100), Raster 10 × 10, *p* = 0:

| Höhe c | Tipp von … bis | Median (Abbrüche) |
|---|---|---|
| ohne Tipp | – | 69 (0) |
| -150 | -168 bis -151 | ≥ 20 000 (54) |
| -100 | -118 bis -101 | 1 000 (12) |
| -50 | -68 bis -51 | 3 (2) |
| 0 | -18 bis -1 | 3 (0) |
| 9 | -9 bis 8 | 6 (0) |
| 30 | 12 bis 29 | 215 (0) |
| 60 | 42 bis 59 | 405 (0) |

  Liegt der ganze Tipp unter −100, bremst er stark (1 000 mit 12 und über 20 000 mit 54 Abbrüchen gegen 69 ohne Tipp). Von c = −50 bis c = 9 hilft er (3 bis 6). Bei c = 30 und 60, also über dem größten Wert eines Feldes (9), bremst er wieder (215 und 405). Die Zeile „ohne Tipp“ (69) ist eine eigene Messung mit einer anderen Zufallsfolge des Lerners als die Tabelle oben (70).

### Die Abbrüche sind lange Schwänze, kein „nie“

Beim Tipp „Minus der Abstand“ (spärlich, *p* = 0, Raster 10 × 10) erreichten 15 von 100 Läufen die Obergrenze 20 000. Zustand der gierigen Politik dort: in 12 Läufen läuft sie fast nur gegen Regal oder Rand (mindestens 90 % der erwarteten Besuche in Stoß-Feldern), in 2 kreist sie ohne Stoß, in 1 erreicht sie das Ziel, aber nicht gut genug. Mit derselben Würfelfolge und Obergrenze 100 000 werden 12 dieser 15 Läufe doch noch fertig, nach 21 800 bis 89 100 Episoden (Median 34 600). Die anderen 3 brauchen mehr als 100 000. Die Aufteilung 12 / 2 / 1 gilt für die Obergrenze 20 000; bei einer höheren Obergrenze sind einige dieser Läufe schon fertig, die Aufteilung der übrigen ändert sich dann.

### Andere Raster: 8 × 8 und 6 × 6

Ohne Tipp 155; „Minus der Abstand“ 795 (2 Abbrüche; 5,1-fach); „Minus der Weg“ 365 (1; 2,4-fach); „Nähe“ 38; „Die Lösung“ 11. Bei dichter Belohnung 43 ohne Tipp, 2 mit „Minus der Abstand“. Mit drei Zufallsfolgen des Lerners liegt der Faktor von „Minus der Abstand“ (spärlich) bei *p* = 0 zwischen dem 2,8- und dem 5,3-Fachen, bei *p* = 0,1 zwischen dem 3,2- und dem 5,7-Fachen und bei *p* = 0,2 zwischen dem 1,5- und dem 1,8-Fachen: dort erreicht er die Schwelle „bremst“ (das 2,2-Fache) nicht. „Gerade noch optimistisch“ und „Doppelte Lösung“ kosten bei 8 × 8 das 2,5- bis 3,5-Fache (alle *p*). Die Richtung der Befunde ist dieselbe wie bei 10 × 10 („Minus der Abstand“ langsamer, Gefälle im Wertebereich schneller), ob „bremst“ erreicht wird und wie stark, hängt von Raster und Rutschen ab. Bei 6 × 6 (ebenfalls drei Zufallsfolgen) liegt der Faktor von „Minus der Abstand“ bei *p* = 0 zwischen dem 1,7- und dem 5,4-Fachen, bei *p* = 0,1 zwischen dem 1,3- und dem 1,6-Fachen und bei *p* = 0,2 zwischen dem 1,0- und dem 1,3-Fachen: Die Schwelle „bremst“ (das 2,2-Fache) wird dort nicht verlässlich erreicht, und bei *p* = 0,2 ist nicht einmal die Richtung gesichert. „Gerade noch optimistisch“ und „Doppelte Lösung“ kosten bei 6 × 6 dagegen das 4,0- bis 9,2-Fache. Die Größe der Effekte ist nicht übertragbar.

## Zahl → Test

| Aussage | Zahl | Test |
|---|---|---|
| Tipp = Anfangswert (Tabellen unterscheiden sich nur um Φ), spärliche Belohnung | größte Abweichung ≤ 1e-9, 0 auseinandergelaufen; 6 Labyrinthe 6 × 6 (Zufalls-Seeds 9600 bis 9605) × 3 Rutsch-Raten × 5 Tipps, 100 Episoden | `test_algorithm.py::test_gleichschritt_tipp_in_der_belohnung_gleich_anfangswert` |
| Tipp = Anfangswert, dichte Belohnung | größte Abweichung ≤ 1e-9, 0 auseinandergelaufen; dieselben 6 Labyrinthe × 3 Rutsch-Raten × 3 Tipps („Minus der Abstand“, „Minus der Abstand plus 9“, V\*), 60 Episoden | `test_eigenschaften.py::test_gleichschritt_auch_bei_dichter_belohnung` |
| Voraussetzung Φ(Ziel) = 0 | Abweichung mindestens 0,9 · α · γ · g | `test_algorithm.py::test_gegenprobe_tipp_im_ziel_nicht_null_bricht_die_gleichung` |
| Sackgasse von Hand | 0,02; 1,02; −0,97; −2,49; 7,96; Schwelle c = 2 | `test_algorithm.py` (`test_sackgasse_*`), `test_oracle_sackgasse.py` (alle 4 096 Aktionsfolgen) |
| Weg bleibt derselbe | Q mit Tipp = Q ohne Tipp − Φ | `test_eigenschaften.py::test_der_tipp_aendert_die_beste_politik_nicht` |
| Tabelle der Tipps (alle Mediane und Abbrüche) | Tabellen oben | `test_claims.py::test_readme_tabellen_stimmen_mit_den_messdaten` |
| Stichproben der Läufe einzeln nachgerechnet | Läufe 0 bis 3 und 41 von 5 Zeilen | `test_claims.py::test_stichprobe_laeufe_einzeln_nachgerechnet` |
| „bremst“ bei spärlicher, „hilft“ bei dichter Belohnung, 2,6-, 17,6-, 7,3-fach; 2,7 bis 23 | Faktoren | `test_claims.py::test_minus_abstand_bremst_spaerlich_und_hilft_dicht` |
| Wertebereich mit Gefälle hilft ohne V\* | 3 bis 44 gegen 387,5 bis 417,5; bis 3,6-mal V\* | `test_claims.py::test_gefaelle_im_wertebereich_hilft_auch_ohne_v_stern` |
| Streuung über drei Zufallsfolgen (10 × 10): Abstand 2,6–3,8 / 8,9–17,6 / 7,3–10,0, Weg 1,1–1,3 / 1,2–3,1 / 0,5–0,7; 11 bis 34 und 3 bis 14 Abbrüche | Spannen | `test_claims.py::test_spannen_der_faktoren_bei_drei_zufallsfolgen_10x10` |
| Andere Raster: 8 × 8 (2,8–5,3 / 3,2–5,7 / 1,5–1,8; Zu-hoch 2,5–3,5) und 6 × 6 (1,7–5,4 / 1,3–1,6 / 1,0–1,3; Zu-hoch 4,0–9,2) | Spannen | `test_claims.py::test_raster_8_spannen_der_readme`, `test_raster_6_spannen_der_readme` |
| Minus der Weg und Minus der Abstand liegen auf über 95 % der Felder unter dem Wert des Stehenbleibens | Anteil | `test_claims.py::test_minus_der_weg_und_minus_der_abstand_liegen_beide_unter_dem_stehenbleiben_aber_bremsen_verschieden` |
| Dosis: 982,5 gegen 61, das 16-Fache bei r = −0,02 | Mediane | `test_claims.py::test_dosis_gegen_den_nullstart_bremst_am_staerksten_bei_kleinem_abzug` |
| Zu hoch gegriffen kostet das 1,5- bis 1,7-fache (8 × 8: 2,8 bis 3,4) | Faktoren | `test_claims.py::test_zu_hoch_gegriffen_kostet_das_ein_bis_zwei_fache` |
| Abbrüche: 12, 2, 1; 12 von 15 enden bei 100 000 | Zählung | `test_claims.py::test_abbrueche_sind_lange_schwaenze` |
| Dosis (Schrittabzug) und dichte Höhen | Tabellen oben | `test_claims.py::test_dosis_und_dichte_hoehe` |
| Lerner in der Sackgasse: 5,5; 18; 76; 1 | Mediane | `test_claims.py::test_lerner_in_der_sackgasse` |
| Karte: 2 bis 6 Episoden bei c = 5 bis 10, k = 0,25 bis 0,5; Weg bleibt gleich | Tabelle oben | `test_claims.py::test_karte`, `test_eigenschaften.py` |
| Grenzfälle (0,50; 0,48; 0,46) und Schwellen der Anzeige | Faktoren | `test_claims.py::test_grenzfaelle`, `test_verdicts.py` |
| 22 % Regale, Messlatte 95 %, Obergrenzen | Konstanten | `test_claims.py::test_konstanten_der_texte` |
| Kern unverändert; Zufallsquelle reproduziert die frühere Messreihe | Prüfsummen, 15 Episodenzahlen | `test_kern.py` |

## Grenzen

* Q-Learning mit Tabelle, α = 0,5, ε = 0,1, γ = 0,99. Sarsa, Netze und andere Lernraten sind nicht gemessen; die Äquivalenz ist (Wiewiora 2003) für Q-Learning mit Tabelle bewiesen.
* Ein einziger Labyrinthtyp (Regale mit 22 % je Feld, Start unten links, Ziel oben rechts), 20 Labyrinthe je Zeile; Raster 10 × 10 (alle *p*), 8 × 8 (*p* = 0: alle Tipps; *p* = 0,1 und 0,2 nur „Minus der Abstand“, „Flaches Gefälle“, „Konstant 10“, „Gerade noch optimistisch“ und „Doppelte Lösung“, mit drei Zufallsfolgen) und Karte; 6 × 6 für dieselben fünf Tipps mit drei Zufallsfolgen. Die dichte Belohnung ist nur für drei Tipps und je *p* vorgerechnet. Die Faktoren hängen an der Zufallsfolge des Lerners (siehe die Spannen oben); die Aussagen „bremst“ und „hilft“ gelten für den Faktor des Medians, bei vielen Abbrüchen verdeckt er einen langen Schwanz (die App sagt das).
* Gemessen ist nur die Messlatte „Ziel erreichen“ (95 % von V\*(Start)). Andere Maße (Summe der Belohnung während des Lernens) sind nicht gemessen.
* **Nicht gebaut:** zeitabhängige Potenziale (Devlin und Kudenko 2012), die kein Anfangswert mehr sind, und von der Aktion abhängige Potenziale (Wiewiora, Cottrell und Elkan 2003), bei denen die Invarianz nicht von selbst gilt.
* Die Deutungen („der Stoß wird bezahlt“) sind Hypothesen, gestützt durch die Handrechnung, die Sackgasse und die Dosis-Messung; nicht für jeden einzelnen Abbruch belegt.

## Quellen

Gelesen und dem Satz nach zitiert: Ng, Harada und Russell (1999), „Policy invariance under reward transformations“: Satz 1 und Korollar 2, Zusatz F = γΦ(s′) − Φ(s) lässt die beste Politik unverändert; der Satz sagt nichts über die Lerngeschwindigkeit; die Lernversuche der Arbeit (Abschnitt 4; Raster 10 × 10, dichte Belohnung von −1 je Schritt, Sarsa, Mittel über 40 Läufe) berichten eine deutliche Beschleunigung durch Potenziale (hier nicht nachgerechnet). Wiewiora (2003), „Potential-Based Shaping and Q-Value Initialization are Equivalent“, JAIR 19: die Äquivalenz für Q-Learning mit Tabelle, mit dem Hinweis, dass die Wahl des Potenzials Sorgfalt braucht. Devlin und Kudenko (2012): bei zeitabhängigen Potenzialen bleibt die beste Politik erhalten, die Äquivalenz zum Anfangswert gilt dann nicht mehr. Wiewiora, Cottrell und Elkan (2003): bei Potenzialen, die auch von der Richtung abhängen, muss die Aktionswahl der Vorausschau-Variante den Tipp zum Tabellenwert addieren, damit die beste Politik zurückgewonnen wird. Alle Zahlen dieser Seite sind eigene Messungen mit den Funktionen der Demo.

## Dateien

* `app.py` – Oberfläche (Einleitung, 4 Abschnitte, Handbeispiel, Grenzen, Fachteil, mathematische Formulierung)
* `sha_potenziale.py` – Tipps, Gleichschritt, Messung; `sha_kurve.py` – Lernkurve eines Laufs; `sha_evaluation.py` – Auswertung und Verdikte; `sha_visualization.py` – Diagramme
* `sha_rng.py`, `sha_welt.py`, `sha_loeser.py`, `sha_lerner.py` – Kern; `sha_constants.py`, `sha_presets.py`, `sha_layout.py` – Konstanten, Schnellstart und Adresszeile, Layout
* `tools/sha_tabellen.py` – rechnet `sha_tabelle.json` (Messdaten)
* `tests/` – 294 Tests (Handrechnung, Orakel, Eigenschaften, Randfälle, Oberfläche, Verdikte, Zahlen der README)

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
