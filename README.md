FPL_py

Narzędzie analityczne i osobisty asystent do gry Fantasy Premier League (FPL) napisany w Pythonie z wykorzystaniem biblioteki Streamlit. Aplikacja pobiera dane w czasie rzeczywistym z publicznego REST API Premier League, wylicza własne prognozy punktowe (xPts) dla zawodników, pozwala śledzić wyniki składu oraz mini-ligi na żywo i ocenia jego potencjał względem wyniku maksymalnego kolejki.

Funkcjonalności

Twój Skład & Podgląd kolejki na żywo:

Wizualizacja pierwszego składu oraz ławki rezerwowych w układzie boiska (Pitch View), zliczanie punktów, minut oraz bonusów w czasie rzeczywistym i porównywanie bieżącego dorobku z prognozą przedmeczową.

Asystent Kapitana (C): wybór top 3 kandydatów na pojedynczą najbliższą kolejkę z automatycznym uzasadnieniem (wykonywanie rzutów karnych i stałych fragmentów, xG/90, forma oraz trudność konkretnego rywala).

Przełącznik drużyn: szybki wybór obserwowanych składów po nazwie drużyny i menedżera z trwałym zapamiętywaniem w adresie URL oraz pamięci przeglądarki.

Skład Idealny & Wynik Maksymalny (High Score %):

Dwuetapowy algorytm optymalizacyjny układający najmocniejszą 15-stkę w budżecie £100.0m (z uwzględnieniem limitu 3 graczy z jednego klubu, doboru optymalnej formacji oraz opaski kapitana), priorytetyzujący wyjściową jedenastkę, a pozostałe środki inwestujący w jakość ławki rezerwowych.

Hybrydowy model działania: przed startem kolejki wyznacza prognozowany High Score, a w trakcie spotkań dynamicznie aktualizuje się o realne zdobycze z boiska.

Wskaźnik Potencjał / Wynik vs Max (%) określający, jaki procent maksymalnego możliwego wyniku w danej kolejce stanowi skład użytkownika.

Centrum Meczowe:

Szczegółowa analiza wybranego spotkania kolejki (Gospodarze vs Goście) z rozróżnieniem statusu meczu (przed meczem, na żywo, weryfikacja bonusów, zakończony), prognozą xPts dla wyjściowych jedenastek oraz śledzeniem rezerwowych wchodzących z ławki.

Rekomendacje Transferowe & Zastępstwa 1:1:

Radar Najsłabszych Ogniw: automatyczna diagnoza problemów w składzie (kontuzje, zawieszenia, Blank GW, utrata minut, trudny terminarz) oraz rekomendacja pojedynczych i podwójnych transferów w ramach budżetu.

Matryca 1:1: zestawienie każdego z 15 miejsc w składzie z trzema najlepszymi zamiennikami z rynku.

Analiza Mini-Ligi:

Tabela klasycznej mini-ligi na żywo z równoległym pobieraniem składów uczestników (ThreadPoolExecutor), wyliczaniem punktów LIVE w bieżącej kolejce, prognozy przedmeczowej (xPts), bilansu szczęścia (+/-) oraz aktualnej straty do lidera.

Model predykcyjny (xPts) & Weryfikacja Ligi:

Wektoryzowany (NumPy) silnik obliczeniowy z wygładzaniem bayesowskim xG/90, xA/90, BPS/90 i ICT, premią za rzuty karne i stałe fragmenty gry, obsługą podwójnych kolejek (DGW) oraz lustrzanymi mnożnikami trudności rywali.

Pełny ranking rynku oraz zbiorcza weryfikacja wszystkich piłkarzy Premier League (Prognoza vs LIVE).

Technologie

Python 3.10+

pandas & numpy — zwektoryzowane przetwarzanie i agregacja danych

requests — komunikacja z API FPL (sesja HTTP Keep-Alive)

streamlit — interaktywny dashboard webowy

Uruchomienie lokalne

Sklonuj repozytorium:

git clone https://github.com/hubertyki/fpl_py.git
cd fpl_py


Zainstaluj wymagane pakiety:

pip install -r requirements.txt


Uruchom aplikację:

streamlit run fpl_py.py


Uwagi

Projekt ma charakter hobbystyczny oraz edukacyjny i nie jest powiązany z Premier League. Wykorzystywane dane pochodzą z publicznie dostępnego API Fantasy Premier League.
