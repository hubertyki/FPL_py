FPL_py

Narzędzie analityczne i asystent do gry Fantasy Premier League (FPL) napisany w Pythonie z wykorzystaniem biblioteki Streamlit. Aplikacja pobiera dane z publicznego REST API Premier League, wylicza własne prognozy punktowe (xPts) dla zawodników, pozwala śledzić wyniki składu w trakcie trwającej kolejki oraz ocenia jego potencjał względem optymalnego zestawienia AI.

Funkcjonalności

Podgląd kolejki na żywo: wizualizacja pierwszego składu oraz ławki rezerwowych w układzie boiska, zliczanie punktów, minut oraz bonusów w czasie rzeczywistym, a także porównanie bieżącego dorobku z prognozą przedmeczową.

Skład Idealny i Ocena Składu AI (Team Rating):

Dwuetapowy algorytm optymalizacyjny układający najmocniejszą 15-stkę (z uwzględnieniem budżetu £100.0m, limitu 3 graczy z jednego klubu, doboru optymalnej formacji oraz opaski kapitana), priorytetyzujący wyjściową jedenastkę, a pozostałe środki inwestujący w jakość ławki rezerwowych.

Hybrydowy model działania: przed startem kolejki bazuje na prognozach przedmeczowych, a w trakcie spotkań dynamicznie aktualizuje się o rzeczywiste zdobycze z boiska.

Wskaźnik Rating AI (%) na żywo porównujący przewidywany dorobek wyjściowej jedenastki użytkownika względem sufitu punktowego Składu Idealnego.

Model predykcyjny (xPts):

Wygładzanie bayesowskie statystyk xG/90, xA/90, BPS/90 oraz wskaźników ICT (Threat, Creativity, xGC) w celu ograniczenia wpływu małej próbki minut.

Ważenie wykładnicze formy drużyn z ostatnich rozegranych spotkań.

Osobne mnożniki trudności terminarza dla formacji ofensywnych i defensywnych z uwzględnieniem gry u siebie oraz na wyjeździe.

Wskaźnik pewności gry (minutes_reliability) bazujący na liczbie minut w sezonie, wyjściach w pierwszym składzie oraz ostatnim występie.

Wybór kapitana: szacowanie maksymalnego potencjału punktowego w pojedynczym meczu na podstawie xG/90, wskaźnika Threat oraz trudności rywala.

Analiza transferowa: wyszukiwanie zamienników z uwzględnieniem dostępnego budżetu oraz limitu maksymalnie 3 zawodników z jednego klubu, w tym zestawienie 1:1 dla każdego z 15 miejsc w składzie.

Weryfikacja ligowa: zbiorcza tabela dla wszystkich zawodników Premier League zestawiająca prognozę modelu z rzeczywistymi punktami zdobytymi w bieżącej kolejce.

Technologie

Python 3.10+

pandas — przetwarzanie i agregacja danych

requests — komunikacja z API FPL

streamlit — interfejs webowy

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
