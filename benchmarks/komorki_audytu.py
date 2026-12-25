r"""Co jest maskowane obok imienia w tabeli bez nagłówka: nazwiska i inne słowa (R24, A155, A194).

Użycie z katalogu repozytorium, bez sieci i na zmyślonych danych:

    .venv312/bin/python benchmarks/komorki_audytu.py [--ner]

Ten sam plik uruchomiony z `PYTHONPATH` wskazującym na stary kod pokazuje wynik przed naprawą.
Pierwsza próbka powstała po napisaniu listy `polanon/guards/_beside_names.py`, a przed jej
rozszerzeniem, druga tuż przed rozszerzeniem. Nie dopisuj stąd słów do listy: próbka straci sens.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parents[1]))  # za `PYTHONPATH`, który wskazuje badany kod

from polanon import Anonymizer, default_guards

PROBKI = {
    "pierwsza": (
        """Limanowa Ustroń Wisła Karpacz Szklarska Giżycko Mrągowo Augustów Hajnówka Zambrów
        Gryfice Świeradów Kępno Ostrzeszów Środa Śrem Wągrowiec Chodzież Czarnków Tuchola
        Kościerzyna Bytów Spawalnia Lakiernia Montaż Helpdesk Controlling Flota Ekspedycja
        Hurtownia Zwolniony Zaliczka Obecność Praktyka Zdalny Etat Wakacje Laptop Rower
        Śniadanie""",
        """Żółw Mak Bździągwa Pióro Sroka Cichy Klimek Kozioł Gęś Bury Wrzos Pietrucha Marzec
        Lipiec Noga Zych Bielak Szpak Kucharz Bober Wąs Kłos Piórko Drozd Olszewa Gruszka Bies
        Sum Trzeciak Hebda""",
    ),
    "druga": (
        """Nowogard Barlinek Dębno Chojna Gołdap Olecko Sejny Kolno Siemiatycze Łapy Ryki Dęblin
        Janów Biłgoraj Lubaczów Leżajsk Łańcut Strzyżów Lesko Ustrzyki Proszowice Libiąż Radlin
        Ozimek Namysłów Karlino Narzędziownia Kompletacja Wysyłka Windykacja Rekrutacja Reklamacje
        Portiernia Obecna Zatrudniony Umówiony Rezerwowy Opłacony Szatnia Stołówka""",
        """Bąbel Kłoda Skiba Grzęda Pyrek Żaba Kapusta Ptak Mroczek Cichoń Wierzba Stolarz Gawron
        Dudek Wójt Świerszcz Kopeć Łoś Mazurek Rak Wierzbicki Tkacz Osa Ślimak Karp Młot Górny
        Czarny Siwek Pająk""",
    ),
}
WIERSZE = {
    "sam wiersz": "| Szczepan | {} |",
    "pod „Kowalska”": "| Anna | Kowalska |\n| Szczepan | {} |",
    "pod „Radom”": "| Anna | Radom |\n| Szczepan | {} |",
}


def main() -> None:
    """Wypisz, ile słów każdej próbki zniknęło, i które poszły nie tak."""
    anonymizer = Anonymizer(default_guards(with_ner="--ner" in sys.argv))
    for probka, (inne, nazwiska) in PROBKI.items():
        for opis, wiersz in WIERSZE.items():
            for rodzaj, slowa in (("inne słowa", inne.split()), ("nazwiska", nazwiska.split())):
                ukryte = [
                    slowo
                    for slowo in slowa
                    if slowo not in anonymizer.anonymize_sync(wiersz.format(slowo)).anonymized
                ]
                zle = ukryte if rodzaj == "inne słowa" else sorted({*slowa} - {*ukryte})
                print(f"{probka:9} {opis:15} {rodzaj:11} zamaskowane {len(ukryte)} z {len(slowa)}")
                print("          ", " ".join(zle))


if __name__ == "__main__":
    main()
