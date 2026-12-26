"""Progi czasu i pamięci (A125): kod 1, gdy maskowanie zwolniło albo urosło wobec R47.

    python benchmarks/progi_wydajnosci.py [--ner]

Czas każdego korpusu z `wydajnosc_audytu.py` jest dzielony przez czas stałej pracy wzorcowej
(wyrażenia regularne i pętla Pythona), mierzonej tuż przed nim i po nim, więc próg mało zależy od
szybkości maszyny. Nic innego nie powinno wtedy liczyć. Pamięć to szczyt `tracemalloc`, prawie stały
między przebiegami.
Dwie pozycje bez spaCy pilnują A159: „tabela CSV” to maskowanie 3000 wierszy, a „czytanie tabel”
samo szukanie nazw kolumn, bo jego podwojenie ginęłoby w zapasie całego maskowania.
Próg to wynik z R47, a dla tabel z R53, z zapasem: 20% dla czasu, 15% dla pamięci.
Bez sieci, dane zmyślone.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
import tracemalloc
from collections.abc import Callable

from wydajnosc_audytu import anonimizator, korpusy

from polanon import _matching
from polanon.guards._fields import fields

#: Wynik z R47: czas w krotnościach pracy wzorcowej i szczyt pamięci w MB.
WZORZEC: dict[bool, dict[str, tuple[float, float]]] = {
    False: {
        "czat": (0.36, 0.1),
        "email": (1.27, 0.2),
        "umowa": (12.4, 1.6),
        "500 PESEL": (3.56, 1.7),
        "500 nazwisk": (9.98, 3.4),
        "2000 nazwisk": (42.2, 13.5),
        "proza bez danych": (8.14, 1.4),
        "tabela CSV": (23.5, 4.1),
        "czytanie tabel": (1.34, 2.8),
    },
    True: {
        "czat": (1.36, 3.3),
        "email": (4.57, 13.8),
        "umowa": (44.0, 68.6),
        "500 PESEL": (14.1, 42.9),
        "500 nazwisk": (21.3, 26.1),
        "2000 nazwisk": (94.5, 78.3),
        "proza bez danych": (36.7, 65.5),
    },
}
ZAPAS_CZASU, ZAPAS_PAMIECI = 1.20, 1.15
_PRACA = re.compile(r"(?<![\w.])(?i:adres|umow[ay])[ \t]+(?P<value>[A-Z]\w+)|\d{3}[- ]?\d{3}(?!\d)")


def praca(tekst: str) -> float:
    """Czas stałej pracy: tyle wzorców i pętli, co w maskowaniu, ale bez kodu biblioteki."""
    start = time.perf_counter()
    for _ in range(4):
        slownik: dict[str, int] = {}
        for slowo in re.findall(r"\w+", tekst):
            slownik[slowo.lower()] = slownik.get(slowo.lower(), 0) + 1
        for _ in _PRACA.finditer(tekst):
            pass
    return time.perf_counter() - start


def tabela() -> str:
    """CSV z 3000 wierszy, 65 KB, z kolumną miast."""
    los = random.Random(159)  # noqa: S311
    miasta = ("Radom", "Gdynia", "Zamość", "Kielce", "Opole", "Łomża", "Przemyśl")
    dzialy = ("Sprzedaż", "Zakupy", "Księgowość", "Magazyn")
    wiersze = (
        f"{i};{los.choice(miasta)};{los.choice(dzialy)};{los.randint(10, 9999)}"
        for i in range(3000)
    )
    return "\n".join(["lp;miasto;dzial;kwota", *wiersze])


def main() -> int:
    """Zmierz każdy korpus i zwróć 1, gdy któryś przekracza próg."""
    parser = argparse.ArgumentParser(description="Progi czasu i pamięci.")
    parser.add_argument("--ner", action="store_true", help="ze strażnikiem spaCy")
    ner = parser.parse_args().ner
    a = anonimizator(ner)
    teksty = korpusy()
    wzorcowy = teksty["umowa"]
    a.anonymize_sync(teksty["czat"])
    zle = 0
    if not ner:
        teksty["tabela CSV"] = teksty["czytanie tabel"] = tabela()
    for nazwa, tekst in teksty.items():
        if nazwa == "cv+zalacznik":  # umowa cztery razy; nic nowego nie mówi
            continue
        krotnosci = []
        zadanie: Callable[[str], object] = fields if nazwa == "czytanie tabel" else a.anonymize_sync
        for _ in range(3 if ner else 9 if len(tekst) < 20_000 else 5):
            przed = praca(wzorcowy)
            _matching.forget()
            start = time.perf_counter()
            zadanie(tekst)
            trwalo = time.perf_counter() - start
            krotnosci.append(trwalo / min(przed, praca(wzorcowy)))
        czas = min(krotnosci)
        _matching.forget()
        tracemalloc.start()
        zadanie(tekst)
        pamiec = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        progi = WZORZEC[ner].get(nazwa)
        ok = progi is None or (
            czas <= progi[0] * ZAPAS_CZASU and pamiec <= progi[1] * ZAPAS_PAMIECI + 0.1
        )
        zle += not ok
        opis = "brak wzorca" if progi is None else f"wzorzec {progi[0]:.2f} i {progi[1]:.1f} MB"
        print(f"{'ok ' if ok else 'ZLE'} {nazwa}: {czas:.2f} x praca, {pamiec:.1f} MB ({opis})")
    return 1 if zle else 0


if __name__ == "__main__":
    sys.exit(main())
