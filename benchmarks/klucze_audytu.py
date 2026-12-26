"""Pomiar A228: co numer klienta i umowy pod kluczem kosztuje agenta. Bez sieci, dane zmyślone.

    python benchmarks/klucze_audytu.py [--pokaz]

Każdy wiersz JSON-u z `samples/keys` idzie przez turę jak wynik narzędzia: ile wartości wychodzi
jawnie, ile zbędnych masek dostają klucze techniczne i co wraca do narzędzia. `PYTHONPATH` wybiera
badany kod.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from polanon import Anonymizer, MaskedTurn, default_guards

DANE = Path(__file__).parent


def wiersze(nazwa: str) -> list[dict[str, Any]]:
    """Wiersze próbki, które są obiektami JSON-u."""
    tekst = (DANE / "samples" / "keys" / f"{nazwa}.txt").read_text(encoding="utf-8")
    return [json.loads(wiersz) for wiersz in tekst.splitlines() if wiersz.startswith("{")]


def pary(przed: Any, po: Any) -> Iterator[tuple[Any, Any]]:
    """Wartości obok siebie, także z zagnieżdżonych obiektów."""
    if isinstance(przed, dict):
        for klucz, wartosc in przed.items():
            yield from pary(wartosc, po[klucz])
    else:
        yield przed, po


def main() -> None:
    """Wypisz liczby dla obu próbek."""
    parser = argparse.ArgumentParser(description="Klucze klienta i umowy w turze (A228).")
    parser.add_argument("--pokaz", action="store_true", help="wypisz zamaskowane wiersze")
    pokaz = parser.parse_args().pokaz
    gold = json.loads((DANE / "gold" / "keys" / "klucze.json").read_text(encoding="utf-8"))
    wartosci = {wpis["value"] for wpis in gold["entities"]}
    anonimizator = Anonymizer(default_guards(with_ner=False))
    for nazwa, szukane in (("klucze", wartosci), ("klucze_techniczne", set[str]())):
        jawne = zamaskowane = zbedne = zgubione = liczby = 0
        for wiersz in wiersze(nazwa):
            tura = MaskedTurn(anonimizator)
            po = tura.mask_data(wiersz)
            wrocilo = tura.restore_data(po)
            if pokaz:
                print(json.dumps(po, ensure_ascii=False))
            for wartosc, maska in pary(wiersz, po):
                if str(wartosc) in szukane:
                    jawne += wartosc == maska
                    zamaskowane += wartosc != maska
                else:
                    zbedne += wartosc != maska
            for wartosc, z_powrotem in pary(wiersz, wrocilo):
                zgubione += str(wartosc) != str(z_powrotem)
                liczby += isinstance(wartosc, int) and isinstance(z_powrotem, str)
        print(
            f"{nazwa}: zamaskowane {zamaskowane}, jawne {jawne}, zbędne maski {zbedne}, "
            f"wróciło inne {zgubione}, liczba wróciła jako tekst {liczby}"
        )


if __name__ == "__main__":
    main()
