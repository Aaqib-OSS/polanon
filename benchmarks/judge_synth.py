"""Invented Polish documents full of numbers that identify no one: negatives for the judges.

OpenPII, which the judges learn from, annotates nearly every number in its texts: a PESEL, a
phone, a card. So the judges learned that a number is a leak. On documents full of numbers that
identify no one they then raise false alarms by the dozen: invoice and order numbers, case
signatures, serials, product codes, standards, dates and amounts.

This writes invented documents of that kind, with invented personal data in them as well: an
invoice, a KPiR ledger, an order, an official letter, a service report, a catalogue, minutes and
an IT ticket.

- Each is masked with ``default_guards()`` and recorded in judge_data.py's format, as the public
  texts are.
- The personal data polanon leaves in the clear are the leaks. A finding over any of the numbers
  is a false alarm.
- The source is ``synth``, in parts ``train`` and ``dev``, never ``test``.

Every name, company, address and number is made up here. Bare ten- and eleven-digit numbers are
left out on purpose. OpenPII calls such a number with a wrong checksum a PESEL or a NIP, and
pl-pii-bench calls it harmless, so a negative in either direction would teach a contradiction.

    python benchmarks/judge_synth.py               # ~/.cache/polanon/judge/synth.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from judge_data import Value, record, summary

from polanon import Anonymizer, default_guards

SEED = 2026

FIRST_M = (
    "Adam", "Bartosz", "Damian", "Grzegorz", "Jakub", "Kamil", "Krzysztof", "Łukasz", "Marek",
    "Michał", "Paweł", "Piotr", "Rafał", "Sławomir", "Tomasz", "Wojciech", "Zbigniew", "Dariusz",
)  # fmt: skip
FIRST_F = (
    "Agnieszka", "Anna", "Beata", "Dorota", "Ewa", "Grażyna", "Joanna", "Katarzyna", "Magdalena",
    "Małgorzata", "Monika", "Natalia", "Renata", "Sylwia", "Urszula", "Weronika", "Zofia", "Iwona",
)  # fmt: skip
#: Surnames as (man, woman).
SURNAMES = (
    ("Nowak", "Nowak"), ("Kowalski", "Kowalska"), ("Wiśniewski", "Wiśniewska"),
    ("Wójcik", "Wójcik"), ("Kamiński", "Kamińska"), ("Lewandowski", "Lewandowska"),
    ("Zieliński", "Zielińska"), ("Szymański", "Szymańska"), ("Dąbrowski", "Dąbrowska"),
    ("Kozłowski", "Kozłowska"), ("Mazur", "Mazur"), ("Krawczyk", "Krawczyk"),
    ("Piątek", "Piątek"), ("Grabowski", "Grabowska"), ("Pawlak", "Pawlak"),
    ("Michalski", "Michalska"), ("Zając", "Zając"), ("Wróbel", "Wróbel"),
    ("Jabłoński", "Jabłońska"), ("Majewski", "Majewska"), ("Olszewski", "Olszewska"),
    ("Stępień", "Stępień"), ("Malinowski", "Malinowska"), ("Jaworski", "Jaworska"),
    ("Adamczyk", "Adamczyk"), ("Dudek", "Dudek"), ("Nowicki", "Nowicka"), ("Pietrzak", "Pietrzak"),
    ("Wieczorek", "Wieczorek"), ("Sikora", "Sikora"), ("Baran", "Baran"),
    ("Szewczyk", "Szewczyk"), ("Tomaszewski", "Tomaszewska"),
)  # fmt: skip
COMPANY_STEMS = (
    "Mewa", "Polbud", "Agrokraj", "Techmar", "Elbud", "Drewnex", "Instalpol", "Transkom",
    "Metalplast", "Budomex", "Optiflow", "Ekoterm", "Hydrotech", "Novalux", "Ferrocon", "Biurmax",
    "Sanpol", "Graniteks", "Automax", "Delta-Serwis", "Zielony Dom", "Złoty Kłos", "Pod Lipą",
)  # fmt: skip
COMPANY_KINDS = (
    "Sp. z o.o.", "S.A.", "Sp. j.", "s.c.", "Sp. z o.o. Sp. k.", "", "Hurtownia", "P.H.U.", "F.H.",
)  # fmt: skip
CITIES = (
    "Poznań", "Kalisz", "Rzeszów", "Lublin", "Olsztyn", "Opole", "Toruń", "Gniezno", "Piła",
    "Leszno", "Tarnów", "Nowy Sącz", "Siedlce", "Ełk", "Zamość", "Kielce", "Płock", "Konin",
)  # fmt: skip
STREETS = (
    "Polna", "Długa", "Krótka", "Leśna", "Ogrodowa", "Lipowa", "Słoneczna", "Kwiatowa",
    "Szkolna", "Kościuszki", "Mickiewicza", "Sienkiewicza", "Kolejowa", "Przemysłowa", "Wiejska",
)  # fmt: skip
PRODUCTS = (
    "Śruba M8x40 ocynk", "Kabel YDY 3x2,5", "Farba akrylowa biała 10 l", "Rura PP 32 mm",
    "Papier ksero A4 80 g", "Toner TN-2421", "Zawór kulowy 1/2\"", "Panel podłogowy dąb",
    "Uszczelka EPDM 20 mm", "Klej montażowy 310 ml", "Wkręt 4x50 TX20", "Rękawice nitrylowe M",
    "Filtr powietrza HEPA", "Akumulator 12 V 7 Ah", "Przełącznik 24-portowy", "Taśma pakowa 48 mm",
)  # fmt: skip
DEVICES = ("sprężarka", "pompa ciepła", "drukarka", "falownik", "zasilacz UPS")
DEPARTMENTS = ("WK", "OR", "GN", "SO", "ZP", "KA", "BA", "IR", "OŚ", "RG")
COURT_KINDS = ("C", "Ns", "K", "Co", "Nc", "U", "P", "Ga", "GC", "W")
ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "IX", "XII")
MONTHS = (
    "stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca", "lipca", "sierpnia",
    "września", "października", "listopada", "grudnia",
)  # fmt: skip


class Doc:
    """A document built piece by piece; the personal data in it are kept as values."""

    def __init__(self) -> None:
        """Start empty."""
        self.parts: list[str] = []
        self.values: list[Value] = []
        self.size = 0

    def add(self, text: str) -> Doc:
        """Append text that names no one."""
        self.parts.append(text)
        self.size += len(text)
        return self

    def pii(self, text: str, kind: str, checksum: str | None = None) -> Doc:
        """Append a piece of personal data, recorded as a value polanon should mask."""
        start = self.size
        self.add(text)
        self.values.append(Value(start, self.size, kind, "leak", checksum))
        return self

    def text(self) -> str:
        """The document as one string."""
        return "".join(self.parts)


# ---------- invented personal data ----------


def person(rng: random.Random, doc: Doc) -> Doc:
    """A first name and a surname, man or woman."""
    woman = rng.random() < 0.5
    first = rng.choice(FIRST_F if woman else FIRST_M)
    last = rng.choice(SURNAMES)[1 if woman else 0]
    return doc.pii(f"{first} {last}", "PERSON")


def company(rng: random.Random, doc: Doc) -> Doc:
    """A company name, with or without its legal form."""
    stem = rng.choice(COMPANY_STEMS)
    kind = rng.choice(COMPANY_KINDS)
    if kind in ("Hurtownia", "P.H.U.", "F.H."):
        return doc.pii(f"{kind} {stem}", "ORG")
    return doc.pii(f"{stem} {kind}".strip(), "ORG")


def address(rng: random.Random, doc: Doc) -> Doc:
    """A street with a number, a postal code and a town."""
    doc.add("ul. ").pii(f"{rng.choice(STREETS)} {rng.randint(1, 140)}", "ADDRESS")
    if rng.random() < 0.3:
        doc.add(f"/{rng.randint(1, 60)}")
    doc.add(", ").pii(f"{rng.randint(10, 99)}-{rng.randint(100, 999)}", "POSTAL_CODE").add(" ")
    return doc.pii(rng.choice(CITIES), "LOCATION")


def phone(rng: random.Random, doc: Doc) -> Doc:
    """A mobile number, grouped in threes."""
    head = f"{rng.choice('5678')}{rng.randint(0, 99):02d}"
    digits = f"{head} {rng.randint(0, 999):03d} {rng.randint(0, 999):03d}"
    return doc.pii(digits, "PHONE")


def nip(rng: random.Random) -> str:
    """A NIP with a valid checksum, written with dashes."""
    weights = (6, 5, 7, 2, 3, 4, 5, 6, 7)
    while True:
        digits = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(8)]
        check = sum(w * d for w, d in zip(weights, digits, strict=True)) % 11
        if check < 10:
            s = "".join(map(str, digits)) + str(check)
            return f"{s[:3]}-{s[3:6]}-{s[6:8]}-{s[8:]}"


def email(rng: random.Random, doc: Doc) -> Doc:
    """An address in an invented domain."""
    first = rng.choice(FIRST_F + FIRST_M).lower()
    last = rng.choice(SURNAMES)[0].lower()
    plain = str.maketrans("ąćęłńóśźż", "acelnoszz")
    local = f"{first}.{last}".translate(plain)
    domain = rng.choice(("przyklad.pl", "firma-testowa.pl", "biuro-wzor.pl"))
    return doc.pii(f"{local}@{domain}", "EMAIL")


# ---------- numbers that identify no one ----------


def year(rng: random.Random) -> int:
    """A recent year."""
    return rng.randint(2019, 2026)


def date(rng: random.Random) -> str:
    """A date in one of the shapes Polish documents use."""
    d, m, y = rng.randint(1, 28), rng.randint(1, 12), year(rng)
    shape = rng.randrange(4)
    if shape == 0:
        return f"{d:02d}.{m:02d}.{y}"
    if shape == 1:
        return f"{y}-{m:02d}-{d:02d}"
    if shape == 2:
        return f"{d} {MONTHS[m - 1]} {y} r."
    return f"{d:02d}/{m:02d}/{y}"


def amount(rng: random.Random) -> str:
    """A sum of money, with or without thousands grouped."""
    value = rng.choice((rng.uniform(5, 999), rng.uniform(1000, 99999)))
    whole, cents = int(value), round((value % 1) * 100) % 100
    grouped = f"{whole:,}".replace(",", " ") if rng.random() < 0.7 else str(whole)
    return f"{grouped},{cents:02d} {rng.choice(('zł', 'PLN', 'zł', 'EUR'))}"


def invoice_no(rng: random.Random) -> str:
    """An invoice number."""
    n, m, y = rng.randint(1, 3999), rng.randint(1, 12), year(rng)
    return rng.choice(
        (f"FV/{y}/{m:02d}/{n:04d}", f"F/{n}/{y}", f"FA {n}/{m:02d}/{y}", f"{n}/{m:02d}/{y}/FV")
    )


def order_no(rng: random.Random) -> str:
    """An order number."""
    n, y = rng.randint(1, 99999), year(rng)
    return rng.choice((f"ZAM-{y}-{n:05d}", f"ZK/{n}/{y}", f"PO-{n:06d}", f"ZO {n}/{y}"))


def warehouse_no(rng: random.Random) -> str:
    """A warehouse document's number (WZ, PZ, MM, RW)."""
    n, m, y = rng.randint(1, 999), rng.randint(1, 12), year(rng)
    return rng.choice((f"WZ {n}/{m:02d}/{y}", f"PZ/{y}/{n:04d}", f"MM {n}/{y}", f"RW-{y}-{n:03d}"))


def case_no(rng: random.Random) -> str:
    """An office's case mark (JRWA) or a court's file signature."""
    if rng.random() < 0.6:
        dept = rng.choice(DEPARTMENTS)
        return f"{dept}.{rng.randint(1000, 9999)}.{rng.randint(1, 999)}.{year(rng)}"
    yy = year(rng) % 100
    return f"{rng.choice(ROMAN)} {rng.choice(COURT_KINDS)} {rng.randint(1, 4999)}/{yy:02d}"


def serial(rng: random.Random) -> str:
    """A device's serial or model number."""
    letters = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXZ") for _ in range(rng.randint(2, 3)))
    return rng.choice(
        (
            f"{letters}{rng.randint(1000, 99999)}-{rng.randint(10, 999)}",
            f"{letters}-{rng.randint(10, 99)}{rng.randint(1000, 9999)}",
            f"{rng.randint(10, 99)}{letters}{rng.randint(10000, 999999)}",
        )
    )


def part_no(rng: random.Random) -> str:
    """A spare part's number."""
    return rng.choice(
        (
            f"{rng.randint(1000, 9999)}-{rng.randint(100, 999)}",
            f"P/N {rng.randint(100, 999)}.{rng.randint(1000, 9999)}.{rng.randint(10, 99)}",
            f"{rng.choice('ABCDKMRSTX')}{rng.randint(100, 999)}-{rng.randint(10, 99)}",
        )
    )


def ean13(rng: random.Random) -> str:
    """A barcode with a valid check digit, beginning with Poland's prefix."""
    digits = [5, 9, 0] + [rng.randint(0, 9) for _ in range(9)]
    total = sum(d * (3 if i % 2 else 1) for i, d in enumerate(digits))
    return "".join(map(str, digits)) + str((10 - total % 10) % 10)


def sku(rng: random.Random) -> str:
    """A shop's own product index."""
    prefix = rng.choice(("SKU", "IDX", "KAT", "ART"))
    return f"{prefix}-{rng.randint(10000, 99999)}"


def standard(rng: random.Random) -> str:
    """A Polish or international standard."""
    return rng.choice(
        (
            f"PN-EN ISO {rng.randint(1000, 29999)}:{year(rng) - rng.randint(0, 15)}",
            f"PN-EN {rng.randint(100, 9999)}-{rng.randint(1, 9)}:{rng.randint(2005, 2024)}",
            f"ISO/IEC {rng.randint(1000, 29999)}:{rng.randint(2013, 2024)}",
            f"PN-B-{rng.randint(10000, 99999)}:{rng.randint(1999, 2020)}",
        )
    )


def room(rng: random.Random) -> str:
    """A room, a building or a shelf."""
    return rng.choice(
        (
            f"sala {rng.randint(0, 4)}.{rng.randint(1, 40):02d}",
            f"pok. {rng.randint(1, 450)}",
            f"budynek {rng.choice('ABCDE')}{rng.randint(1, 9)}",
            f"regał {rng.choice('ABCDEFGH')}-{rng.randint(1, 30):02d}-{rng.randint(1, 9):02d}",
        )
    )


def legal_ref(rng: random.Random) -> str:
    """A reference to a law or a regulation."""
    return rng.choice(
        (
            f"art. {rng.randint(1, 250)} § {rng.randint(1, 4)} k.p.a.",
            f"Dz.U. z {year(rng) - rng.randint(0, 6)} r. poz. {rng.randint(1, 2500)}",
            f"§ {rng.randint(1, 40)} ust. {rng.randint(1, 9)} pkt {rng.randint(1, 12)}",
            f"art. {rng.randint(1, 99)} ust. {rng.randint(1, 5)} lit. {rng.choice('abcdef')} RODO",
        )
    )


def ticket(rng: random.Random) -> str:
    """A ticket or a task number."""
    y = year(rng)
    return rng.choice(
        (
            f"INC-{y}-{rng.randint(1, 99999):05d}",
            f"#{rng.randint(10000, 999999)}",
            f"REQ{rng.randint(100000, 999999)}",
        )
    )


def lot(rng: random.Random) -> str:
    """A production batch."""
    y = year(rng) % 100
    return rng.choice(
        (
            f"L{y:02d}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}{rng.randint(1, 9)}",
            f"LOT {y:02d}{rng.randint(1, 52):02d}-{rng.randint(1, 99):02d}",
        )
    )


def version(rng: random.Random) -> str:
    """A software version or build."""
    return rng.choice(
        (
            f"v{rng.randint(1, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 99)}",
            f"wersja {rng.randint(1, 12)}.{rng.randint(0, 9)}",
            f"build {rng.randint(1000, 29999)}",
        )
    )


def quantity(rng: random.Random) -> str:
    """An amount of goods."""
    return rng.choice(
        (
            f"{rng.randint(1, 500)} szt.",
            f"{rng.randint(1, 99)},{rng.randint(0, 9)} kg",
            f"{rng.randint(1, 40)} op.",
            f"{rng.randint(1, 200)} m",
        )
    )


# ---------- documents ----------


def party(rng: random.Random, doc: Doc, label: str) -> None:
    """A seller or buyer block: a company or a person, an address, sometimes a NIP and contacts."""
    doc.add(f"{label}: ")
    if rng.random() < 0.65:
        company(rng, doc)
    else:
        person(rng, doc)
    doc.add("\n")
    address(rng, doc)
    doc.add("\n")
    if rng.random() < 0.7:
        doc.add("NIP: ").pii(nip(rng), "NIP", "valid").add("\n")
    if rng.random() < 0.4:
        doc.add("tel. ")
        phone(rng, doc)
        doc.add("\n")
    if rng.random() < 0.3:
        doc.add("e-mail: ")
        email(rng, doc)
        doc.add("\n")


def invoice(rng: random.Random) -> Doc:
    """A VAT invoice: two parties, items with codes, sums and document numbers."""
    doc = Doc().add(f"FAKTURA VAT nr {invoice_no(rng)}\n")
    doc.add(f"Data wystawienia: {date(rng)}  Data sprzedaży: {date(rng)}\n")
    doc.add("Miejsce wystawienia: ").pii(rng.choice(CITIES), "LOCATION").add("\n\n")
    party(rng, doc, "Sprzedawca")
    doc.add("\n")
    party(rng, doc, "Nabywca")
    doc.add("\nLp. | Kod | Nazwa | Ilość | Cena netto | VAT | Wartość brutto\n")
    for i in range(1, rng.randint(2, 7) + 1):
        code = rng.choice((sku(rng), ean13(rng), part_no(rng)))
        doc.add(
            f"{i} | {code} | {rng.choice(PRODUCTS)} | {quantity(rng)} | {amount(rng)} | "
            f"{rng.choice(('23%', '8%', '5%', 'zw.'))} | {amount(rng)}\n"
        )
    doc.add(f"\nRazem do zapłaty: {amount(rng)}\n")
    doc.add(f"Termin płatności: {rng.choice((7, 14, 21, 30))} dni, do {date(rng)}\n")
    doc.add(f"Zamówienie: {order_no(rng)}, dokument {warehouse_no(rng)}\n")
    if rng.random() < 0.5:
        doc.add("Wystawił(a): ")
        person(rng, doc)
        doc.add("\n")
    return doc


def ledger(rng: random.Random) -> Doc:
    """A page of a KPiR ledger: dates, document numbers, contractors and sums."""
    doc = Doc().add(
        f"PODATKOWA KSIĘGA PRZYCHODÓW I ROZCHODÓW - {MONTHS[rng.randint(0, 11)]} {year(rng)}\n"
    )
    doc.add("Lp. | Data | Nr dowodu | Kontrahent | Opis | Przychód | Koszty\n")
    for i in range(1, rng.randint(4, 12) + 1):
        doc.add(f"{i} | {date(rng)} | {rng.choice((invoice_no(rng), warehouse_no(rng)))} | ")
        if rng.random() < 0.7:
            company(rng, doc)
        else:
            doc.add(rng.choice(("sprzedaż detaliczna", "paragon zbiorczy", "wyciąg bankowy")))
        description = rng.choice(
            (
                "zakup materiałów",
                "usługa transportowa",
                "sprzedaż towarów",
                "czynsz",
                "energia elektryczna",
                "usługa serwisowa",
            )
        )
        doc.add(
            f" | {description} | {amount(rng) if rng.random() < 0.5 else '-'} | {amount(rng)}\n"
        )
    doc.add(f"\nPodsumowanie strony: przychód {amount(rng)}, koszty {amount(rng)}\n")
    return doc


def order(rng: random.Random) -> Doc:
    """An order confirmation: items with indexes, barcodes, batches and places."""
    doc = Doc().add(f"Potwierdzenie zamówienia {order_no(rng)} z dnia {date(rng)}\n\n")
    doc.add("Dostawca: ")
    company(rng, doc)
    doc.add("\nOsoba kontaktowa: ")
    person(rng, doc)
    doc.add(", tel. ")
    phone(rng, doc)
    doc.add("\n\nPozycje:\n")
    for _ in range(rng.randint(2, 8)):
        doc.add(
            f"- {rng.choice(PRODUCTS)}, indeks {sku(rng)}, EAN {ean13(rng)}, {quantity(rng)}, "
            f"partia {lot(rng)}, lokalizacja {room(rng)}\n"
        )
    doc.add(f"\nPlanowana dostawa: {date(rng)}, dokument wydania {warehouse_no(rng)}.\n")
    doc.add(
        f"Warunki zgodnie z umową nr {rng.randint(1, 99)}/"
        f"{rng.choice(('ZP', 'DZ', 'HZ'))}/{year(rng)}.\n"
    )
    return doc


def letter(rng: random.Random) -> Doc:
    """An office's letter: case marks, file signatures, legal references, a date and a room."""
    doc = Doc().pii(rng.choice(CITIES), "LOCATION")
    doc.add(f", dnia {date(rng)}\n\nZnak sprawy: {case_no(rng)}\n")
    if rng.random() < 0.5:
        doc.add(f"Sygn. akt {case_no(rng)}\n")
    doc.add("\nPan(i)\n")
    person(rng, doc)
    doc.add("\n")
    address(rng, doc)
    doc.add("\n\nZAWIADOMIENIE\n\n")
    doc.add(
        f"Na podstawie {legal_ref(rng)} oraz {legal_ref(rng)} zawiadamiam, że w sprawie "
        f"o znaku {case_no(rng)} wyznaczono termin czynności na {date(rng)}, godz. "
        f"{rng.randint(8, 15)}:{rng.choice(('00', '15', '30', '45'))}, {room(rng)}.\n"
    )
    doc.add(
        f"Opłatę w wysokości {amount(rng)} należy uiścić w terminie {rng.choice((7, 14))} dni. "
        f"Pismo z dnia {date(rng)} pozostawiono bez rozpoznania ({legal_ref(rng)}).\n\n"
    )
    doc.add("Z up. Kierownika\n")
    if rng.random() < 0.6:
        person(rng, doc)
        doc.add("\n")
    return doc


def service_report(rng: random.Random) -> Doc:
    """A service report: models, serials, parts, batches, readings and standards."""
    doc = Doc().add(f"PROTOKÓŁ SERWISOWY nr {rng.randint(1, 999)}/{year(rng)}\n")
    doc.add(f"Zgłoszenie: {ticket(rng)}, data: {date(rng)}\n")
    doc.add("Klient: ")
    company(rng, doc)
    doc.add("\n\n")
    for _ in range(rng.randint(1, 4)):
        doc.add(
            f"Urządzenie: {rng.choice(DEVICES)} "
            f"model {serial(rng)}, nr seryjny {serial(rng)}, oprogramowanie {version(rng)}\n"
        )
        doc.add(
            f"Wymieniono: {part_no(rng)} ({rng.choice(PRODUCTS)}), partia {lot(rng)}. "
            f"Pomiar: {rng.randint(180, 250)} V, {rng.randint(1, 40)},{rng.randint(0, 9)} A, "
            f"{rng.randint(20, 90)}°C.\n"
        )
    doc.add(f"\nPrace wykonano zgodnie z {standard(rng)} i {standard(rng)}.\n")
    doc.add(f"Czas pracy: {rng.randint(1, 9)} h, dojazd {rng.randint(5, 150)} km.\n")
    doc.add("Serwisant: ")
    person(rng, doc)
    doc.add("\n")
    return doc


def catalogue(rng: random.Random) -> Doc:
    """A wholesale price list: indexes, barcodes, packages and prices."""
    doc = Doc().add(f"Cennik hurtowy obowiązujący od {date(rng)} ({version(rng)})\n\n")
    doc.add("Indeks | EAN | Nazwa | Opakowanie | Cena netto\n")
    for _ in range(rng.randint(5, 14)):
        doc.add(
            f"{sku(rng)} | {ean13(rng)} | {rng.choice(PRODUCTS)} | {quantity(rng)} | "
            f"{amount(rng)}\n"
        )
    doc.add(
        f"\nCeny nie obejmują VAT {rng.choice(('23%', '8%'))}. "
        f"Rabat {rng.randint(2, 15)}% od {amount(rng)}.\n"
    )
    if rng.random() < 0.4:
        doc.add("Dział handlowy: ")
        email(rng, doc)
        doc.add("\n")
    return doc


def minutes(rng: random.Random) -> Doc:
    """Meeting minutes: rooms, dates, task numbers and references."""
    doc = Doc().add(f"Protokół ze spotkania nr {rng.randint(1, 60)}/{year(rng)}\n")
    doc.add(f"Data: {date(rng)}, godz. {rng.randint(8, 16)}:00, miejsce: {room(rng)}\n")
    doc.add("Obecni: ")
    for i in range(rng.randint(2, 4)):
        if i:
            doc.add(", ")
        person(rng, doc)
    doc.add("\n\nPorządek obrad:\n")
    for i in range(1, rng.randint(3, 6) + 1):
        topic = rng.choice(
            (
                "budżet na rok",
                "harmonogram prac",
                "odbiór etapu",
                "zmiany w umowie",
                "audyt zgodności",
            )
        )
        doc.add(f"{i}. {topic} {year(rng)}, zadanie {ticket(rng)}, ref. {legal_ref(rng)}\n")
    doc.add(f"\nUstalenia: kolejne spotkanie {date(rng)}, {room(rng)}. Budżet {amount(rng)}.\n")
    return doc


def it_ticket(rng: random.Random) -> Doc:
    """An IT ticket: devices, ports, VLANs, versions, error codes and licences."""
    doc = Doc().add(f"Zgłoszenie {ticket(rng)} | priorytet P{rng.randint(1, 4)} | {date(rng)}\n")
    doc.add("Zgłaszający: ")
    person(rng, doc)
    doc.add("\n\n")
    doc.add(
        f"Przełącznik {serial(rng)} w {room(rng)}, port Gi1/0/{rng.randint(1, 48)}, "
        f"VLAN {rng.randint(2, 999)}. "
        f"Po aktualizacji do {version(rng)} błąd 0x{rng.randint(0, 0xFFFFFFF):08X}.\n"
    )
    doc.add(
        f"Licencja {sku(rng)}, ważna do {date(rng)}. Zamówienie części {part_no(rng)} "
        f"({order_no(rng)}). Powiązane: {ticket(rng)}, {ticket(rng)}.\n"
    )
    doc.add(f"Status: w realizacji, SLA {rng.randint(4, 72)} h.\n")
    return doc


KINDS = (invoice, ledger, order, letter, service_report, catalogue, minutes, it_ticket)


def main() -> int:
    """Write the invented documents, masked and recorded, and print their summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=Path.home() / ".cache/polanon/judge/synth.jsonl"
    )
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--dev", type=int, default=10, help="every Nth document goes to dev")
    args = parser.parse_args()

    rng = random.Random(SEED)  # noqa: S311 - invented data, not a secret
    anonymizer = Anonymizer(default_guards())
    lines: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index in range(args.count):
        make = KINDS[index % len(KINDS)]
        doc = make(rng)
        text = doc.text()
        part = "dev" if index % args.dev == 0 else "train"
        lines.append(
            record(
                "synth",
                part,
                f"{make.__name__}-{index}",
                text,
                doc.values,
                anonymizer.anonymize_sync(text),
            )
        )
        if (index + 1) % 500 == 0:
            print(f"{index + 1} documents, {time.perf_counter() - started:.0f} s", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as file:
        for line in lines:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"{len(lines)} documents written to {args.out}\n")
    summary(lines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
