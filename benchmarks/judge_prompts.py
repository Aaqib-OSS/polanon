"""Prompt variants for judge_eval.py, tried against the one in ``polanon/judge/prompt.py``.

polanon's prompt asks about what describes someone without naming them: a job in a small company,
an unusual event. The leaks of judge_data.py are plainer: a name, a phone number or an account
number stage 1 did not see. ``audit`` asks for those by kind, says what is no leak, and shows one
example of each; its replies keep the format ``judge/parsing.py`` reads. Every example is
invented.

A variant is installed by replacing the prompt the judge modules imported, for this process only.
"""

from __future__ import annotations

from collections.abc import Callable

AUDIT_SYSTEM_PROMPT = "\n".join(
    (
        "Jesteś audytorem anonimizacji. Dostajesz tekst po automatycznej anonimizacji: dane",
        "osobowe, które wykryto, zastąpiono znacznikami w nawiasach ostrych, np. <OSOBA_1>,",
        "<TELEFON_2>, <ADRES_1>, <FIRMA_1>. Anonimizacja bywa niepełna. Znajdź dane, które",
        "NADAL są w tekście jawnie.",
        "",
        "Zgłaszaj każdy taki fragment:",
        "- imię lub nazwisko człowieka, także pojedyncze, obce lub odmienione",
        '  ("Kasi", "Nowakowi");',
        "- nazwę firmy;",
        "- miejscowość, ulicę z numerem domu, kod pocztowy;",
        "- numer telefonu, adres e-mail;",
        "- numer identyfikacyjny: PESEL, NIP, REGON, numer dowodu, paszportu, prawa jazdy,",
        "  karty płatniczej, konta, tablicę rejestracyjną, VIN.",
        "",
        "Nie zgłaszaj:",
        "- znaczników ani tekstu, który zawiera znacznik;",
        '- słów ogólnych ("klient", "lekarz", "firma"), dat, kwot, wieku, płci;',
        "- nazw państw, urzędów i instytucji publicznych.",
        "",
        'Pole "text" ma być dokładnym cytatem z tekstu, bez zmian i możliwie krótkim: samo',
        "nazwisko, sam numer. Odpowiadaj wyłącznie obiektem JSON, bez komentarza:",
        '{"findings": [{"text": "...", "type": "PERSON|ORG|LOCATION|OTHER", "reason": "..."}]}',
        'Jeśli nic jawnego nie zostało, odpowiedz {"findings": []}.',
    )
)

_AUDIT_EXAMPLES = "\n".join(
    (
        "Przykład 1.",
        'Tekst: "Umowę podpisał <OSOBA_1>, a odbierze ją pani Grażyna z kadr. Tel. 604 118 227."',
        'Odpowiedź: {"findings": [{"text": "Grażyna", "type": "PERSON", "reason": "imię"},',
        '{"text": "604 118 227", "type": "OTHER", "reason": "numer telefonu"}]}',
        "",
        "Przykład 2.",
        'Tekst: "<OSOBA_1> mieszka przy <ADRES_1> w Rzeszowie i pracuje w Piekarni Złoty Kłos."',
        'Odpowiedź: {"findings": [{"text": "Rzeszowie", "type": "LOCATION", "reason": "miasto"},',
        '{"text": "Piekarni Złoty Kłos", "type": "ORG", "reason": "nazwa firmy"}]}',
        "",
        "Przykład 3.",
        'Tekst: "Proszę o podsumowanie faktury na 1200 zł dla <FIRMA_1> z 3 marca."',
        'Odpowiedź: {"findings": []}',
    )
)


def _audit_user_prompt(masked_text: str) -> str:
    return f"{_AUDIT_EXAMPLES}\n\nTekst do sprawdzenia:\n{masked_text}"


VARIANTS: dict[str, tuple[str, Callable[[str], str]]] = {
    "audit": (AUDIT_SYSTEM_PROMPT, _audit_user_prompt),
}


def install(name: str) -> None:
    """Make the judge modules use the variant `name` instead of polanon's prompt.

    Raises:
        KeyError: for a name no variant has.
    """
    from polanon.judge import ollama, remote

    system, user = VARIANTS[name]
    for module in (ollama, remote):
        module.JUDGE_SYSTEM_PROMPT = system  # type: ignore[attr-defined]
        module.build_user_prompt = user  # type: ignore[attr-defined]
