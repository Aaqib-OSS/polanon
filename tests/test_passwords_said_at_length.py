"""Passwords a longer sentence gives: A185 of the audit. Invented data only."""

import pytest

from polanon import Anonymizer, default_guards

ANONYMIZER = Anonymizer(default_guards(with_ner=False))


def masked(text):
    result = ANONYMIZER.anonymize_sync(text)
    assert Anonymizer.restore(result.anonymized, result.mapping) == text
    return result.anonymized


@pytest.mark.parametrize(
    "before",
    [
        "Hasło tymczasowe do konta brzmi: ",
        "Hasło tymczasowe do konta brzmi ",
        "Hasło tymczasowe do konta brzmi następująco: ",
        "Nowe hasło do konta klienta w panelu brzmi: ",
        "Hasłem tymczasowym jest ",
        "Hasło startowe to ",
        "hasło tymczasowe ",
        "Hasło (tymczasowe): ",
        "Hasło do konta (tymczasowe): ",
        "Hasło tymczasowe do nowego konta: ",
        "Hasło do konta zostało zmienione na ",
        "Password for the account is: ",
        "Temporary password for your account: ",
        "Your password was changed to ",
    ],
)
@pytest.mark.parametrize("password", ["Zima2026!", "Zima#Lato"])
def test_a185_a_password_said_at_length_is_masked(before, password):
    assert masked(f"{before}{password}, zmień je.") == f"{before}<SEKRET_1>, zmień je."


@pytest.mark.parametrize(
    "text",
    [
        "Hasło należy zmienić na stronie: https://x.example/reset1",
        "Hasło ważne w systemie do dnia: 2026-05-31",
        "Hasło i numer zamówienia: ZAM/2026/15",
        "Hasło użytkownika tego konta jest 90-dniowe.",
        "Hasło użytkownika tego konta jest wymagane.",
        "Hasło tego roku naszej kampanii brzmi: Odwagi!",
        "Hasło (min. 8 znaków) wpisz niżej.",
        "hasło (tymczasowe) wygasa",
        "password for the app: process.env.DB_PASSWORD",
    ],
)
def test_a185_a_longer_sentence_about_a_password_stays(text):
    assert masked(text) == text


def test_a185_whom_to_ask_about_a_password_is_an_address():
    assert masked("Hasło wyślemy na adres: biuro1@x.example") == "Hasło wyślemy na adres: <EMAIL_1>"


# --- A289: "następująco" before the password was taken for it ---


@pytest.mark.parametrize(
    "before",
    [
        "Hasło brzmi następująco: ",
        "Hasło do konta klienta brzmi następująco: ",
        "Hasło do konta jest następujące: ",
    ],
)
def test_a289_the_word_before_the_password_is_not_it(before):
    assert masked(f"{before}Zima2026!") == f"{before}<SEKRET_1>"
