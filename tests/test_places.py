"""A town's name in its cases: one town, however a court's or an office's name declines it.

Only the names of towns are written here, and a town identifies nobody on its own.
"""

import pytest

from polanon._places import same_town


@pytest.mark.parametrize(
    ("written", "known"),
    [
        ("Rumi", "Rumia"),  # an office's genitive and an address's nominative
        ("Rumią", "Rumia"),
        ("Gdyni", "Gdynia"),
        ("Warszawie", "Warszawa"),
        ("Redzie", "Reda"),
        ("Ostrołęce", "Ostrołęka"),
        ("Pile", "Piła"),
        ("Wejherowie", "Wejherowo"),  # a court's locative
        ("Wejherowa", "Wejherowo"),
        ("Kłodzku", "Kłodzko"),
        ("Kole", "Koło"),
        ("Gnieźnie", "Gniezno"),
        ("Opolu", "Opole"),
        ("Krakowie", "Kraków"),
        ("Rzeszowie", "Rzeszów"),
        ("Gdańsku", "Gdańsk"),
        ("Elblągu", "Elbląg"),
        ("Sopocie", "Sopot"),
        ("Sopotu", "Sopot"),
        ("Wrocławiu", "Wrocław"),
        ("Toruniu", "Toruń"),
        ("Radomiu", "Radom"),
        ("Zamościu", "Zamość"),
        ("Bolesławcu", "Bolesławiec"),
        ("Mielcu", "Mielec"),
        ("Łodzi", "Łódź"),
        ("Bydgoszczy", "Bydgoszcz"),
        ("Kartuzach", "Kartuzy"),
        ("Suwałkach", "Suwałki"),
        ("Kielcach", "Kielce"),
        ("Zakopanem", "Zakopane"),
        ("Białymstoku", "Białystok"),
        ("Nowym Sączu", "Nowy Sącz"),
        ("Nowym Targu", "Nowy Targ"),
        ("Zielonej Górze", "Zielona Góra"),
        ("Stalowej Woli", "Stalowa Wola"),
        ("Nowej Soli", "Nowa Sól"),
        ("Nowym Mieście Lubawskim", "Nowe Miasto Lubawskie"),
        ("Gorzowie Wielkopolskim", "Gorzów Wielkopolski"),
        ("Ostrowie Mazowieckiej", "Ostrów Mazowiecka"),
        ("Bielsku-Białej", "Bielsko-Biała"),
        ("Kędzierzynie-Koźlu", "Kędzierzyn-Koźle"),
        ("Krakowa", "Krakowie"),  # two cases, neither the nominative
        ("Nowego Sącza", "Nowym Sączu"),
        ("Kłodawa", "Kłodawie"),  # an office's nominative, "Urząd Gminy Kłodawa"
        ("Rumi", "Rumi"),
    ],
)
def test_a_town_in_another_case_is_the_same_town(written, known):
    assert same_town(written, known)


@pytest.mark.parametrize(
    ("written", "known"),
    [
        ("Wejherowie", "Rumia"),
        ("Wejherowie", "Wieliczka"),
        ("Słupcy", "Słupsk"),  # alike in spelling, of another stem
        ("Lublińcu", "Lublin"),
        ("Chełmnie", "Chełm"),
        ("Tuchowie", "Tuchola"),
        ("Głogówku", "Głogów"),
        ("Krakowcu", "Kraków"),
        ("Żarowie", "Żary"),
        ("Rumunii", "Rumia"),
        ("Brzegu Dolnym", "Brzeg"),  # a town of more words is another town
        ("Opolu Lubelskim", "Opole"),
        ("Rudzie Śląskiej", "Ruda"),
        ("Brzegu", "Brzeg Dolny"),
        ("Jeleniej Górze", "Zielona Góra"),
        ("Nowym Targu", "Nowy Sącz"),
    ],
)
def test_another_town_is_not_taken_for_it(written, known):
    assert not same_town(written, known)


def test_only_a_district_follows_the_town_after_a_hyphen():
    assert same_town("Krakowa-Śródmieścia", "Kraków")
    assert same_town("Gdańsk-Północ", "Gdańsk")
    assert not same_town("Gdańsku Północnym", "Gdańsk")
    assert not same_town("Krakowie", "Kraków-Śródmieście")


def test_letter_case_and_polish_letters_do_not_matter():
    assert same_town("WEJHEROWIE", "Wejherowo")
    assert same_town("Lodzi", "Łódź")
    assert same_town("Łodzi", "Lodz")
    assert same_town("Torunia", "Torun")


def test_the_capital_s_abbreviation_and_an_abbreviated_region_are_read():
    assert same_town("m.st. Warszawy", "Warszawa")
    assert same_town("m. st. Warszawy", "Warszawa")
    assert same_town("Gorzowie Wlkp.", "Gorzów Wielkopolski")
    assert same_town("Gorzowie Wielkopolskim", "Gorzów Wlkp.")
    assert not same_town("Gorzowie Wlkp.", "Gorzów Śląski")


@pytest.mark.parametrize(("written", "known"), [("Rumi", "84-230 Rumia"), ("Rumi", ""), ("", "")])
def test_a_value_with_a_digit_or_no_word_names_no_town(written, known):
    assert not same_town(written, known)
