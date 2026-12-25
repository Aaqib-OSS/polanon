"""A190: a value the code of a formula puts together from pieces is masked in it."""

from __future__ import annotations

import pytest

from polanon import Anonymizer, default_guards
from polanon.docs import mask_file

pytest.importorskip("openpyxl")


@pytest.fixture(scope="module")
def anonymizer():
    return Anonymizer(default_guards(with_ner=False))


@pytest.mark.parametrize(
    ("formula", "masked"),
    [
        ('="508"&"101"&"12354"', '="<PESEL_1>"&""&""'),
        ("=508&101 & 12354", '="<PESEL_1>"&"" & ""'),
        ('=CONCATENATE(B1,"508","101","12354")', '=CONCATENATE(B1,"<PESEL_1>","","")'),
        ('=CONCATENATE("508"&"101",("12354"))&"!"', '=CONCATENATE("<PESEL_1>"&"",(""))&"!"'),
        ('=_xlfn.CONCAT("508","101","12354")', '=_xlfn.CONCAT("<PESEL_1>","","")'),
        ('=_xlfn.TEXTJOIN("",1,"508","101","12354")', '=_xlfn.TEXTJOIN("",1,"<PESEL_1>","","")'),
        ('=_xlfn.TEXTJOIN("-",1,"601","234","567")', '=_xlfn.TEXTJOIN("-",1,"<TELEFON_1>","","")'),
        ('="Konto: "&"61"&"1090101400"&"00071219812874"', '="Konto: "&"<IBAN_1>"&""&""'),
        ('="50"&"810112354"', '="<PESEL_1>"&""'),
        ('="Jan "&"Kowalski"', '="<OSOBA_1>"&""'),
    ],
)  # fmt: skip
def test_a190_a_value_a_formula_puts_together_is_masked(tmp_path, anonymizer, formula, masked):
    assert _formula_masked(tmp_path, anonymizer, formula) == masked


@pytest.mark.parametrize(
    ("formula", "masked"),
    [
        # Put together, neither rule would find its own.
        ('="Jan Kowalski"&"50810112354"', '="<OSOBA_1>"&"<PESEL_1>"'),
        ('="601234567"&"50810112354"', '="<TELEFON_1>"&"<PESEL_1>"'),
        ('=IF(B1="tak","50810112354","508")', '=IF(B1="tak","<PESEL_1>","508")'),
        # What is not put together: arguments of another function, a cell between, a product.
        ('=IF(B1,"508101","12354")', None),
        ('="508"&B1&"10112354"', None),
        ('=5*508&"10112354"', None),
        ('=_xlfn.TEXTJOIN(B1,TRUE,"508","101","12354")', None),
        ("=SUM(508,101,12354)", None),
        ('="Suma: "&B1&" zł"&"!"', None),
    ],
)
def test_a190_texts_apart_are_read_apart(tmp_path, anonymizer, formula, masked):
    assert _formula_masked(tmp_path, anonymizer, formula) == (masked or formula)


def _formula_masked(tmp_path, anonymizer, formula):
    from openpyxl import Workbook, load_workbook

    source, target = tmp_path / "a.xlsx", tmp_path / "b.xlsx"
    book = Workbook()
    book.active["A1"] = formula
    book.save(str(source))
    mask_file(source, target, anonymizer)
    return load_workbook(str(target)).active["A1"].value
