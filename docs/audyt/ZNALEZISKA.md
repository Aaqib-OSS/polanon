# Znaleziska audytu polanon 0.5.2

Format: `ID | tytuł | waga | plik:linia | etykieta dowodu | jak sprawdzić`.

Waga: **A** - wyciek danych, błędne odtworzenie albo awaria w zwykłym użyciu; **B** - realny problem
w określonych warunkach; **C** - drobne ryzyko, niespójność dokumentacji, dług.

## R01 - mapa kodu

R01 nie szukała błędów systematycznie; to rzeczy zauważone przy inwentaryzacji i potwierdzone.

A01 | Bramka przekazuje dostawcy nieznane sobie nagłówki klienta, w tym `X-Forwarded-For`, `X-Real-IP`, `Forwarded` i własne (np. `X-User-Email`), bez maskowania i bez słowa o tym w dokumentacji; za reverse proxy dostawca poznaje IP użytkownika | B | polanon/gateway/app.py:66, polanon/gateway/app.py:694 | [odtworzone] | wywołać `Gateway` z `httpx.MockTransport`, wysłać te nagłówki do `/v1/chat/completions` i obejrzeć `request.headers`: wszystkie cztery doszły
A02 | Ostatnia kontrola `_check` (`leaked_tokens`) działa na pętli zdarzeń, nie w wątku, także przy `--workers`; na ten czas stają wszystkie strumienie. README pisze, że przy `--workers` proces bramki dalej obsługuje strumienie | B | polanon/gateway/app.py:668 | [odtworzone] | zadanie `asyncio` budzące się co 5 ms obok wywołania z treścią 200 tys. znaków: przerwa 183 ms; 600 tys. znaków: 573 ms (sama kontrola 536 ms); rośnie liniowo, a limit treści to 10 MB
A03 | Sprzeczne obietnice o wątkach: docstring `Anonymizer` pozwala dzielić instancję między wątki, a README i bramka piszą, że model spaCy nie jest bezpiecznie współdzielony; w próbie różnic nie było, więc do poprawy jest co najmniej dokumentacja | C | polanon/__init__.py:328, polanon/gateway/app.py:259, README.md:678 | [z kodu] | porównać trzy miejsca; próba: 8 wątków, `cache_texts=0`, 1320 maskowań, 0 różnic, 0 wyjątków (nie dowodzi bezpieczeństwa)
A04 | `forget()` nie czyści bufora `_forms` w `output_sweep`, więc nazwiska z mapowania zostają w pamięci procesu po `sweep()` (do 4096 osób), wbrew docstringowi `forget()`; bramka `sweep()` nie woła, dotyczy to aplikacji używających biblioteki | C | polanon/output_sweep.py:79, polanon/_matching.py:486 | [odtworzone] | `a.sweep("... Jana Kowalskiego", mapping); _matching.forget(); output_sweep._forms.cache_info()` daje `currsize=1`
A05 | Czytanie PDF na stałe ustawia globalny logger `pypdf` na ERROR, także dla reszty aplikacji, która używa pypdf | C | polanon/docs/extract.py:294 | [odtworzone] | `logging.getLogger("pypdf").level` przed `extract_text("a.pdf")`: 0, po: 40
A06 | `--mapping` i `--report` zapisują plik w miejscu (`O_TRUNC`), więc nieudany zapis niszczy poprzednie mapowanie; plik klucza zapisuje się atomowo | C | polanon/__main__.py:737 | [odtworzone] | istniejący `m.json`, potem `ulimit -f 0; polanon --mapping m.json "..."`: plik ma 0 bajtów
A07 | Extra `docs` nie deklaruje `lxml`, które `_docx.py` importuje wprost; działa tylko dlatego, że wymaga go python-docx | C | polanon/docs/_docx.py:87, pyproject.toml | [policzone] | `importlib.metadata.requires("polanon")` i `requires("python-docx")`
A08 | README (obie wersje) nie wymienia części opcji bramki: `--rules-only`, `--max-body-mb`, `--timeout`, `--port`, `--spacy-model`, `--no-well-known-names`, ani 19 z 34 nazw typów przyjmowanych przez `--skip` i `enabled`; pełną listę typów podaje dopiero komunikat błędu `--skip` | C | README.md:572, README.md:816 | [policzone] | porównać flagi z `python -m polanon.gateway -h` i klucze `ENTITY_TYPES` z treścią README
