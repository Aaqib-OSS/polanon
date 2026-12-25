"""Words that fill the cell beside a first name in a table and are nobody's surname there.

"| Szczepan | Żółw |" and "| Szczepan | Radom |" look the same, so the name guard tells a surname
from a town, a department, a trade or a remark by this list and by the endings such words have.
Folded: lowercase, without Polish letters.
"""

#: Polish towns, the larger ones and those whose names could be surnames.
TOWNS = """
bartoszyce bedzin belchatow biala bialystok bielsko bielsko-biala bochnia boleslawiec brzeg brzesko
busko bydgoszcz bytom chelm chrzanow ciechanow cieszyn czeladz czestochowa debica dzierzoniow elblag
elk garwolin gdynia gliwice gniezno gorlice gorzow gostyn grodzisk grojec grudziadz ilawa inowroclaw
jaroslaw jaslo jastrzebie jaworzno jelcz kalisz kartuzy katowice kielce klodzko kluczbork knurow
kolo kolobrzeg konin koszalin krakow krasnik krosno krotoszyn kutno kwidzyn legionowo legnica leszno
lodz lomza lowicz lubin lublin lubon lukow malbork mielec minsk mlawa myslenice naklo nysa olawa
olesnica olkusz olsztyn opoczno opole ostroda ostroleka ostrow oswiecim otwock pabianice piaseczno
piekary pila piotrkow plock plonsk police poznan pruszcz pruszkow przemysl przeworsk pszczyna pulawy
pultusk raciborz radom radomsko rawicz ropczyce rumia rybnik rzeszow sandomierz sanok siedlce
sieradz skawina skierniewice slupsk sochaczew sopot sosnowiec starachowice stargard suwalki swidnica
swidnik swidwin swiebodzin swiecie swinoujscie szczecin szczecinek szczytno tarnobrzeg tarnow tczew
tomaszow torun trzebinia turek tychy ustka walbrzych walcz warszawa wejherowo wieliczka wielun
wolomin wroclaw wrzesnia wyszkow zabki zabrze zakopane zamosc zary zawiercie zgierz zgorzelec zory
zyrardow zywiec
"""

#: Capitals and countries.
ABROAD = """
amsterdam anglia ateny austria belgia berlin bialorus bruksela budapeszt chiny czechy dania drezno
dublin estonia finlandia francja grecja hamburg hiszpania holandia irlandia japonia kanada kijow
kopenhaga lipsk litwa lizbona londyn lotwa luksemburg lwow madryt mediolan monachium moskwa niemcy
norwegia oslo paryz polska portugalia praga rosja rumunia rzym slowacja slowenia sztokholm
szwajcaria szwecja turcja ukraina usa wegry wieden wilno wlochy zurych
"""

#: Departments of a company.
DEPARTMENTS = """
analiza analizy audyt bhp biuro centrala dostawy dyrekcja eksport export finanse gastronomia handel
import instalacje inwestycje jakosc kadry kasa kuchnia logistyka magazyn marketing nadzor obsluga
ochrona oddzial personel place prawny prawo produkcja projekty przetargi recepcja reklama rozwoj
sekretariat serwis sklep sprzedaz szkolenia techniczny transport utrzymanie warsztat zakupy
zaopatrzenie zarzad
"""

#: Trades and posts.
TRADES = """
admin analityk architekt asystent asystentka brygadzista developer doradca handlowiec informatyk
inzynier junior kasjer kasjerka konsultant kucharka lekarz magazynier majster manager menedzer
monter nauczyciel nauczycielka operator opiekun pielegniarka praktykant programista projektant
przedstawiciel recepcjonistka sekretarka senior specjalista spedytor sprzedawca stazysta tester
tokarz trener wlasciciel
"""

#: Statuses, remarks, kinship and the calendar.
REMARKS = """
aktywna aktywny anulowano brak chora choroba chory cito czerwiec czwartek delegacja gosc gotowe
grudzien inne jutro klient kobieta kwiecien lipiec listopad luty maj mama marzec maz mezczyzna nie
nieaktywny niedziela nieobecna nieobecny niski nowa nowy obecna obecny odmowa ojciec oplacone
partner pazdziernik piatek pilne poniedzialek potwierdzone rano razem sierpien siostra sobota sroda
stala staly styczen suma syn tak tata umowa urlop wieczorem wolne wrzesien wtorek wyslane wysoki
zalegle zaliczone zatwierdzone zdalnie zlecenie zona
"""
