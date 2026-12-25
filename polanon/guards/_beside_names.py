"""Words that fill the cell beside a first name in a table and are nobody's surname there.

"| Szczepan | Żółw |" and "| Szczepan | Radom |" look the same, so the name guard tells a surname
from a town, a department, a trade or a remark by this list and by the endings such words have.
Folded: lowercase, without Polish letters.
"""

#: Polish towns: the seats of counties and the larger of the others.
TOWNS = """
aleksandrow augustow barlinek bartoszyce bedzin belchatow biala bialogard bialystok bielsk bielsko
bielsko-biala bilgoraj bochnia boleslawiec braniewo brodnica brzeg brzesko brzeziny brzozow busko
bydgoszcz bytom bytow chelm chelmno chodziez chojnice choszczno chrzanow ciechanow cieszyn czarnkow
czeladz czestochowa czluchow debica deblin dzialdowo dzierzoniow elblag elk garwolin gdynia gizycko
gliwice glogow glubczyce gniezno goldap goleniow gorlice gorzow gostyn gostynin grajewo grodzisk
grojec grudziadz gryfice gryfino hajnowka hrubieszow ilawa inowroclaw janow jarocin jaroslaw jaslo
jastrzebie jawor jaworzno jelcz kalisz karpacz kartuzy katowice kepno ketrzyn kielce klobuck klodzko
kluczbork knurow kolbuszowa kolno kolo kolobrzeg konin konskie koscian koscierzyna koszalin
kozienice krakow krapkowice krasnik krasnystaw krosno krotoszyn krynica kudowa kutno kwidzyn lancut
lask leba leborek leczna leczyca legionowo legnica lesko leszno lezajsk libiaz lidzbark limanowa
lipno lipsko lodz lomza lowicz lubaczow lubartow lubin lublin lubliniec lubon lukow lwowek makow
malbork miechow miedzychod miedzyrzec miedzyrzecz mielec milicz minsk mlawa mogilno monki mragowo
myslenice myslowice myszkow naklo namyslow nidzica nisko nowogard nysa oborniki olawa olecko
olesnica olesno olkusz olsztyn opatow opoczno opole ostroda ostroleka ostrow ostrzeszow oswiecim
otmuchow otwock pabianice pajeczno parczew piaseczno piekary pila pinczow piotrkow pisz pleszew
plock plonsk poddebice police polkowice poznan proszowice prudnik pruszcz pruszkow przasnysz
przemysl przeworsk przysucha pszczyna puck pulawy pultusk pyrzyce raciborz radlin radom radomsko
radziejow radzyn rawa rawicz ropczyce rumia rybnik ryki rypin rzeszow sandomierz sanok sepolno
siedlce siemiatycze sieradz sierpc skarzysko skawina skierniewice slawno slubice slupca slupsk
sochaczew sokolka sopot sosnowiec srem sroda starachowice stargard staszow strzelce strzelin
strzyzow sulecin suwalki swarzedz swidnica swidnik swidwin swiebodzin swiecie swinoujscie szamotuly
szczecin szczecinek szczyrk szczytno szklarska sztum szydlowiec tarnobrzeg tarnow tczew terespol
tomaszow torun trzebinia trzebnica tuchola turek tychy ustka ustron ustrzyki wabrzezno wadowice
wagrowiec walbrzych walcz warszawa wegorzewo wegrow wejherowo wieliczka wielun wieruszow wisla
wloclawek wlodawa wloszczowa wolomin wolsztyn wroclaw wrzesnia wschowa wyszkow zabki zabrze zagan
zakopane zambrow zamosc zary zawiercie zgierz zgorzelec zlotoryja zlotow znin zory zwolen zyrardow
zywiec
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

#: Statuses, remarks and kinship.
REMARKS = """
aktywna aktywny anulowano brak chora choroba chory cito delegacja gosc gotowe inne jutro klient
kobieta mama maz mezczyzna nie nieaktywny nieobecna nieobecny niski nowa nowy obecna obecny odmowa
ojciec oplacone partner pilne potwierdzone rano razem siostra stala staly suma syn tak tata umowa
urlop wieczorem wolne wyslane wysoki zalegle zaliczone zatwierdzone zdalnie zlecenie zona
"""

#: The calendar. Marzec, Maj and Sobota are surnames too, which a column of surnames settles.
CALENDAR = """
czerwiec czwartek grudzien kwiecien lipiec listopad luty maj marzec niedziela pazdziernik piatek
poniedzialek sierpien sobota sroda styczen wrzesien wtorek
"""
