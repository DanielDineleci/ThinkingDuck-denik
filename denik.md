# 📓 Deník experimentů ThinkingDuck

Výzkumný deník projektu. Postupujeme podle **AlphaZero** (DeepMind): neuronová síť + MCTS + hraní sama se sebou, bez lidských dat.

**Pravidla deníku**
- Každý pokus má **číslo** (E000, E001, …), **otázku**, **nastavení**, **výsledek** a **závěr**.
- Zapisujeme **i neúspěchy** – jsou stejně cenné jako úspěchy.
- U každého pokusu je **verze kódu** (commit) a **semínko náhody**, aby šel zopakovat se stejným výsledkem.
- Skripty experimentů jsou ve složce `vyzkum/experimenty/`.

---

## E000 – Náhodný hráč proti náhodnému hráči

**Datum:** 22. 11. 2026
**Otázka:** Jak dopadají partie, když oba hráči táhnou úplně náhodně? (Výchozí měření – „nulový bod“, se kterým budeme porovnávat všechny další verze.)

**Nastavení**
- skript: `vyzkum/experimenty/e000_nahodny_vs_nahodny.py`
- verze kódu: `6598ebf` (pravidla po PR #15)
- partií: 10 000, semínko náhody: 2026
- pravidla: česká dáma, 12 kamenů, začíná černý, remíza po 30 tazích bez braní a povýšení
- **měřil:** Daniel, 24. 11. 2026, MacBook Air 2020 (Intel Core i5), Python 3.12.9

**Výsledek**

| | Počet | Podíl |
|---|---|---|
| vyhrál černý | 4 977 | 49,8 % |
| vyhrál bílý | 5 018 | 50,2 % |
| remíza | 5 | 0,05 % |

- délka partie: průměr 50,5 tahu, medián 48, nejkratší 24, nejdelší 112
- čas: **22,6 s** na MacBooku (≈ 440 partií za sekundu)

**Opakovatelnost:** stejný experiment (semínko 2026) dal na počítači v cloudu **úplně stejné výsledky** (4 977 / 5 018 / 5, stejné délky partií). Opakovatelnost je tedy ověřená na dvou různých počítačích ✅

**Závěr**
- Mezi černým a bílým **není při náhodné hře žádná výhoda** (rozdíl 0,4 % je v rámci náhody).
- **Remízy jsou při náhodné hře skoro nemožné** (5 z 10 000). Náhodní hráči si brzy něco seberou, a tak se počítadlo remízy pořád nuluje. Až budou hrát silní hráči, remíz může být mnohem víc – to bude zajímavé sledovat.
- Partie trvá kolem **50 tahů**. To je důležité pro plánování tréninku (krok 4): kolik pozic získáme z jedné partie.
- **Cíl pro ThinkingDuck:** porazit tohohle náhodného hráče skoro ve 100 % partií (krok 3).

---

## E001 – Naučí se jeden neuron sám, kolik má cenu dáma?

**Datum:** 24. 11. 2026
**Otázka:** Když neuronu ukážeme pozice z náhodných partií a u každé řekneme, kdo nakonec vyhrál, najde si sám hodnotu kamene a dámy?

**Hypotéza (Daniel, zapsáno před spuštěním)**
1. Neuron přijde na to, že dáma je cennější než kámen: **ano**.
2. Jedna dáma bude mít cenu asi **2,9 kamene**.
3. Váhy pro soupeřovy figurky budou **záporné** (mínus).

**Nastavení**
- skript: `vyzkum/experimenty/e001_hodnota_damy.py`
- data: 2 000 náhodných partií, semínko 2026; každá pozice = [černé kameny, bílé kameny, černé dámy, bílé dámy] → výsledek partie (+1 vyhrál černý, −1 vyhrál bílý, remízy vynechány)
- model: 1 neuron (`torch.nn.Linear(4, 1)`) + tanh = 4 váhy + 1 posun
- trénink: 2 000 kol, SGD, rychlost učení 0,01, chyba = průměr čtverců
- měřil: Daniel, MacBook Air 2020 (Intel), Python 3.12.9, PyTorch 2.2.2

**Výsledek**
- nasbíráno pozic: **100 755**
- chyba na začátku (náhodné váhy): **2,01** → po 2 000 kolech: **0,764**
- naučené váhy: černý kámen **+0,211**, bílý kámen **−0,210**, černá dáma **+0,533**, bílá dáma **−0,476**
- posun: **+0,037** (skoro nula)
- **1 dáma ≈ 2,4 kamene**
- vítěze správně odhadl u **68,1 %** pozic
- čísla vyšla **úplně stejně** jako při zkušebním běhu v cloudu (jiná verze PyTorch) → opakovatelnost ověřena i tady

**Porovnání s hypotézou**
| Hypotéza | Výsledek | |
|---|---|---|
| dáma cennější než kámen | ano | ✅ potvrzeno |
| dáma ≈ 2,9 kamene | 2,4 kamene | ≈ blízko, ale méně |
| soupeřovy váhy záporné | −0,210 a −0,476 | ✅ potvrzeno |

**Co znamenají jednotlivé hodnoty**

*`Nasbíráno pozic: 100755`*
- **Jednotka:** počet pozic (řádků dat).
- Program odehrál 2 000 náhodných partií a po **každém tahu** si zapsal jednu pozici. Partie má průměrně ~50 tahů, takže 2 000 × ~50 ≈ **100 755 pozic**. Každá pozice je jeden **řádek v tabulce**, ze které se neuron učí:

| černé kameny | bílé kameny | černé dámy | bílé dámy | kdo vyhrál |
|---|---|---|---|---|
| 12 | 12 | 0 | 0 | +1 |
| … | … | … | … | … |

*Řádky `kolo …` (trénink)*
```
kolo 0     chyba 2.0117   váhy [-0.346, -0.247, 0.232, -0.435]
kolo 400   chyba 0.7684   váhy [0.22, -0.2, 0.517, -0.352]
...
kolo 2000  chyba 0.7643   váhy [0.211, -0.21, 0.533, -0.476]
```

- **`kolo`** – **jednotka:** pořadové číslo opravy. Každé kolo = neuron **jednou** odhadne všech 100 755 pozic a **jednou** posune váhy. Vypisuje se jen každé 400. kolo.
- **`chyba`** – **jednotka:** žádná, je to **skóre, jak moc se neuron plete** (čím menší, tím lepší). U každé pozice se vezme **odhad** (−1 až +1) a **správná odpověď** (+1 nebo −1), odečtou se, rozdíl se **umocní na druhou** a ze všech pozic se udělá **průměr**.

| Chyba | Co to znamená |
|---|---|
| **0** | dokonalý, nikdy se nesplete |
| **1** | jako kdyby u **každé** pozice řekl „nevím“ (0) |
| **2,01** (kolo 0) | **horší než „nevím“** – náhodné váhy tipují často špatně |
| **0,764** (kolo 2000) | **lepší než „nevím“** – neuron se opravdu něco naučil ✅ |

  Chyba **rychle klesla** (2,01 → 0,77 za prvních 400 kol) a pak už **skoro stojí** – neuron našel **nejlepší, co může**. S jen 4 vstupy se víc naučit nedá.
- **`váhy`** – **jednotka:** žádná, jsou to **„body“ uvnitř neuronu** – kolik každá figurka přidá nebo ubere. Pořadí: `[černý kámen, bílý kámen, černá dáma, bílá dáma]`. V kole 0 jsou **náhodné** (černý kámen dokonce −0,346, jako by vlastní kámen škodil); postupně se **samy srovnají**.

*Výsledné váhy*

| Figurka | Váha (body) | Co to znamená |
|---|---|---|
| černý kámen | **+0,211** | každý černý kámen přidá černému 0,211 bodu |
| bílý kámen | **−0,210** | každý bílý kámen černému 0,210 bodu **ubere** |
| černá dáma | **+0,533** | každá černá dáma přidá 0,533 bodu – **víc než kámen** |
| bílá dáma | **−0,476** | každá bílá dáma ubere 0,476 bodu |

Kámen černého i bílého má **skoro stejnou váhu**, jen s opačným znaménkem → neuron pochopil, že **„můj kámen pomáhá stejně, jako soupeřův škodí“**.

*`Posun: 0.037`*
- **Jednotka:** stejné „body“. Číslo, které se přičte **vždycky**. Je **skoro nula** → černý nemá žádnou výhodu jen proto, že je černý. Odpovídá to **E000** (49,8 % : 50,2 %) – dva experimenty, stejný závěr.

*`Neuron si myslí, že 1 dáma má cenu 2.4 kamenů.`*
- **Jednotka:** **kameny**. Spočítá se jako *váha dámy ÷ váha kamene*: zhruba 0,5 ÷ 0,21 ≈ **2,4**. Jedna dáma je pro neuron **stejně cenná jako 2,4 kamene**.

*`U 68.1 % pozic správně odhadl, kdo nakonec vyhraje.`*
- **Jednotka:** **procenta pozic**. Ze 100 755 pozic u **68,1 %** správně tipnul vítěze. Házení mincí by dalo 50 % → neuron je o **18 procentních bodů** lepší než náhoda.

**Závěr**

*Danielovými slovy:* „Odnesl jsem si, že jsem se naučil, jak funguje cyklus učení a jak fungují neurony, a také jaká je váha dámy podle neuronové sítě. Dáma vyšla levnější, než jsem čekal, asi kvůli horším datům.“

*Shrnutí:*
1. **Učení funguje.** Neuron začal s náhodnými váhami (chyba 2,01, bez jednotky) a sám se dostal k rozumným číslům (chyba 0,764): vlastní figurky přidávají body, soupeřovy ubírají, dáma víc než kámen. Hypotéza „dáma je cennější“ a „soupeřovy váhy jsou záporné“ **potvrzena** ✅.
2. **Dáma vyšla ≈ 2,4 kamene, ne ≈ 2,9 kamene** (hypotéza nepotvrzena). Pravděpodobný důvod: **data jsou z náhodných partií.** Náhodný hráč neumí využít, že dáma létá přes celou desku a bere na dálku, takže v jeho rukou dáma vyhrává méně, než by vyhrávala v rukou dobrého hráče. Číslo 2,4 kamene je tedy **„cena dámy pro náhodného hráče“**, ne skutečná cena dámy.
3. **Jeden neuron se 4 vstupy víc nezvládne.** Chyba se od kola 400 skoro nehýbe (0,768 → 0,764). Neuron vidí jen počty figurek, ne kde stojí, a výsledky náhodných partií jsou z velké části štěstí. Víc partií by skoro nepomohlo; pomůže síť, která vidí celou desku (krok 2), a lepší hráči (kroky 3–4).

*Co dál (nápad na budoucí experiment):* až bude ThinkingDuck hrát lépe než náhodně, zopakovat E001 na **jeho** partiích a zjistit, jestli cena dámy stoupne (hypotéza: ano, blíž ke 3 kamenům).

---

## E002 – Porazí nenaučený Duck s přemýšlením dopředu náhodného hráče?

**Datum:** 10. 12. 2026 (připraveno)

**Otázka:** ThinkingDuck má zatím nenaučenou síť (náhodné váhy), ale už umí přemýšlet dopředu (MCTS, 200 simulací na tah). Porazí náhodného hráče? A jak dlouho na Danielově Macu trvá jeden jeho tah?

**Proč je to důležité:** podle plánu kroku 3 má i nenaučený Duck s MCTS spolehlivě porážet náhodného hráče. A rychlost jednoho tahu rozhodne, jestli stihneme trénink a jak dlouho bude Duck přemýšlet na konferenci (28. 12. 2026).

**Hypotéza (Daniel, předem, 10. 12. 2026):**
- Duck vyhraje **80 %** partií (16 z 20 partií)
- jeden tah bude trvat **1 sekundu**

**Nastavení:** `vyzkum/experimenty/e002_duck_mcts_vs_nahodny.py`, semínko 2026, 20 partií (10 za černého, 10 za bílého), 200 simulací na tah, nenaučený Duck (`torch.manual_seed(2026)`).

**Výsledek** (změřil Daniel na Macu, 10. 12. 2026; MacBook Air 2020 Intel, Python 3.12.9, PyTorch 2.2.2):

| Co | Hypotéza | Změřeno |
|---|---|---|
| Duck vyhrál | 80 % (16 z 20 partií) | **12 z 20 partií = 60 %** |
| Duck prohrál | – | **8 z 20 partií = 40 %** |
| Remízy | – | **0 partií = 0 %** |
| jeden tah Ducka | 1 sekunda | **průměr 0,22 s** (nejkratší 0,0 s, nejdelší 1,18 s; 580 tahů Ducka) |
| délka partie | – | průměr 57,9 tahu (nejkratší 31, nejdelší 102 tahů) |
| celý experiment | – | 126 sekund |

Srovnání s E000 (náhodný proti náhodnému): obě barvy ≈ 50 % výher.

**Co znamenají čísla:**
- **60 % je víc než 50 %, ale jen o málo.** U 20 partií může takový rozdíl vyjít i náhodou (i dva náhodní hráči by v 20 partiích dost často měli 12 : 8). Nenaučený Duck s MCTS tedy **zatím nehraje jasně lépe než náhodný hráč**. Hypotéza 80 % **nepotvrzena**.
- Pravděpodobný důvod: síť má **náhodné váhy**, takže její odhady jsou šum. MCTS pak „přemýšlí“ podle šumu; pomůže jen tam, kde vidí opravdový konec partie.
- **Rychlost je výborná:** 0,22 s na tah je asi **4,5× rychlejší**, než byl tip (1 s). Hypotéza „1 s“ = pesimistická, skutečnost lepší.

**Závěr**

*Danielovými slovy:* „Odnesl jsem si z experimentu to, že Duck je dost rychlý. Jeden tah mu trvá 0,22 s a to mi přijde silné. Zároveň jsem rád, že MCTS funguje.“

*Shrnutí:*
1. **MCTS funguje** – Duck odehrál 20 celých partií bez chyby, vždy jen povolenými tahy.
2. **Rychlost je výborná:** 0,22 s na tah (tip 1 s). Díky tomu je trénink hraním sama se sebou reálný i na Macu (odhad: 100 partií ≈ 21 minut).
3. **Síla zatím ne:** 60 % výher proti náhodnému hráči (tip 80 %) je u 20 partií jen o málo víc než náhoda. Nenaučená síť dává MCTS jen šum – Duck se musí **naučit** hodnotit pozice (krok 4).

*Co dál:* krok 4 – trénink; pak zopakovat E002 s naučeným Duckem a víc partiemi (aby výsledek nebyl náhoda).

---

## E003 – Hraje ThinkingDuck 1 (po tréninku) líp než nenaučený Duck?

**Datum:** 10. 12. 2026 (hypotéza zapsána před spuštěním tréninku)

**Otázka:** Po prvním tréninku hraním sama se sebou (10 kol × 50 partií, 100 simulací na tah) vznikne ThinkingDuck 1. Vyhrává proti náhodnému hráči častěji než nenaučený Duck v E002 (60 %)?

**Hypotéza (Daniel, předem):** ThinkingDuck 1 vyhraje **80 %** partií proti náhodnému hráči.

**Nastavení:** `vyzkum/experimenty/e003_thinkingduck1_vs_nahodny.py`, semínko 2026, **oba** Duckové (nenaučený v0 a ThinkingDuck 1) po **50 partiích** proti stejnému náhodnému hráči (25 za černého, 25 za bílého), 200 simulací na tah. Víc partií než v E002 (20), aby výsledek nebyl tolik náhoda.

**Výsledek** (změřil Daniel na Macu, 15. 12. 2026):

| Duck | Výhry | Prohry | Remízy | Průměrný tah |
|---|---|---|---|---|
| nenaučený Duck (v0) | 25 z 50 partií = **50 %** | 25 partií | 0 partií | 0,29 s |
| **ThinkingDuck 1** | **48 z 50 partií = 96 %** | 1 partie | 1 partie | 0,49 s |

Hypotéza 80 % → **překonána** (96 %).

**Co znamenají čísla:**
- **Trénink funguje.** ThinkingDuck 1 vyhrál 48 z 50 partií, nenaučený Duck jen polovinu – stejně jako náhodný hráč proti náhodnému (E000). Rozdíl 46 procentních bodů u 50 partií už **není náhoda**.
- Nenaučený Duck měl tady 50 %, v E002 60 % (20 partií). Těch 60 % tedy byla z velké části **náhoda** – proto je dobré měřit na víc partiích.
- ThinkingDuck 1 přemýšlí o tah déle (0,49 s místo 0,29 s), protože jeho strom variant vypadá jinak – pořád je to pod 1 sekundu, pro hru v pohodě.

**Závěr**

*Danielovými slovy:* „Trénink opravdu funguje a Duck se naučil hrát.“

*Shrnutí:* Po prvním tréninku (500 partií sám se sebou, bez jediné lidské partie) vyhrává ThinkingDuck 1 **96 %** partií proti náhodnému hráči, nenaučený Duck jen **50 %**. Učení hraním sama se sebou (jako AlphaZero) funguje i na malé síti a obyčejném Macu. Další otázky: kdo vyhraje v přímém souboji (E004) a jak silný bude Duck po delším tréninku.

---

## E004 – Souboj: ThinkingDuck 1 proti nenaučenému Duckovi

**Datum:** 15. 12. 2026 (připraveno; nápad Daniel)

**Otázka:** Když ThinkingDuck 1 a nenaučený Duck (v0) hrají **přímo proti sobě**, se stejným přemýšlením dopředu, vyhrává ThinkingDuck 1 častěji?

**Hypotéza (Daniel, předem, 15. 12. 2026):** ThinkingDuck 1 vyhraje **16 z 20 partií = 80 %**.

**Nastavení:** `vyzkum/experimenty/e004_thinkingduck1_vs_v0.py`, semínko 2026, **20 partií** (10× ThinkingDuck 1 za černého, 10× za bílého), 200 simulací na tah, první **4 tahy náhodně** (losování zahájení – jinak by partie se stejnými barvami byly všechny stejné).

**Výsledek** (změřil Daniel na Macu, 15. 12. 2026):

| Kdo | Partie | % |
|---|---|---|
| **ThinkingDuck 1 vyhrál** | **19 z 20** | **95 %** |
| nenaučený Duck (v0) vyhrál | 0 z 20 | 0 % |
| remízy | 1 z 20 | 5 % |

Celý experiment trval 310 sekund. Hypotéza 16 z 20 (80 %) → **překonána** (19 z 20).

**Závěr**

*Danielovými slovy:* „Skvělý výsledek.“

*Shrnutí:* V přímém souboji nenaučený Duck **nevyhrál ani jednu partii**, ThinkingDuck 1 vyhrál 19 z 20 a jednou remizoval – za černého i za bílého. Spolu s E003 (96 % proti náhodnému hráči) je to jasný důkaz, že se Duck tréninkem naučil hrát. Takhle porovnával nové verze se starými i AlphaZero; stejně budeme porovnávat ThinkingDuck 2 s ThinkingDuckem 1.

---

## E005 – Souboj: ThinkingDuck 2 proti ThinkingDuckovi 1

**Datum:** 15. 12. 2026 (připraveno)

**Otázka:** ThinkingDuck 2 pokračoval v tréninku od ThinkingDucka 1 (`trenink/trenovani_duck2.py`: semínko 2027, až 15 kol × 50 partií, 100 simulací na tah). Když hrají **přímo proti sobě**, vyhrává ThinkingDuck 2 častěji?

**Hypotéza (Daniel, předem):** nezadána – tip předem nebyl dán. (Dodatečně se nedoplňuje: tip vymyšlený až po výsledku by nebyl „předem“ a měření by ztratilo cenu.)

**Nastavení:** `vyzkum/experimenty/e005_thinkingduck2_vs_thinkingduck1.py`, semínko 2026, **20 partií** (10× ThinkingDuck 2 za černého, 10× za bílého), 200 simulací na tah, první **4 tahy náhodně** (stejně jako E004).

**Výsledek (změřeno Danielem na Macu, 16. 12. 2026):**

| | partie | podíl |
|---|---|---|
| ThinkingDuck 2 vyhrál | 6 partií | 30 % |
| ThinkingDuck 1 vyhrál | 5 partií | 25 % |
| remízy | 9 partií | 45 % |

Celý experiment trval **1 075 sekund** (≈ 18 minut).

Trénink ThinkingDucka 2 (`modely/ThinkingDuck_2_info.txt`): 15 kol, **224,8 minuty**; chyba výsledku klesla z 0,74 na 0,466 (žádná jednotka), **chyba tahů stála na místě** kolem 1,36–1,46 (žádná jednotka); remíz v self-play přibylo na 16–23 z 50 partií.

**Závěr (napsal Claude na přání Daniela, 25. 12. 2026):** 6 : 5 při 9 remízách je u 20 partií prakticky nerozhodně → ThinkingDuck 2 ≈ ThinkingDuck 1. Další noc **stejného** tréninku nepomohla – učení se 100 simulacemi narazilo na strop. Další pokus změní jednu věc: E006.
---

## E006 – Souboj: ThinkingDuck 3 proti ThinkingDuckovi 2

**Datum:** 16. 12. 2026 (připraveno)

**Otázka:** ThinkingDuck 3 trénoval od ThinkingDucka 2 se **200 simulacemi na tah místo 100** (`trenink/trenovani_duck3.py`: semínko 2028, 10 kol × 50 partií). Jediná změna = hlubší přemýšlení při tréninku = lepší „učitel“. Vyhrává ThinkingDuck 3 proti ThinkingDuckovi 2 častěji?

**Hypotéza (Daniel, předem):** ThinkingDuck 3 vyhraje **12 z 20 partií** (60 %).

**Nastavení:** `vyzkum/experimenty/e006_thinkingduck3_vs_thinkingduck2.py`, semínko 2026, **20 partií** (10× ThinkingDuck 3 za černého, 10× za bílého), 200 simulací na tah, první **4 tahy náhodně** (stejně jako E004, E005).

**Výsledek (změřeno Danielem na Macu, 17. 12. 2026):**

| | partie | podíl |
|---|---|---|
| ThinkingDuck 3 vyhrál | 5 partií | 25 % |
| ThinkingDuck 2 vyhrál | 6 partií | 30 % |
| remízy | 9 partií | 45 % |

Celý experiment trval **1 954 sekund** (≈ 33 minut; E005 trval 1 075 s). Partie byly dlouhé, remízy po 83–121 tazích.

Hypotéza 12 výher z 20 partií **se nepotvrdila** (skutečnost 5 výher).

**Závěr (napsal Claude na přání Daniela, 25. 12. 2026):** TD3 ≈ TD2 ≈ TD1. Hlubší přemýšlení při tréninku (200 místo 100 simulací, 10 kol) sílu nezvedlo. Už dvakrát po sobě (E005, E006) další trénink nepomohl → strop je nejspíš v samotném receptu tréninku, ne v počtu simulací. 45 % remíz u 20 partií navíc znamená, že malý rozdíl síly tímhle měřením neuvidíme.
---

## E007 – Stejný Duck: 800 simulací proti 200 simulacím

**Datum:** 16. 12. 2026 (připraveno)

**Otázka:** Zesílí Duck, když mu **při hře** dáme víc času na přemýšlení – bez jakéhokoli tréninku? Kolik sekund na tah to stojí?

**Hypotéza (Daniel, předem):** Duck s 800 simulacemi vyhraje **14 z 20 partií** (70 %).

**Nastavení:** `vyzkum/experimenty/e007_800_vs_200_simulaci.py`, semínko 2026, **20 partií**, oba hráči = **ThinkingDuck 2** (stejné váhy), jeden přemýšlí **800 simulací na tah**, druhý **200** (10× má 800 simulací černé, 10× bílé), první **4 tahy náhodně**. Měří se i čas na tah (sekundy).

**Výsledek (změřeno Danielem na Macu, 18. 12. 2026; 2. běh – výpis 1. běhu se ztratil):**

| | partie | podíl |
|---|---|---|
| Duck s 800 simulacemi vyhrál | 8 partií | 40 % |
| Duck s 200 simulacemi vyhrál | 2 partie | 10 % |
| remízy | 10 partií | 50 % |

| čas na tah | průměr | nejdelší | počet tahů |
|---|---|---|---|
| 800 simulací | 5,91 s | 2 706,28 s | 766 tahů |
| 200 simulací | 0,55 s | 2,3 s | 760 tahů |

Celý experiment trval **4 948 sekund** (≈ 82 minut).

⚠️ Jeden tah s 800 simulacemi trval 2 706 s (45 minut) – Mac během něj nejspíš usnul (experiment běžel bez `caffeinate`). Bez tohoto tahu vychází průměr 800 simulací asi **2,4 s na tah** ((766 × 5,91 − 2 706) / 765 ≈ 2,4 s).

Hypotéza 14 výher **se nepotvrdila** (skutečnost 8 výher), ale směr sedí: delší přemýšlení vyhrává.

**Závěr (napsal Claude na přání Daniela, 25. 12. 2026):** z 10 rozhodnutých partií vyhrál Duck s 800 simulacemi 8 → **delší přemýšlení při hře Ducka zesílí**, i bez tréninku. U 20 partií je to silný náznak, ne úplná jistota (náhodou by takový výsledek vyšel asi v 5 % případů). Za cenu asi 4× delšího tahu (≈ 2,4 s místo 0,55 s) – pro hru s člověkem přijatelné.
---

## E008 – Souboj: ThinkingDuck 4 (větší paměť) proti ThinkingDuckovi 2

**Datum:** 19. 12. 2026 (připraveno)

**Otázka:** Pomůže, když se Duck při tréninku učí z **větší hromádky partií**? Duck 2 a Duck 3 se učili jen z posledních **2 kol** (≈ 100 partií) a nezlepšili se (E005 6 : 5, E006 5 : 6). ThinkingDuck 4 se učí z posledních **6 kol** (≈ 300 partií).

**Hypotéza (Daniel, předem):** nezadána (Daniel tip předem nedal).

**Nastavení tréninku TD4:** `trenink/trenovani_duck4.py`, start **ThinkingDuck 2**, semínko 2029, 15 kol × 50 partií, 100 simulací na tah, rychlost učení 0,001 – **jediná změna proti TD2: paměť 6 kol místo 2 kol**. Spuštění: `caffeinate -i python trenink/trenovani_duck4.py` (odhad 4,5–5,5 hodiny).

**Nastavení souboje:** `vyzkum/experimenty/e008_thinkingduck4_vs_thinkingduck2.py`, semínko 2026, **20 partií**, TD4 proti TD2, **oba 800 simulací na tah** (jako na konferenci), 10× má TD4 černé, 10× bílé, první **4 tahy náhodně**. Výsledek se ukládá do `vyzkum/vysledky/e008_vysledek.txt`. Spuštění: `caffeinate -i python vyzkum/experimenty/e008_thinkingduck4_vs_thinkingduck2.py` (odhad 1,5–2 hodiny).

**Výsledek tréninku TD4 (19. 12. 2026):** 15 kol, **382 minut**. Poslední kolo: chyba výsledku **0,135** (TD2 0,466), chyba tahů **1,364** (TD2 1,449), remízy 24 z 50 partií, průměrná délka partie 86,6 tahu.

**Výsledek souboje (změřeno Danielem na Macu, 19. 12. 2026):**

| | partie | podíl |
|---|---|---|
| ThinkingDuck 4 vyhrál | **20 partií** | **100 %** |
| ThinkingDuck 2 vyhrál | 0 partií | 0 % |
| remízy | 0 partií | 0 % |

| čas na tah | průměr | nejdelší | počet tahů |
|---|---|---|---|
| TD4 | 1,54 s | 2,66 s | 561 tahů |
| TD2 | 1,69 s | 3,18 s | 551 tahů |

Celý experiment trval **1 799 sekund** (≈ 30 minut). TD4 vyhrál za černého i za bílého (10 + 10 partií). Poslední 4 partie trvaly 41–48 tahů.

**Závěr (napsal Claude na přání Daniela, 25. 12. 2026):** **větší paměť pomohla – a hodně.** Po dvou tréninkách bez zlepšení (E005, E006) stačila jediná změna (paměť 2 → 6 kol) a nový Duck vyhrál všech 20 partií. Kdyby byli oba stejně silní, výsledek 20 : 0 by náhodou vyšel zhruba jednou z milionu (1/2 na 20). Strop TD1–TD3 tedy byl v receptu tréninku: z malé hromádky partií se síť učila nazpaměť a zapomínala. **Na konferenci hraje TD4.** Další krok: zkusit paměť ještě větší, nebo další trénink od TD4 – jedna změna = jeden experiment.
## E009 – Souboj: ThinkingDuck 5 (pokračování TD4) proti ThinkingDuckovi 4

**Datum:** 20. 12. 2026 (připraveno)

**Otázka:** Zlepší se TD4 ještě, když ho **stejným receptem** trénujeme dál? Na konci tréninku TD4 chyba tahů pořád klesala (kolo 1: 1,457 → kolo 15: 1,364, bez jednotky). U TD2 a TD3 stála kolem 1,4 a další trénink jim nepomohl (E005, E006).

**Hypotéza (Daniel, předem):** nezadána – tip předem nebyl dán. (Dodatečně se nedoplňuje: tip vymyšlený až po výsledku by nebyl „předem“ a měření by ztratilo cenu.)

**Nastavení tréninku TD5:** `trenink/trenovani_duck5.py`, start **ThinkingDuck 4**, semínko 2030, 15 kol × 50 partií, 100 simulací na tah, paměť 6 kol, rychlost učení 0,001 – **stejný recept jako TD4, mění se jen start** (rozhodl Daniel). Spuštění: `caffeinate -i python trenink/trenovani_duck5.py` (odhad 7–8 hodin).

**Nastavení souboje:** `vyzkum/experimenty/e009_thinkingduck5_vs_thinkingduck4.py`, semínko 2026, **20 partií**, TD5 proti TD4, **oba 800 simulací na tah** (jako na konferenci), 10× má TD5 černé, 10× bílé, první **4 tahy náhodně**. Výsledek se ukládá do `vyzkum/vysledky/e009_vysledek.txt`. Spuštění: `caffeinate -i python vyzkum/experimenty/e009_thinkingduck5_vs_thinkingduck4.py` (odhad 30–60 minut).

**Výsledek tréninku TD5 (změřeno Danielem na Macu, 20. 12. 2026):** 15 kol, **318,7 minut**. Poslední kolo: černý vyhrál 17 partií, bílý 8 partií, remízy 25 partií (z 50 partií), průměrná délka partie 89,0 tahu, 26 671 pozic k učení, chyba výsledku **0,112** (TD4: 0,135), chyba tahů **1,311** (TD4: 1,364), hraní 957 s, učení 511 s.

**Výsledek souboje (změřeno Danielem na Macu, 21. 12. 2026):**

| | partie | podíl |
|---|---|---|
| ThinkingDuck 5 vyhrál | **3 partie** | 15 % |
| ThinkingDuck 4 vyhrál | **4 partie** | 20 % |
| remízy | **13 partií** | 65 % |

| čas na tah | průměr | nejdelší | počet tahů |
|---|---|---|---|
| TD5 | 2,07 s | 9,29 s | 938 tahů |
| TD4 | 2,18 s | 7,19 s | 943 tahů |

Celý experiment trval **3 999 sekund** (≈ 67 minut). Hypotéza předem nezadána.

**Závěr (napsal Claude na přání Daniela, 25. 12. 2026):** **TD5 není silnější než TD4** – 3 : 4 při 13 remízách je prakticky nerozhodně. Další trénink stejným receptem tedy znovu nepomohl, i když chyba tahů klesla (1,364 → 1,311) – stejně jako u TD2 → TD3. Nižší chyba ≠ silnější Duck. **Na konferenci dál hraje TD4.** Další zlepšení musí přijít ze změny receptu – a ta už poběží v cloudu.
## E010 – Rychlost: Mac proti cloudu (Kaggle)

**Datum:** 20. 12. 2026 (připraveno)

**Otázka:** Vyplatí se trénovat Ducka v cloudu? Je Kaggle rychlejší než Mac – a pomůže grafická karta dnešnímu kódu, který se ptá sítě vždy jen na **jednu desku**? Jak moc zpomalí větší síť (10 vrstev × 128 hledačů, 1 469 700 parametrů místo 323 524)?

**Stav (21. 12. 2026):** **nespuštěno – Daniel rozhodl, že trénink poběží jen v cloudu**, měření rychlosti proto nepotřebujeme. Skript zůstává připravený, kdyby se hodil později. Dobu kola v cloudu ukáže přímo výpis tréninku.

**Nastavení:** `vyzkum/experimenty/e010_rychlost_mac_vs_cloud.py`, semínko 2026, ThinkingDuck 4. Stejný skript na Macu i na Kaggle (grafika Tesla T4 nebo P100). Měří: (1) otázka po jedné desce – ms, procesor i grafika, 300 otázek; (2) balík 1 / 16 / 64 / 256 / 1 024 desek – µs na desku; (3) 2 partie jako při tréninku (100 simulací na tah, procesor) – s na tah, % času v síti; (4) 40 kroků učení po 64 pozicích – ms na krok; (5) větší síť (nenaučená) – jen rychlost. Výsledky do `vyzkum/vysledky/e010_vysledek_mac.txt` a `e010_vysledek_kaggle.txt`. Na Kaggle: návod `vyzkum/kaggle/NAVOD_E010.md`. Na Macu **až po tréninku TD5** (jinak se programy brzdí): `caffeinate -i python vyzkum/experimenty/e010_rychlost_mac_vs_cloud.py` (2–5 minut).

**Výsledek:** nespuštěno – rozhodnutí Daniela 21. 12. 2026: trénink poběží jen v cloudu, srovnání s Macem už není potřeba.

**Závěr (napsal Claude na přání Daniela, 25. 12. 2026):** experiment zrušen bez měření. Místo něj ukázala skutečnou rychlost cloudu zkouška tréninku (21. 12.) a trénink TD6: kolo s 200 simulacemi na tah trvá na Kaggle (procesor) asi 79 minut.

---

## E011 – Souboj: ThinkingDuck 6 (200 simulací při tréninku, cloud) proti ThinkingDuckovi 4

**Datum:** 23. 12. 2026 (připraveno)

**Otázka:** Pomůže, když se Duck při tréninku učí z **dvakrát delšího přemýšlení** (200 simulací na tah místo 100)? TD5 se stejným receptem jako TD4 silnější nebyl (E009: 3 : 4, 13 remíz), takže měníme recept. TD3 měl 200 simulací taky, ale jen s pamětí 2 kola.

**Hypotéza (Daniel, předem, 25. 12. 2026):** TD6 vyhraje **10 z 20 partií** (50 %).

**Nastavení tréninku TD6:** `trenink/trenovani_duck6.py`, **první trénink v cloudu (Kaggle, procesor)**, start **ThinkingDuck 4**, semínko 2032, nejvýš 15 kol × 50 partií, **200 simulací na tah** (jediná změna proti TD4), paměť 6 kol, rychlost učení 0,001. Časový limit 660 minut (11 hodin; Kaggle dovolí 12): když by se další kolo nevešlo, trénink skončí dřív. Návod: `vyzkum/kaggle/NAVOD_TD6.md`. Rozhodl Daniel.

**Výsledek tréninku TD6 (změřeno na Kaggle, 23.–24. 12. 2026):** časový limit zafungoval – trénink skončil po **8 kolech z 15** (další kolo by se do 660 minut nevešlo), celkem **628,5 minut**. Kolo trvalo v průměru asi 79 minut; poslední (8.) kolo: hraní 6 382 s, učení 1 393 s. Poslední kolo: černý vyhrál 14, bílý 13, remízy 23 partií (z 50), průměrná délka 91,5 tahu, 27 441 pozic k učení, chyba výsledku **0,135**, chyba tahů **1,29** (TD4 na konci: 0,135 / 1,364; TD5: 0,112 / 1,311). Pozor: TD6 dostal jen 8 kol (400 partií) místo plánovaných 15 – souboj E011 tedy měří „TD4 + 8 kol s 200 simulacemi“. Odhad doby (3–8 h) byl asi 1,5–3× nízký: vycházel ze zkoušky se 100 simulacemi a 10 partiemi na kolo.

**Nastavení souboje:** `vyzkum/experimenty/e011_thinkingduck6_vs_thinkingduck4.py`, semínko 2026, **20 partií**, TD6 proti TD4, **oba 800 simulací na tah** (jako na konferenci), 10× má TD6 černé, 10× bílé, první **4 tahy náhodně**. Výsledek do `vyzkum/vysledky/e011_vysledek.txt`. Spuštění na Macu: `caffeinate -i python vyzkum/experimenty/e011_thinkingduck6_vs_thinkingduck4.py` (odhad 30–70 minut). **Rozhodnuto 24. 12. (Daniel): souboj poběží v cloudu (Kaggle, procesor)** – návod `vyzkum/kaggle/NAVOD_E011.md`, odhad 2–4 hodiny.

**Výsledek:** *čeká na měření.*

**Závěr:** *doplní Daniel.*

