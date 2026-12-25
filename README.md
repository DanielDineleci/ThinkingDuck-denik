# 🦆 ThinkingDuck – výzkumný deník

**ThinkingDuck** je malá neuronová síť, která se sama učí hrát **českou dámu** (8 × 8).
Je to výzkumný projekt firmy **DeepDuckAI**. Jdeme ve šlépějích AlphaZero od DeepMindu:
síť + přemýšlení dopředu (MCTS) + trénink **hraním sama se sebou**, bez jediné lidské partie.

🎯 **Cíl:** porazit středně dobrého lidského hráče.

Tady sdílíme **jen deník experimentů a pokroky** – kód ani natrénované sítě tu nejsou.
(Odkazy na soubory v deníku, např. `vyzkum/experimenty/…`, vedou do soukromé části projektu.)

📓 **Celý deník:** [denik.md](denik.md)

---

## Duckové (verze sítě)

| Duck | Jak vznikl | Výsledek |
|---|---|---|
| TD1 | první trénink (10 kol × 50 partií, 100 simulací na tah) | proti náhodnému hráči **48 z 50 výher** (E003) |
| TD2 | další trénink stejným receptem | ≈ TD1 (E005: 6 : 5, 9 remíz) |
| TD3 | 200 simulací na tah při tréninku | ≈ TD2 (E006: 5 : 6, 9 remíz) |
| **TD4** | **větší paměť** (6 kol místo 2) | **porazil TD2 20 : 0** (E008) – zatím nejsilnější |
| TD5 | pokračování TD4 stejným receptem | ≈ TD4 (E009: 3 : 4, 13 remíz) |
| TD6 | první trénink v cloudu (Kaggle), 200 simulací | souboj s TD4 **právě běží** (E011) |

Síť má **323 524 parametrů** (asi 1,3 MB).

## Nejdůležitější zjištění

- **Trénink hraním sama se sebou funguje** – po prvním tréninku Duck porážel náhodného hráče v 96 % partií.
- **Delší přemýšlení při hře pomáhá** – stejný Duck s 800 simulacemi na tah vyhrál nad sebou s 200 simulacemi 8 : 2 (E007).
- **Víc toho samého nepomáhá** – dvakrát po sobě další trénink stejným receptem sílu nezvedl (E005, E006, E009).
- **Paměť rozhodla** – když se Duck učil z partií posledních 6 kol místo 2, nový Duck vyhrál všech 20 partií (E008).

## Jak pracujeme

- každý pokus má číslo (E000, E001, …), otázku, tip předem, nastavení, výsledek a závěr – **i neúspěchy**,
- výsledky jsou čísla (výhry, remízy, čas), ne pocity,
- každý pokus jde zopakovat (verze kódu + semínko náhody).

*Poslední aktualizace: 25. 12. 2026*
