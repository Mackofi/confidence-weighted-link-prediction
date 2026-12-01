# 10. hét – a baseline-ok tanulásirátájának előzetes kiválasztása

**Időkeret:** a munkaterv szerinti szimulált 10. hét.  
**Munkatervi cél:** a kiterjesztett módszer és baseline-ok futtatása,
hiperparaméter-hangolás és kvantitatív kiértékelés standard
linkpredikciós metrikákkal.  
**Heti szűkítés:** a 4. heti, eredményismeret előtt rögzített protokoll
szerinti tanulásiráta-választás; ez a 10–11. heti összehasonlító szakasz
első része, nem végső teljesítménybeszámoló.

## 1. Szakirodalmi indoklás és a bizonyítási határ

Ali és munkatársai PyKEEN-benchmarkja a reprodukálhatósági
összehasonlításban több beállítást nem tudott a közölt konfigurációval
megismételni, és nagyobb kísérleti vizsgálatuk szerint a modell mellett a
tanítási eljárás, veszteség, optimalizáló és inverz relációk kezelése is
lényeges a teljesítményhez. Ezért a mostani rács kizárólag a protokollban
megnevezett tanulási rátát változtatja; dimenzió, mintavétel, inicializálás
és veszteség nem változik. A két jelölt nem alkalmas a teljes
hiperparaméter-tér vagy az optimális konfiguráció megállapítására.

Cawley és Talbot megmutatták, hogy egy véges modellválasztó halmazon a
kiválasztási metrika maximalizálása önmagában szelekciós torzítást okozhat.
Ezért kizárólag a `validation_select` alapján választok, ugyanazt a
kiválasztási metrikát használva, amelyet az előző validációs pilotok. A
teszt nem vesz részt a beállításban; a `validation_calibration` sem kerül
beolvasásra. A kiválasztott legjobb validációs értéket nem tekintem
független teljesítménybecslésnek.

## 2. Előzetesen rögzített kérdés és összehasonlítás

**Kérdés:** a 4. heti protokollban rögzített két Adam-tanulási ráta közül
melyik ad nagyobb, saját validációs metrikát a 42-es magú, egyenletes
súlyozású baseline számára, külön-külön adat–modell páronként?

| Adat | Modell | Előre rögzített választási metrika |
|---|---|---|
| CN15K | DistMult | `validation_select` eltérő konfidenciájú lekérdezéseinek lineáris nDCG@10 átlaga |
| CN15K | TransE | ugyanaz az elsődleges, konfidenciafokozott nDCG@10 |
| FB15k-237 | DistMult | teljes, lefedett `validation_select` kétoldali szűrt MRR |
| FB15k-237 | TransE | teljes, lefedett `validation_select` kétoldali szűrt MRR |

Mind a négy párnál az összehasonlított jelöltek \(10^{-3}\) és
\(3\cdot10^{-3}\). A nagyobb választási metrika nyer; egzakt egyenlőség
esetén az előre rögzített protokoll szerint a kisebb ráta nyer.
Másodlagos MRR/Hits, összes CN15K-lekérdezéses nDCG, futásidő és
tanulási görbe leíró eredmény lehet, de egyik sem változtatja meg a
választási szabályt.

## 3. Változatlan futtatási beállítások és adatvédelem

Minden futás seedje 42, modellje 64 dimenziós, batchmérete 1 024, minden
pozitívhoz öt negatív hármast mintáz. Az optimalizáló Adam, a
súlycsökkentés \(10^{-5}\), az eszköz a működő helyi ROCm GPU. Legfeljebb
100 epoch fut; minden ötödik epochában validálunk, és három egymást követő
validáció után, amely nem javítja az addigi maximumot, megállunk. A
legjobb, saját `validation_select` eredményű checkpoint marad meg.
Alapértelmezett uniform súlyozás és osztályozási célfüggvény érvényes;
CN15K-ra nem D1/D2/D2S/D3 kontrollt hangolunk, FB15k-237-re pedig
konfidenciacímke nélküli egyenletes baseline fut.

A meglévő öt- vagy húszepochás futások önmagukban nem helyettesítik ezeket:
nem az előre rögzített, 100 epochás korlát és korai leállítás mellett
vizsgálták a két jelöltet. Ezért mind a nyolc futásnak új, egyedi könyvtár
és mentett forrásarchívum jár. Minden pár azonos kezdőállapotot, batch-
véletlenfolyamot és negatívmintázó magot kap; a tanulási ráta az egyetlen
szándékosan változó konfiguráció.

A betöltő csak az adatmanifestet, entitás- és relációszótárt, tanítót és
`validation_select` fájlt olvassa. A teszt és a CN15K
`validation_calibration` címkéi nem vesznek részt az előkészítésben,
tanításban, checkpoint-választásban vagy kiértékelésben.

Az előzetes adatmanifestek SHA-256 lenyomata CN15K-n
`8fd130617fc2f68e9a2645e66f6ff6f564f3091798c1895bfffd2964d52177bb`,
FB15k-237-en
`f6852463505725f2b41a419151be1c809a4fc8bb33e335739927bb962746f875`.
A négy, futásonként archivált trénerforrás előzetes SHA-256 értékei:
`train_distmult.py` `03ea13c041622f4157bb0f169aab8113edf6dff835420f19124335046b8977cb`;
`model.py` `0b2053346cf08e9fb93be7876f3ba13937fc25dbe4ca018e52742c587ee5a124`;
`metrics.py` `5e62c89b6cd8ff410d064697e1c12c034e66a63dbac0891434746f5cc794cc13`;
`processed.py` `fd732a7eca04a82879542e560dce3a55322050fca6d8ad84c8a0c7bc37918f32`.

## 4. Megvalósítási sorrend és előre rögzített eltéréskezelés

1. Rögzítem az itt leírt tervet, a forrásokat és az adatmanifestek hashét.
2. Külön kimenetbe futtatom a seed-42-es uniform DistMult és TransE
   mindkét tanulásiráta-jelöltjét CN15K-n, majd FB15k-237-en.
3. Futás közbeni hiba esetén nem olvasom ki részleges metrikából a győztest.
   A hibát és a részleges naplót megőrzöm; azonos terv szerinti ismétlés
   új könyvtárba kerül.
4. Eredmények megtekintése után nem bővítem a rácsot, nem módosítom a
   választási metrikát, a magot vagy a checkpoint-szabályt. Bármely további
   kísérlet a 11. héten külön, feltáró tervet és egyértelmű megjelölést kap.
5. A választott rátát páronként a mentett elsődleges validációs metrikából
   számítom ki, a forrás-, adat-, konfiguráció- és checkpoint-hash
   ellenőrzése után. A metrikát és az epochaszámot megőrzöm a 11. heti,
   előre rögzített hárommagos kísérletek konfigurálásához.
6. A héten nem indítom el a 11. heti rögzített többmagos összehasonlítást,
   a `validation_calibration` illesztését, és a teszt egyszeri kiértékelését
   sem.

Ez a tanulásiráta-kiválasztás a 10–11. heti munkatervi futtatási szakasz
előzetesen rögzített első lépése. A módszerváltozatok rögzített rátával,
három modellen belüli maggal történő teljes összehasonlítása, a
validációkalibráció és a teszt felhasználása csak a 11. héten következik,
miután a választás és a konfigurációk naplózva vannak.

## 5. Szakirodalom

- M. Ali és mtsai: *PyKEEN 1.0: A Python Library for Training and Evaluating
  Knowledge Graph Embeddings*. JMLR 22(82), 1–6, 2021.
  [Cikk](https://www.jmlr.org/papers/v22/20-825.html).
- M. Ali és mtsai: *Bringing Light Into the Dark: A Large-scale Evaluation
  of Knowledge Graph Embedding Models Under a Unified Framework*. IEEE
  TPAMI, 2021. [arXiv:2006.13365](https://arxiv.org/abs/2006.13365).
- G. C. Cawley és N. L. C. Talbot: *On Over-fitting in Model Selection and
  Subsequent Selection Bias in Performance Evaluation*. JMLR 11, 2079–2107,
  2010. [Cikk](https://jmlr.org/beta/papers/v11/cawley10a.html).
