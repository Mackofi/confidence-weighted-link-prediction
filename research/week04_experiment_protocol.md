# 4. hét – tervezett kísérleti protokoll

**Ez terv, nem végrehajtott kísérlet.** A szakirodalmi indoklás, az adatszivárgási ellenőrzés és a teljes hivatkozásjegyzék a [kutatási memóban](week04_research_memo.md) található. A protokollt a megvalósításkor rögzíteni kell; eltérést csak a teszteredmények megtekintése előtt, indokkal szabad bevezetni.

## 1. Kérdés és hipotézisek

**Kutatási kérdés:** a CN15K megfigyelt éleinek forráskonfidenciájával súlyozott tanítás javítja-e a visszatartott élek konfidencia szerinti rangsorolását az ugyanolyan beágyazási modell egyenletes súlyú tanításához képest?

- **H1:** a tényleges konfidenciasúlyokkal tanított DistMult magasabb, lineáris nyereségű nDCG@10 értéket ér el azokon a tesztlekérdezéseken, ahol legalább két visszatartott válasz eltérő konfidenciájú.
- **H2, másodlagos:** a tényleges súlyok többet segítenek, mint ugyanazon súlyok reláción belüli véletlen hozzárendelése. Ez az értékek eloszlásának hatását részben elválasztja attól, hogy a súly a megfelelő élhez került-e.
- **H3, feltáró:** a hatás a TransE modellnél és a nagyobb forráskonfidenciájú tesztéleknél is megfigyelhető.

A súlyozás nem bizonyított újdonság és nem állítok előre pozitív eredményt. H1 ellenkező eredménye, kicsi hatása vagy nem egyértelmű kimenetele is érvényes beszámolási eredmény. A fő összehasonlítás egyetlen, előre megadott DistMult-pár; a többi vizsgálat nem helyettesíti utólag a sikertelen elsődleges tesztet.

## 2. Adatok és elkülönítés

### 2.1 CN15K: ismétlések és részhalmazok

A forrás a [UKGE-adattár rögzített változata](https://github.com/stasl0217/UKGE/tree/ab44271a7dfd7ada79962f0d1c34d9bd6a8d1e80/data/cn15k); az eredeti sorok alakja `head`, `relation`, `tail`, `confidence`. A hármas azonossága az első három mező pontos egyezése.

1. A tanító fájlon belül csoportosítsunk hármasra, és az ugyanahhoz a hármashoz tartozó konfidenciák **aritmetikai átlagát** használjuk.
2. A validációból távolítsunk el minden tanításban már szereplő hármast, majd azon belül is átlagoljuk az ismétlődő értékeket.
3. A tesztből távolítsuk el a tanításban vagy a validációban szereplő hármasokat, majd a teszten belül átlagoljunk. A tesztkonfidencia soha nem módosíthatja a tanító vagy validációs címkét.
4. Ellenőrizzük a hármasok páronkénti diszjunktságát, a konfidenciák végességét és [0,1] intervallumát, valamint a csúcsok és relációk tanítási lefedettségét. Az előzetes audit alapján az elvárt egyedi darabszám **193 274 / 15 025 / 17 077**. Eltérés esetén a feldolgozás álljon meg és mutassa az eltérést; ne javítsa csendben a fájlt.

A tisztítás nem tekinthető az eredeti benchmark tökéletes rekonstrukciójának. A sorismétlések eltérő méréseket is képviselhetnek, ezért az átlagolás korlátját és a megváltozott splitet mindig jelezni kell. A relációnkénti és konfidenciatartomány szerinti megoszlást a **tanító** részre külön érdemes naplózni.

A tisztított validáció \((h,r)\) lekérdezések szerint két diszjunkt részre oszlik: `val_select` a checkpoint- és hiperparaméter-választásé, `val_cal` a későbbi skálaillesztésé. Az UTF-8 kódolású `42<TAB>h<TAB>r` szöveg SHA-256 lenyomatának első bájtja döntsön: 128 alatt `val_select`, egyébként `val_cal`. Ez megközelítőleg 50–50%-os felosztást ad, és az összes azonos \((h,r)\)-ű rekord ugyanabba a részbe kerül. Az algoritmust és a tényleges darabszámokat el kell menteni. A teszt sem a hozzárendeléshez, sem a tanításhoz nem használható.

### 2.2 FB15k-237: bináris kontroll

A [rögzített FB15k-237-változat](https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/tree/617062aaedf53bf4d6b44450a580a96dc30e0632/data/FB15k-237) csak hármasokat ad meg. Itt a forráskonfidenciával súlyozott módszer nem tesztelhető: az egységsúlyú eset kizárólag baseline és a pipeline ellenőrzése. A korábbi projekt RetailRocket-adatait nem kezeljük a tudásgráffal azonos feladatként.

Az entitás- és relációszótár kizárólag a tanítóból épül. A tanításban nem látott végpontú validációs és teszthármasokat a transzduktív értékelésből kihagyjuk, és a kihagyott esetek számát közöljük. Az audit szerinti érték 9 és 28, így **17 526** validációs és **20 438** teszthármas értékelhető. A jelölthalmaz a tanításban látott **14 505** entitás; a teljes eredeti állomány 14 541 entitást tartalmaz. A döntés miatt csak azonos lefedettségű benchmarkszámokkal szabad közvetlenül összehasonlítani.

Az FB15k-237 teljes, lefedett validációja a `val_select`; forráskonfidencia híján itt nem készül a CN15K-hoz tartozó `val_cal`-regresszió.

Mindkét adaton explicit inverz reláció létrehozása nélkül, azonosított forrásverzióval futnak a modellek. A splitfájlok hash-e és a pontos környezet a futási napló része.

## 3. Modellek és veszteségek

Legyen \(P\) a tisztított tanítóélek halmaza, \(c_i\) az \(i\)-edik megfigyelt él forráskonfidenciája, és \(\bar c\) a **tanító** élek konfidenciájának átlaga. Az egyedivé tett pozitív élek súlya

\[
w_i = \frac{c_i}{\bar c}.
\]

A normalizálás miatt a pozitív súlyok teljes tanítóhalmazon vett átlaga egy. A jelen forrásban a konfidencia legalább 0,1, tehát \(\bar c>0\); hibás vagy üres adatra nem szabad alapértelmezett súlyt kitalálni. Az alacsony \(c_i\) így is pozitív példa marad, csak kisebb hatással. Ez **veszteségbeli példasúly**, nem GNN-üzenetátadási élattribútum és nem közvetlen valószínűségi címke.

A közös pontozók:

\[
z_{\text{DistMult}}(h,r,t)=\sum_j h_jr_jt_j+b,\qquad
z_{\text{TransE}}(h,r,t)=-\lVert h+r-t\rVert_1+b.
\]

\(b\) tanulható globális eltolás. Nagyobb \(z\) nagyobb rangsorolási pontszámot jelent; a \(\sigma(z)\) önmagában nem bizonyított valószínűség.

Egy \(B\) méretű pozitív batchhez élenként \(K=5\) sértett hármast készítünk. A **uniform** és **súlyozott** változat közös célfüggvénye:

\[
L = \frac1B\sum_{i=1}^{B}w_i\,\mathrm{softplus}(-z_i)
  + \frac1{BK}\sum_{i=1}^{B}\sum_{j=1}^{K}\mathrm{softplus}(z^-_{ij}).
\]

Uniform esetben minden \(w_i=1\). A negatív tag súlya mindkét változatban változatlan. Az elkülönített pozitív és negatív átlag megakadályozza, hogy a pozitív súlyok bevezetése észrevétlenül az egész veszteség vagy az osztályarány skálázását változtassa meg. Az optimalizáló azonos súlycsökkentést alkalmaz; a mintánkénti súly alkalmazását és a fenti redukciót külön numerikus tesztnek kell igazolnia.

| Változat | Modell | Tanítás célja / szerepe |
|---|---|---|
| D0 | DistMult | Uniform, \(w_i=1\); elsődleges baseline. |
| D1 | DistMult | Tényleges \(c_i/\bar c\); elsődleges módszer. |
| D2 | DistMult | Ugyanazon konfidenciák reláción belüli permutációja, majd azonos normalizálás; hozzárendelési kontroll. |
| D3 | DistMult | UKGE-ihletésű, PSL nélküli regressziós kontroll az alábbi veszteséggel. |
| T0, T1 | TransE | Uniform és tényleges konfidenciasúly; architekturális érzékenységvizsgálat. |

D2-ben a permutáció relációnként külön történik, determinisztikus, a tanítástól és negatívmintázástól független véletlenszám-generátorral. Megőrzi a reláción belüli súlyeloszlást, de nem garantálja a fokszám vagy minden egyéb grafikus jellemző szerinti egyezést.

D3 közvetlenül illeszkedik a forrásjelzésre:

\[
L_{\mathrm{reg}} =
\frac1B\sum_i(\sigma(z_i)-c_i)^2+
\frac1{BK}\sum_{i,j}\sigma(z^-_{ij})^2.
\]

Ebben a negatív minták nullacélja egyszerűsítő feltételezés. D3 nem a teljes UKGE: nincsenek logikai szabályok, és a súlyozás, a veszteségredukció és a tisztított split is eltérhet [2]. Ezért a cikk eredményét nem szabad D3 eredményeként közölni. A D0–D3 összehasonlítás arra válaszol, hogy azonos keretben mit ad az élfontosság-súlyozás, illetve egy egyszerű, konfidenciára tanuló kontroll.

### Negatív minták

Minden pozitív példához egymástól függetlenül a fej vagy a végpont egyenlő eséllyel cserélődik a tanító entitáskészletből. Az eredeti hármast és a **tanítóban ismert** pozitívokat visszautasítjuk; a mintavételezés ismétléssel történhet. Nem nézünk bele a validációs vagy tesztpozitívokba a tanítóminták szűréséhez, így rejtett pozitívból téves negatív előfordulhat. Sikertelen mintagenerálás esetén a program adjon hibát és naplózza az érintett hármast, ne alakítsa át csendben a mintaszámot.

Azonos modell/adat/mag esetén az inicializálás, a batchsorrend és a korszakonként generált negatívok D0–D3, illetve T0–T1 között egyezzenek; a permutációhoz külön véletlenfolyam tartozzon. Így a súlyozás hatása nem keveredik véletlenül más negatívmintákkal.

## 4. Mérőszámok és szűrés

### Elsődleges: forrásjelzéssel fokozott nDCG@10

Egy \((h,r)\) tesztlekérdezésnél minden tanításban látott entitás jelölt végpont. A tanításban és teljes validációban ismert más végpontokat eltávolítjuk; **a tesztben ismert összes, ugyanahhoz a lekérdezéshez tartozó célvégpontot megtartjuk**. A rangsor a nyers \(z\) csökkenő sorrendje. Egy tesztcél nyeresége a teszten belül átlagolt \(c\), minden más jelölté a mérőszám számításához 0:

\[
DCG@10=\sum_{k=1}^{10}\frac{g_k}{\log_2(k+1)},\qquad
nDCG@10=\frac{DCG@10}{IDCG@10}.
\]

Az ideális sorrend ugyanazon tesztcélok csökkenő konfidenciájából képződik. Holtpontszám esetén az érintett pozíciók véletlen sorrendje feletti várható DCG-t kell használni, beleértve a 10. helyet átmetsző holtversenyt. A lekérdezések azonos súllyal szerepelnek az átlagban.

H1-hez csak az előre definiált, legalább két **különböző** tesztkonfidenciájú célválaszt tartalmazó lekérdezések tartoznak; a teljes lekérdezéshalmaz átlagát külön közöljük. A 4. heti audit szerint a tisztított teszten az érintett számlálók **1 723 / 11 129**. A validációban a `val_select` megfelelő lekérdezésein kell a modellt és checkpointot választani; a validációs rangsorban csak a tanító pozitívokat szűrjük ki. A mintanagyságot és az üres vagy túl kicsi részhalmazt expliciten kezelni kell.

Az ismeretlen jelölt 0 nyeresége itt **kiértékelési konvenció**, nem igazolt negatív címke. A nyílt világ miatt egy jó, de nem annotált válasz ronthatja a mért nDCG-t. A metrika csak a megfigyelt tesztcélok relatív értékét ítéli meg.

### Másodlagos rangsorolás

- **Szűrt MRR és Hits@1/3/10** mindkét oldalon, a tanító entitáskészlet teljes jelölthalmazával. A validációs szűrő tanító + `val_select`; a végső tesztszűrő tanító + teljes tisztított validáció + teljes tisztított teszt. A célhármast mindig meg kell tartani. A teszthármasok kizárólag a végső mérőszám szűrésére szolgálnak, nem tanításra vagy modellválasztásra.
- A rangok **realistic** holtversenykezelést használjanak: az optimista és pesszimista rang átlaga. Fej-, végpont- és összesített értékeket, valamint a pontos nevezőket is közöljük.
- CN15K esetén a tesztcélok \(c>0{,}85\), illetve \(c\leq0{,}85\) csoportjaiban külön MRR; a 0,85-ös küszöb a forráscikkből származik, nem teszteredmény alapján választottuk.
- Feltáró MRR-részhalmaz a tisztított teszt azon hármasain, amelyek nem önhurkok és amelyek azonos relációjú fordítottja nem található a tanításban. A szűrt rang ettől még a szokásos összes ismert pozitívot figyelembe veszi. A szimmetrikus vagy aszimmetrikus relációk szemantikáját nem feltételezzük pusztán az azonosítójukból.

### Forráskonfidencia-becslés

A tanított modell befagyasztása után a `val_cal` megfigyelt pozitív élein a nyers pontszámhoz egyetlen, szigorúan monoton leképezést illesztünk:

\[
\hat c=\sigma(a z+b_c),\quad a>0,
\]

az illesztés célja a validációs forráskonfidenciák négyzetes hibája. A teszten a megfigyelt élek \(\hat c\) és \(c\) közötti **MSE és MAE** értékeit közöljük; konstans kontroll a `val_cal` átlagkonfidenciája. Az illesztés nem használ tesztcímkét. Ez a mérés a már megfigyelt élek forrásszámát becsüli, **nem** ellenőrzi a teljes jelölthalmaz igazságvalószínűségének kalibrációját. A nyers rangsorolási metrikákat a leképezés előtt kell számolni.

Eredeti, megbízható negatív igazságcímkék nélkül a Brier-score/ECE csak külön definiált pozitív–szintetikus-negatív mintakeverékre vonatkozhatna. Ilyen feltáró mérés esetén közölni kellene a generálás módját és a mesterséges osztályarányt; azt nem szabad a teljes gráfra kalibrált valószínűségként értelmezni. Ez nem feltétele H1 értékelésének.

## 5. Futtatási és összehasonlítási terv

1. **Megvalósíthatóság:** Python 3.11/3.12 virtuális környezetben ellenőrizni a PyTorch–PyKEEN párost és a rendelkezésre álló számítási eszközt. Egy rövid, nem tesztadatot használó próba alapján idő- és memóriaigényt mérni. A 4. héten GPU vagy futási idő nem volt igazolható.
2. **Alapbeállítás:** 64 dimenzió, 1 024 pozitív példa/batch, \(K=5\), Adam, súlycsökkentés \(10^{-5}\), legfeljebb 100 epoch. Validáció 5 epocha után, 3 javulás nélküli validáció utáni leállítás; a legjobb validációs checkpoint marad meg. A tényleges inicializálást és az esetleges beágyazás-normalizálást is rögzíteni kell, ugyanazon modell variánsainál egyezően.
3. **Korlátozott választás:** adatonként és architektúránként kizárólag az uniform baseline-on, a 42-es maggal válasszunk a \(10^{-3}\) és \(3\cdot10^{-3}\) tanulási ráta közül a `val_select` metrikával: CN15K-n az elsődleges nDCG-vel, FB15k-237-en a szűrt MRR-rel. Egyenlőség esetén a kisebb ráta nyer. A kiválasztott ráta az azonos modell összes variánsára érvényes; ez kontrollált összehasonlítás, de nem állítja, hogy minden variáns külön optimalizált.
4. **Ismétlés:** a rögzített beállítással mindegyik CN15K-változat a 42, 43, 44 maggal fut; a 42-es baseline-választási futás újrahasználható. FB15k-237-en csak a két uniform baseline fut ugyanezen magokkal. Mindegyik modell és mag saját `val_select` checkpointot kap, nem teszt alapján válogatunk.
5. **Költségkeret:** a fenti terv összesen legfeljebb 28 tanítás: CN15K-n 13 DistMult és 7 TransE, FB15k-237-en 4-4. Ha a mérés alapján ez nem fér bele az időkeretbe, a szűkítést a teszt előtt kell dokumentálni; az elsődleges D0/D1 páros, a közös beállítás és a magok megőrzése élvez elsőbbséget. Részleges futásból nem szabad teljes összehasonlítást állítani.
6. **Végső értékelés:** a protokoll, a hiperparaméterek és checkpointok rögzítése után a teszt egyszeri, modellenkénti/magonkénti kiértékelése. Minden eredményhez menteni kell a splitazonosítókat, a források hash-ét, magokat, eszközt, könyvtárverziókat, a kihagyott példák számát és a futásidőt.

A D1–D0 különbséget magonként párosítva, valamint az átlagát és a magok közötti szórást kell közölni. Kiegészítésként a tesztlekérdezések páros bootstrapja számolható, de ez csak a rögzített modellek melletti lekérdezésmintavételi bizonytalanságot közelíti; az élek és entitások függősége, a split és a három tanítási mag varianciája miatt nem tekinthető általános garanciának. D2, D3, T0/T1 és a részhalmazok értékelése feltáró jellegű.

## 6. A következő hetek kézzelfogható lépései

- **5–6. hét:** forrásfájlok beszerzése a feltételek ellenőrzésével; előfeldolgozás és auditálható split; tesztek az ismétlésekre, az OOV-esetekre, a szétválasztásra, a súly–hármas illesztésre és a szűrt rangokra; uniform DistMult/TransE baseline-ok és első validációs eredmények.
- **7–9. hét:** D1, D2, D3, T1 megvalósítása; numerikus veszteségtesztek és kontrollált integráció. A PyKEEN esetleges belső rendezését/egyedivé tételét a konfidenciák összerendelésénél figyelembe kell venni.
- **10–11. hét:** rögzített futtatások, kiértékelés, negatív és nem egyértelmű eredmények dokumentálása; a protokolltól való eltérések feltüntetése.
- **12–14. hét:** a munkaterv szerinti beszámolóvázlat, valós konzulensi visszajelzés után véglegesítés és prezentáció. A végső jelentés csak a ténylegesen elvégzett későbbi munkából és ellenőrzött eredményekből állítható össze.

## 7. A 4. heti adataudit újrafuttatása

A projekt gyökeréből, hálózati kapcsolattal és Python standard library használatával:

```powershell
python research\week04_benchmark_audit.py
python -m unittest discover -s tests -p test_week04_benchmark_audit.py -v
```

Az audit az eredeti nyilvános fájlokat memóriába tölti, ellenőrzi az előre rögzített SHA-256 értéküket, majd JSON-összefoglalót ír. Nem tárolja az adatokat és nem hozza létre a javasolt tanító/validációs/tesztfájlokat. A `--dataset cn15k` vagy `--dataset fb15k237` kapcsolóval egyetlen adatforrás is vizsgálható.
