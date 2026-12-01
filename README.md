# Konfidenciaalapú élsúlyozás linkpredikcióhoz

A projekt azt vizsgálja, hogyan hat a tudásgráf megfigyelt éleihez tartozó
forráskonfidencia a hiányzó élek rangsorolására. A forrásszám nem feltétlenül
kalibrált igazságvalószínűség.

## Előkészítés és ellenőrzés

Python 3.12 és internetkapcsolat szükséges. A projekt gyökeréből, PowerShellben:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.prepare_data --dataset all
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_week0*.py" -v
```

Az előfeldolgozó rögzített verziójú nyilvános forrásokból dolgozik,
SHA-256-tal ellenőrzi a letöltéseket, és a `data/raw/`, illetve
`data/processed/` könyvtárba ír. Eltérő meglévő feldolgozott fájlt nem ír
felül. Az adatok továbbadása előtt az eredeti források licencfeltételeit
külön ellenőrizni kell. A CN15K forrástárolója nem tartalmaz licencet, ezért a
nyilvános tároló csak a `data/processed/*/manifest.json` fájlokat tartalmazza;
mivel az előfeldolgozó eltérő manifestet sem ír felül, a fenti parancs a
felosztásokat egyben bájtpontosan ellenőrzi is.

## 5–6. heti validációs pilotok

Mindkét adaton és modellen elkészült egy rövid, öt epochás validációs pilot.
Az alábbi parancsok új kimeneti könyvtárba indítanak ismétlést.

```powershell
.\.venv\Scripts\python.exe -m src.train_distmult --output-dir results\week05_reproduction
```

Az egyenletes súlyú, öt epochás DistMult-próba csak a tanító és a
modellválasztó validációs adatot tölti be; a tesztet nem értékeli ki.
A TransE, illetve az FB15k-237 bináris kontroll ugyanebből a futtatóból
indítható például az alábbi módon:

```powershell
.\.venv\Scripts\python.exe -m src.train_distmult --model transe --data-dir data\processed\fb15k237 --output-dir results\week06_fb15k237_transe_reproduction
```

A parancs nem ír felül korábbi futást: ismétléshez új kimeneti könyvtárat
kell megadni. A `result.json` tárolja a beállításokat, metrikákat,
csomagverziókat, adat- és kódlenyomatokat, valamint a checkpoint lenyomatát;
a `checkpoint.pt` a munkakönyvtárban marad, de nem kerül verziókezelésbe.
A jelenlegi parancssori futtató a négy futtatási forrásfájlt a
`source_snapshot.zip` állományba is elmenti, az archívum SHA-256 értékét
pedig az eredményben rögzíti. A program a tanítás elején, végén és
közvetlenül a mentés előtt összeveti a lemezen lévő forrásokat, és eltéréskor
leáll; a két ellenőrzés között visszaállított változás nem feltétlenül
észlelhető. Az archívum nem tartalmazza a függőségeket vagy az adatokat, és
önmagában nem bizonyítja a teljes futtatási környezet azonosságát. A korábbi
futásokhoz nem visszamenőleg készült.
A DistMult és a TransE minden jelöltpontozása hibával leáll nem véges
eredmény esetén, még a PyKEEN szűrése előtt.
A többmagos végső összehasonlítás későbbi feladat.

## 7. hét: konfidenciasúlyozás

A `--weighting confidence` a CN15K pozitív tanítóéleit a teljes
tanítóhalmazon számított átlagkonfidenciával normalizálva súlyozza; a
negatív veszteségtag változatlan. Az alapértelmezett `--weighting uniform`
megtartja a korábbi baseline viselkedését. Az FB15k-237 nem tartalmaz
konfidenciacímkéket, ezért azon a konfidenciás mód hibával leáll.

Azonos beállítású, validációs D0/D1 próba külön kimeneti könyvtárakba:

```powershell
.\.venv-rocm\Scripts\python.exe -m src.train_distmult --device cuda --weighting uniform --epochs 20 --output-dir results\week07_uniform_reproduction
.\.venv-rocm\Scripts\python.exe -m src.train_distmult --device cuda --weighting confidence --epochs 20 --output-dir results\week07_confidence_reproduction
```

CPU-hoz használd a `.venv` értelmezőt és a `--device cpu` kapcsolót. A
`result.json` a súlyozás módját, D1 esetén a tanítóátlagot és súlytartományt,
valamint a GPU maximálisan lefoglalt memóriáját is rögzíti. A kapott pontszámok nem kalibrált igazságvalószínűségek.

## 8. hét: reláción belüli permutációs kontroll

A `--weighting relation_permuted` a D1-gyel azonos, teljes tanítóhalmazon
normalizált pozitív súlyokat egyszer, reláción belül permutálja. Így minden
reláció pontos súlymultihalmaza változatlan, de a súlyok élekhez rendelése
általában más. A mód CN15K-konfidenciát igényel, FB15k-237-en hibával leáll.
A hozzárendelés a teljes tanításra rögzített, és a külön CPU-véletlenfolyam
alapmagja `seed + 300000`; a `--permutation-seed` külön is megadható.
Azonos modellmag mellett a pozitívsorrend és a negatívminták változatlanok.
Az összehasonlítás a futások közös tanítási lépéseire vonatkozik.

```powershell
.\.venv-rocm\Scripts\python.exe -m src.train_distmult --device cuda --weighting relation_permuted --seed 42 --epochs 20 --output-dir results\week08_d2_reproduction
.\.venv-rocm\Scripts\python.exe -m src.train_distmult --device cuda --weighting relation_permuted --seed 42 --permutation-seed 400042 --epochs 20 --output-dir results\week08_d2_alternative_reproduction
```

A `result.json` tárolja az effektív permutációs magot, az áthelyezett
sorindexek, illetve a ténylegesen megváltozott konfidenciák és float32 súlyok
számát. A `source_indices_sha256` a célok feldolgozott sorrendjében felsorolt
forrásindexek vesszővel elválasztott, záró sortörés nélküli ASCII-szövegének
lenyomata. Ismétlődő értékek miatt az áthelyezett index nem feltétlenül
jelent megváltozott súlyt.

A permutáció nem őrzi meg feltétlenül a konfidencia és a gráfszerkezet
kapcsolatát. A néhány kontrollfutás nem formális permutációs próba és nem
végső tesztértékelés. Újabb ismétléshez ismét új kimeneti fájl szükséges.

## 9. hét: regresszió, rétegzett kontroll és TransE

A `--objective confidence_regression` a DistMult pozitív pontszámának
szigmoidját a tanító konfidenciához, a szintetikus negatívokét nullához
illeszti; a két négyzetes hibatag külön átlagolódik. A nulla negatív cél
feltételezés, nem ellenőrzött hamisság. Az alapértelmezett `classification`
cél változatlan. A regresszió CN15K-konfidenciát igényel, és nem kombinálható
a pozitív élek súlyozásával.

A `--weighting relation_loop_permuted` a D1 súlyait a reláció és az
önhurok-jelző által meghatározott blokkokon belül permutálja. A blokkok
súlymultihalmaza pontosan megmarad, de például a fokszám szerinti kapcsolat
nem feltétlenül. A véletlenfolyam és a `--permutation-seed` kezelése a
relációs kontrolléval azonos. A T1 TransE továbbra is a
`--model transe --weighting confidence` kombinációval indítható.

```powershell
.\.venv-rocm\Scripts\python.exe -m src.train_distmult --device cuda --objective confidence_regression --seed 42 --epochs 20 --output-dir results\week09_d3_reproduction
.\.venv-rocm\Scripts\python.exe -m src.train_distmult --device cuda --weighting relation_loop_permuted --seed 42 --epochs 20 --output-dir results\week09_d2s_reproduction
.\.venv-rocm\Scripts\python.exe -m src.train_distmult --device cuda --model transe --weighting confidence --seed 42 --epochs 20 --output-dir results\week09_t1_reproduction
```

Mindhárom új könyvtárat igényel. A `result.json` a célfüggvényt és D3
tanítócéljainak statisztikáit, illetve D2S blokktípusát és a permutáció
lenyomatát is tárolja. Az alapértelmezett cél és a GPU-s jelöltpontozás
változatlan; a TransE egyező float32/float64 típusú CPU-kiértékelése L1
`torch.cdist` használatával gyorsabb. Vegyes típuson a korábbi kifejezés
fut.

Az elemzés a helyi 7–9. heti pilotokat, forrásarchívumokat, checkpointokat
és változatlan feldolgozott adatokat igényli; ellenőrzi a lenyomatokat és a
kiválasztott validációs metrikákat. Az elkészült
[validációs elemzés](results/week09_validation_analysis.json) a páros
összevetéseket, tanulási görbéket és szerkezeti csoportokat is tartalmazza.

Ez a megőrzött 42-es D3-pilottal veti össze a tanulási pályát; nem az eredeti
modellválasztó checkpoint helyettesítője. A 42-es ismétlés 20. epocháján
a jelöltpontszámok összeomlása megfigyelhető; ez a konkrét D3-beállításra,
nem a teljes UKGE-módszerre vonatkozik. Sem a nyers szigmoid, sem a kevés permutációs kontroll nem
bizonyít kalibrációt vagy oksági hatást; ezek nem teszteredmények.

## 10. hét: baseline-tanulásiráta kiválasztása

A rögzített 4. heti protokoll
szerint csak az egységsúlyú, 42-es magú baseline-on hasonlítjuk össze az
Adam `0.001` és `0.003` tanulási rátát, külön a CN15K/FB15k-237 és a
DistMult/TransE párokban. A CN15K-választási metrika az eltérő
konfidenciájú lekérdezések lineáris nDCG@10 átlaga; FB15k-237-en a teljes,
lefedett `validation_select` kétoldali szűrt MRR. Minden egyéb beállítás
azonos: 64 dimenzió, 1 024 pozitív példás batch, öt negatív, `1e-5`
súlycsökkentés, legfeljebb 100 epocha, öt epochánkénti validáció és
három sikertelen javulás utáni leállítás.

Az előzetes terv, a hash-elt bemenetek, a kizárások és az értelmezési
korlátok a 10. heti előregisztrációban szerepelnek.
Új, egyedi könyvtárat kell használni; az alábbi PowerShell
ciklus végrehajtja a nyolc előre rögzített futást:

```powershell
$python = ".\.venv-rocm\Scripts\python.exe"
$runs = @(
  @{ data = "cn15k"; model = "distmult"; lr = "0.001"; tag = "lr1e-3" },
  @{ data = "cn15k"; model = "distmult"; lr = "0.003"; tag = "lr3e-3" },
  @{ data = "cn15k"; model = "transe";  lr = "0.001"; tag = "lr1e-3" },
  @{ data = "cn15k"; model = "transe";  lr = "0.003"; tag = "lr3e-3" },
  @{ data = "fb15k237"; model = "distmult"; lr = "0.001"; tag = "lr1e-3" },
  @{ data = "fb15k237"; model = "distmult"; lr = "0.003"; tag = "lr3e-3" },
  @{ data = "fb15k237"; model = "transe";  lr = "0.001"; tag = "lr1e-3" },
  @{ data = "fb15k237"; model = "transe";  lr = "0.003"; tag = "lr3e-3" }
)
foreach ($run in $runs) {
  $out = "results\week10_lr_select_$($run.data)_$($run.model)_$($run.tag)_seed42_e100"
  & $python -m src.train_distmult --data-dir "data\processed\$($run.data)" `
    --model $run.model --device cuda --weighting uniform --epochs 100 `
    --learning-rate $run.lr --seed 42 --threads 4 --output-dir $out
  if ($LASTEXITCODE -ne 0) { throw "Training failed: $out" }
}
```

Az elemző kizárólag a tanítót és a `validation_select` részhalmazt tölti
be; a `validation_calibration` és a teszt címkéit nem olvassa. A nagyobb
kiválasztási metrika nyer, pontos egyezésnél a kisebb ráta; a
modellválasztásra használt validáció nem független teljesítménybecslés.
A hárommagos módszer-összehasonlítás, kalibráció és végső tesztértékelés
a 11. hét feladata. Mind a nyolc futás és validációs újraszámítás
elkészült; a választott ráták CN15K DistMult `0.001`, CN15K TransE
`0.003`, FB15k-237 DistMult `0.001`, FB15k-237 TransE `0.001`.
Az eredményeket, leállási epochákat és korlátokat, a tételes,
hash-ellenőrzött adatot pedig a
[géppel olvasható validációs összesítő](results/week10_learning_rate_selection.json)
tartalmazza. Ezek kiválasztási validációs eredmények; teszt- és
kalibrációs címkék nem kerültek kiértékelésre.

## 11. hét: rögzített, többmagos kiértékelés

A 11. heti előregisztráció a
10. héten kiválasztott rátákkal írja elő a 42/43/44 magos
összehasonlítást, a teljes tesztszűrést és a külön
`validation_calibration` pozitívjain illesztett szigorúan monoton
forráskonfidencia-becslést. A D2S feltáró kontroll, nem az elsődleges
hipotézis. A seed-42-es uniform baseline-ok a 10. hétből újrahasznosulnak.

A futtatás és a rögzített egyszeri tesztértékelés elkészült. A CN15K
DistMult elsődleges D1−D0 különbsége a három magon rendre
`+0.00982687`, `+0.01207080`, `+0.00979731`; a páros átlag `+0.01056500`.
A másodlagos D1−D2 átlag `+0.00744974`. Ezek egyetlen tisztított
tesztsplit három modellmagján mért eredmények, nem általános oksági
bizonyítékok. A H2 besorolását a teszt előtti pontosítás
az eredeti 4. heti protokollnak megfelelően tisztázza.

## 12. hét: írásbeli beszámoló (v0) és konzultáció

A beszámoló (`report/szabo_gergo_onlab2_beszamolo.tex`) a hivatalos
TMIT-sablonnal készül; személyes adatai (Neptun-kód) miatt a forrása, a PDF
és a konzultációs anyag nem része a nyilvános tárolónak. Minden szám, a fő
táblázat és mindkét ábra a zárolt 11. heti fájlokból generálódik a
`report/generated/` könyvtárba; a generátor a lenyomatokat ellenőrzi, és
eltérésnél leáll. A `report/generated/` tartalmát kézzel nem szabad
szerkeszteni. A generátorhoz előbb a fenti `src.prepare_data` parancs kell.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-report.txt
.\.venv\Scripts\python.exe research\week12_report_artifacts.py
Set-Location report
tectonic --keep-logs szabo_gergo_onlab2_beszamolo.tex
Set-Location ..
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_week12_*.py" -v
```

A fordítást [Tectonic](https://tectonic-typesetting.github.io/) 0.17.0-val
(XeTeX, TeX Gyre betűkészletek) ellenőriztem.


## AMD GPU Windows alatt

A ROCm build PyTorch alatt a GPU-t a `cuda` eszköznéven mutatja. A
futtató ellenőrzi, hogy GPU-művelet végrehajtható-e, a tanítást a GPU-n
végzi, a validációt CPU-n számolja, és az eredményben rögzíti a ROCm
backend nevét, a HIP-verziót és a GPU-modellt. A `--device auto` GPU-t
választ, ha elérhető, egyébként CPU-ra vált. A VS Code Python-értelmezőjét
külön is a `.venv-rocm` környezetre kell állítani, ha a szerkesztő GPU-s
projektfüggőségeket nem találja; a fenti parancsok ettől függetlenül a
megadott értelmezőt használják.