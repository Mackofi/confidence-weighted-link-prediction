# 11. hét – rögzített futtatási és értékelési terv

Ez a terv az új, többmagos futások és a végső teszteredmények megtekintése
előtt készült. A [4. heti protokoll](week04_experiment_protocol.md)
elsődleges H1 kérdését és a [10. heti kiválasztást](week10_research_memo.md)
nem módosítja. Az 5–10. heti feltáró validációs pilotok eredményei már
ismertek; a jelen terv ezért nem jelent teljesen eredményvak kutatást.

## Futtatás

CN15K: D0/D1/D2/D3 DistMult és T0/T1 TransE, mindhárom 42/43/44
modelmaggal. D0 uniform, D1 tényleges konfidenciasúly, D2 reláción belül
permutált súly, D3 uniform regressziós cél; T0 uniform, T1 tényleges súly.
A 9. héten bevezetett D2S `(reláció, önhurok-e)` blokkon belül permutált
kontrollt külön **feltáró** bővítésként szintén három maggal futtatom.
FB15k-237: kizárólag uniform DistMult és TransE, mindhárom maggal.

Az egyező seed-42-es uniform baseline a 10. hétből újrahasználható. Így
a heti kiegészítés 23 új futás (14 CN15K DistMult, 5 CN15K TransE és
2-2 FB15k-237 DistMult/TransE); a végső összehasonlítás 27 checkpointot
tartalmaz, a teljes kétjelöltes 10. heti hangolással összesen 31 tanítás
(az eredeti terv 28-hoz képest három D2S-sel több). A 10. heti eredmények
és kód hashét a futások előtt ellenőrzöm; az adatokból csak a tanítót és
`validation_select`-et használom a tanításhoz és checkpoint-választáshoz.

Fix tanulási ráta: CN15K DistMult 0.001, CN15K TransE 0.003,
FB15k-237 DistMult és TransE 0.001. Minden egyéb beállítás a 4. heti
protokollé: 64 dimenzió, 1 024 pozitív/batch, öt negatív, Adam,
1e-5 súlycsökkentés, legfeljebb 100 epocha, öt epochánkénti validáció,
három sikertelen javulás utáni leállítás. D2 és D2S alapértelmezett
permutációs magja `300000 + modelmag`. A változatok külön saját
`validation_select` checkpointot kapnak. A seed-42-es LR-választás
nem vált újra a többi mag vagy a súlyozott változatok eredménye alapján.

## Végső értékelés és elemzés

Az összes checkpoint, forrás, manifest és kimeneti eljárás rögzítése és
ellenőrzése előtt nincs tesztkiértékelés. Az értékelési program
egyszeri új kimeneti fájlba ír, és meglévő kimenetet nem ír felül.
A CN15K elsődleges eredménye a distinct-confidence tesztlekérdezések
lineáris nDCG@10 átlaga. Az összes tesztcél megmarad, míg a tanító és
teljes validáció egyéb ismert céljait kizárjuk. A másodlagos realistic
head/tail szűrt MRR és Hits@1/3/10 szűrője a tanító, teljes validáció és
teljes teszt. Közöljük az összes lekérdezés nDCG-jét, a `c > 0.85`
és `c <= 0.85` csoportot, valamint a nem önhurok és tanításban nem
fordított csoportot. FB15k-237-en a teljes lefedett teszt kétoldali
szűrt MRR/Hits a kontroll.

A fő összehasonlítás D1−D0 magonként és az átlag + minta-szórás a három
páros különbségen. D2, D2S, D3, T1−T0 és minden rétegzés feltáró.
Opcionálisan minden magra 2 000, seed `110000 + modelmag` értékű páros
lekérdezés-bootstrap ad 2.5/97.5 percentiliseket, de csak a rögzített
modellpár feltételes lekérdezésvarianciájára; nem p-érték, nem a mag- vagy
splitvariancia becslése és nem oldja meg a gráfbeli függést.

Minden CN15K checkpoint befagyasztása után a 7 340 `validation_calibration`
pozitív pontszámából külön illesztjük a szigorúan monoton
`sigmoid(a*z+b), a>0` leképezést, MSE-céllal; az optimizálás
standardizált pontszámokon determinisztikus többkezdéses SciPy
least-squares módszerrel történik, korlátokkal a numerikus megbízhatóság
érdekében. Rögzített induló meredekségek `0.01, 0.1, 1, 10` a
standardizált skálán, intercept a `val_cal` átlagának logitja; meredekség
`[1e-8, 100]`, intercept `[-30, 30]`, legfeljebb 5000 kiértékelés.
Az egyes indulásokból a sikeres legkisebb validációs MSE nyer.
Az illesztési hiba vagy degenerált pontszám nem alakítható sikernek:
az illesztés leáll és az ok dokumentálandó. A korlátközeli megoldást
jelölni kell. Az összehasonlító konstans kizárólag a `val_cal` átlagából
származik. A teszt MSE/MAE az ismert pozitív élek forrásszámát jellemzi,
nem a teljes gráf igazságvalószínűségének kalibrációját; rangsorolás a
nyers pontszámokon történik.

## Megvalósítási és értelmezési kontroll

A splitfájlok hash-ét és számosságát, diszjunktságát, a kiszűrt OOV
darabszámokat, teljes jelölthalmazt és checkpoint-hash-eket ellenőrizni
kell. Apró mesterséges példákon ellenőrzendő a célok megőrzése, szűrés,
holtverseny a 10. pozíción, realistic rang, konfidenciarétegezés,
kalibráció izolációja és korlátos illesztés. Eltérést, futási hibát vagy
hiányzó checkpointot meg kell őrizni és közölni; részleges futásokból nem
állítható teljes összehasonlítás. A teszteredmény utólag nem változtathat
sem a kiválasztáson, sem a kísérleti kérdésen.

Brunink és mtsai. (2025) rámutatnak, hogy lekérdezésen belül jó rangsor
nem garantálja a nyers KGE-pontszámok lekérdezések közti
összehasonlíthatóságát: [The ART of Link Prediction with KGEs](https://proceedings.mlr.press/v284/brunink25a.html).
Ez alátámasztja a rangsor és a megfigyelt forráskonfidencia-becslés
elkülönített, korlátozott értelmezését.
