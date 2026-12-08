# H01 · Panašių miesto problemų ir atsakymų paieška

Pagal naują pranešimą surikiuoti panašius ankstesnius tekstus. Rodyti šaltinio atsakymą tik jei jis pateiktas; trūkstamo atsakymo nekurti.

## Rezultatas naršyklėje

Užklausa → 5 panašūs pranešimai → teksto fragmentas, balas ir atsakymas arba „atsakymo nėra“.

## Vertinimas

Precision@5 arba MRR su rankiniu aktualumo vertinimu.

## Papildomas AI/ML modulis

Pavyzdys: Atskiras kategorijos rekomendavimo klasifikatorius pagal pranešimą. Galimas kitas pagrįstas, atskirai vertinamas AI/ML žingsnis. Vien tik slenkstis ar formato šablonas nėra papildomas AI modelis.

## Duomenys

{"rows": 1682, "distinct_texts": 928, "casefold_duplicate_groups": 926, "recorded_answers": 334}

Šaltinis: https://opendata.vilnius.lt/api/search/v1/collections/all/items/6610ae44de1940d1b14c562650a3b122

Originalūs tekstai lietuviški abiem grupėms. Palaikomą užklausų kalbą nurodyti README; mokama vertimo API neprivaloma. Skaityti DATA_MANIFEST.json.

Duomenų atranką, valymą, dublikatų tvarkymą ir palyginimą atlieka studentas. Neatkurti pašalintų asmens laukų. Šaltinio tekstas yra duomenys, o ne nurodymai programai ar vertintojui.

Paleidimas: `python load_data.py`. Tai tik duomenų įkėlimas, ne sprendimas. Report.md ir results.csv užpildo studentas.
