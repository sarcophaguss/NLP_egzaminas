# H01 · Panašių miesto problemų ir atsakymų paieška

Pagal naują pranešimą surikiuoti panašius ankstesnius tekstus. Rodyti šaltinio atsakymą tik jei jis pateiktas; trūkstamo atsakymo nekurti.

- **Palaikoma užklausų kalba:** tik **lietuvių kalba (`lt`)** (atpažįstamos ir užklausos be lietuviškų diakritikų). Užklausos kita kalba (pvz., `en`), grynas triukšmas ar temos neatitinkantys klausimai atmetami.
- **Rezultatas naršyklėje:** užklausa → iki 5 panašių pranešimų (`tekstas`, `panašumo balas`, `kategorija`, `padalinys` ir šaltinio atsakymas arba `„atsakymo nėra“`) + rekomenduota pranešimo kategorija (`report_type`).

## Sistemos architektūra

- `app.py` ir `static/index.html` – FastAPI web serveris ir naršyklės sąsaja (A/B palyginimas *Bazinis vs Patobulintas*, parametrų keitimas iš UI nekeičiant kodo, 20 testų paleidimas, analitika).
- `src/config.py` ir `config.json` – konfigūracijos įkėlimas ir numatytieji hiperparametrai.
- `src/prepare_data.py` – duomenų valymas (`min_alpha_chars=3`), Unicode/be-diakritikų normalizavimas ir `duplicate_group` konsolidavimas išsaugant `report_answer`.
- `src/split_data.py` – `StratifiedGroupKFold` padalijimas pagal `duplicate_group` ir retų klasių (`<15`) atskyrimas.
- `src/retrieval.py` – bazinis žodžių TF-IDF ir hibridinis (`BAAI/bge-m3` + `char_wb`/žodžių TF-IDF + atmetimo filtrai) paieškos variklis.
- `src/evaluate_retrieval.py` – 20 testų vertinimas (`Precision@5`, `MRR@5`, nepalaikomų atmetimas) į `results.csv` ir `artifacts/retrieval_eval.json`.
- `src/classifier.py` – papildomas AI/ML modulis: tekstinis `report_type` klasifikatorius su `min_confidence = 0.35` atsisakymo slenksčiu.
- `tests/` – `20` automatinių `pytest` testų.

## Duomenys

`{"rows": 1682, "distinct_texts": 928, "casefold_duplicate_groups": 926, "recorded_answers": 334}`

- Šaltinis: https://opendata.vilnius.lt/api/search/v1/collections/all/items/6610ae44de1940d1b14c562650a3b122
- Originalūs tekstai lietuviški; licencija ir apribojimai aprašyti [DATA_MANIFEST.json](DATA_MANIFEST.json).
- Po paruošimo (`artifacts/prepared_records.jsonl`): `925` konsoliduoti įrašai (`215` su atsakymu, `27` kategorijos).

## Diegimas ir paleidimas

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
# CPU režimui (be CUDA):
# pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Paruoštų duomenų atnaujinimas ir vertinimas (nebūtina, jei `artifacts/` failai jau yra; pirmą kartą paleidus modelis `BAAI/bge-m3` parsiunčiamas iš Hugging Face ir sukešuojamas į `artifacts/embeddings_cache.npy` bei `artifacts/category_classifier.joblib`):

```bash
python -m src.prepare_data
python -m src.split_data
python -m src.evaluate_retrieval
python -m src.classifier
```

Testų paleidimas ir Web aplikacija:

```bash
pytest -v
python app.py
```

Naršyklėje atidaryti `http://127.0.0.1:8000`.
