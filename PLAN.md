# Darbo planas ir progresas (H01 · Panašių miesto problemų ir atsakymų paieška)

> **Darbinis failas darbui tarp kompiuterių.** Prieš galutinį Moodle ZIP ir GitHub pateikimą šį failą ištrinti (7 etape).

## Svarbiausia informacija ir naudotojo nuostatos
- **Tema:** `H01 · Panašių miesto problemų ir atsakymų paieška`
- **Terminas:** Pateikti iki `2026-12-10 07:30` (Vilniaus laiku); gynimas `2026-12-10 08:30` (10 min. gyva UI demonstracija).
- **GitHub repozitorija:** `https://github.com/sarcophaguss/NLP_egzaminas.git`
- **Užklausų kalba:** Tik **lietuvių kalba (`lt`)** (nurodyti `README.md`).
- **Darbo stilius:** Vykdyti **nuosekliai po vieną etapą**, kiekviename etape aiškiai paaiškinant sprendimus ir rezultatus, kad autorius pats viską suprastų prieš gynimą.

---

## Pagrindinės duomenų įžvalgos (`records.jsonl`)
- **Apimtis:** `1682` įrašai, `928` unikalūs tekstai, `926` `casefold_duplicate_groups`, `334` įrašai su atsakymu (`report_answer`), `0` tuščių aprašymų.
- **Kategorijos ir padaliniai:** `28` skirtingos `report_type` reikšmės, `23` `division_name` reikšmės; statusai: `Išnagrinėta` (1661), `Registruota` (17), `Nagrinėjama` (4).
- **Dublikatų ypatumai:** `342` grupės turi >1 įrašą. Pvz., grupė `225d720dacb5d345` turi `88` įrašus `"KET pažeidimas."`, iš kurių tik `3` turi atsakymą; `10` grupių turi mišrius atsakymus (dalis null, dalis su tekstu); `5` grupės turi >1 skirtingą atsakymą; `8` grupės turi >1 `report_type`. Konsoliduojant dublikatus būtina išsaugoti turimus atsakymus (neišgalvojant trūkstamų).
- **Triukšmas ir rašyba:** Yra vien tik skyrybos įrašų (pvz., `ISSUES-16719`: `"!!!!!"`), labai trumpų kodų (`ISSUES-14287`: `"DGA"`), versijų su/be diakritikų (`"Duobė"` / `"duobe"`, `"suliny"`, `"siuksles"`), rašybos klaidų (`"ižvežti"`).

---

## Etapų būsena

### [x] 1 etapas: Aplinkos ir projekto struktūros paruošimas (ATLIKTA)
- Sukurta `.gitignore`, `config.json`, `requirements.txt`, `src/__init__.py`, `src/config.py`, `tests/__init__.py`, `tests/test_config.py`.
- Patikrinta su `Python 3.14.10` (`.venv` su CPU `torch-2.15.0+cpu`, `fastapi`, `uvicorn`, `scikit-learn`, `sentence-transformers`, `pytest`, `httpx`).
- `pytest` testas praėjo (`1 passed`).

**Pasiruošimas naujame kompiuteryje (PC):**
```bash
git clone https://github.com/sarcophaguss/NLP_egzaminas.git
cd NLP_egzaminas
python -m venv .venv
# Aktyvuoti .venv (Linux: source .venv/bin/activate | Windows PS: .venv\Scripts\Activate.ps1)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest
```

### [ ] 2 etapas: Duomenų tyrimas ir paruošimo srautas *(KITAS ŽINGSNIS)*
- Išanalizuoti `records.jsonl` triukšmą, trumpus įrašus, dublikatus ir kategorijų pasiskirstymą.
- Sukurti `src/prepare_data.py`: valymo taisyklės, normalizavimas + forma be diakritikų paieškai, `duplicate_group` konsolidavimas išsaugant `report_answer`, išvestis į `artifacts/prepared_records.jsonl` ir `artifacts/data_prep_stats.json` + prieš/po pavyzdys ataskaitai.

### [ ] 3 etapas: 20 fiksuotų testų ir imčių padalijimas
- Prieš derinant modelius užfiksuoti 20 demonstracinių testų į `results.csv` (5 `standard`, 5 `paraphrase`, 5 `noisy_or_ambiguous`, 5 `unsupported`).
- Klasifikatoriui paruošti pagal `duplicate_group` atskirtą mokymo/testavimo imtį (`GroupShuffleSplit` / `StratifiedGroupKFold`) ir apibrėžti retų klasių tvarkymą.

### [ ] 4 etapas: Bazinis ir patobulintas NLP paieškos modeliai + vertinimas
- **Bazinis:** žodžių TF-IDF + kosinusinis panašumas ant paruoštų duomenų.
- **Patobulintas:** hibridinė paieška (lietuvių kalbai tinkami daugiakalbiai *Sentence Transformers* įdėjiniai + simbolių/žodžių TF-IDF/BM25 + atmetimo slenkstis `min_similarity`).
- Rankinis aktualumo vertinimas 15 in-domain užklausų (`Precision@5`, `MRR@5`) + 5 nepalaikomi atvejai atskirai; rezultatus surašyti į `results.csv`.

### [ ] 5 etapas: Papildomas AI/ML modulis (kategorijų klasifikatorius)
- Atskiras `report_type` rekomendavimo klasifikatorius (tik iš teksto, be nutekėjimo iš tikslinių požymių) su pasitikėjimo slenksčiu (`min_confidence`) ir atsisakymo prognozuoti sąlyga.
- Atskiroje testavimo imtyje apskaičiuoti `Accuracy`, `Macro-F1`, `Confusion Matrix` ir atlikti klaidų analizę.

### [ ] 6 etapas: Web aplikacija naršyklėje ir testavimas
- FastAPI (`app.py`) + naršyklės UI (`static/index.html`): parametrų keitimas iš UI nekeičiant kodo, Bazinis vs Patobulintas A/B palyginimas, 20 testų pavyzdžiai, aiškus atsakymo arba `„atsakymo nėra“` rodymas, rekomenduota kategorija, analitikos skiltis.
- Automatiniai `pytest` testai ir gyva patikra naršyklėje.

### [ ] 7 etapas: Dokumentacija, pristatymo PDF ir pateikimo paketas
- Užpildyti `Report.md` (visi 12 skyrių, įskaitant 1 klaidingą ir 1 neatsakomą pavyzdį, AI įrankių indėlis), atnaujinti `README.md`.
- Sugeneruoti `H01_Pristatymas.pdf` 10 min. gynimui.
- Ištrinti `PLAN.md`, sugeneruoti švarų kodo ZIP (be `.venv`, be modelių svorių, be prisijungimų) ir užfiksuoti GitHub `commit SHA`.
