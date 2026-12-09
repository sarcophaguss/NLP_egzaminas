# H01 · Panašių miesto problemų ir atsakymų paieška

Trumpi atsakymai pagal faktinį darbą. Remtis CSV / kodu / README; ekrano nuotraukų nereikia.

## Problema

Tikslas – pagal naują gyventojo pranešimą apie miesto problemą lietuvių kalba (`lt`) rasti ir surikiuoti 5 panašiausius ankstesnius pranešimus iš Vilniaus atvirųjų duomenų rinkinio. Jei šaltinyje užfiksuotas institucijos atsakymas (`report_answer`), jis pateikiamas toks, koks yra; kai atsakymo nėra – aiškiai rodoma `„atsakymo nėra“`, nieko neišgalvojant. Papildomas AI/ML modulis pagal pranešimo tekstą rekomenduoja problemos kategoriją (`report_type`) arba atsisako prognozuoti esant žemam pasitikėjimui.

## Duomenys

- **Šaltinis:** [records.jsonl](records.jsonl) (`1682` įrašai, `928` unikalūs tekstai, `926` `casefold` dublikatų grupės, `334` įrašai su atsakymu, `28` skirtingos `report_type` reikšmės; žr. [DATA_MANIFEST.json](DATA_MANIFEST.json)). Licencija: CC BY 4.0 (Vilniaus miesto savivaldybės atvirieji duomenys).
- **Valymas ir normalizavimas ([src/prepare_data.py](src/prepare_data.py)):**
  - Atliktas Unicode `NFKC` ir tarpų normalizavimas, sukurti paieškos laukai `search_text` (mažosiomis raidėmis) ir `search_text_ascii` (be lietuviškų diakritikų ir skyrybos, kad veiktų užklausos be `ąčęėįšųūž`).
  - Pagal `min_alpha_chars = 3` atmestas `1` gryno triukšmo įrašas (`ISSUES-16719`: `"!!!!!"`), išlaikytas trumpas prasmę turintis akronimas `"DGA"` (*didelių gabaritų atliekos*, 3 raidės).
- **Dublikatų konsolidavimas:** sujungti `756` pertekliniai įrašai pagal `duplicate_group` iki **`925` unikalių įrašų** ([artifacts/prepared_records.jsonl](artifacts/prepared_records.jsonl)). Išsaugoti visi turimi atsakymai (`215` įrašų su atsakymu, įskaitant `10` grupių su mišriais `null`/teksto atsakymais ir `5` grupes su keliais skirtingais atsakymais), o `8` grupėse su konfliktuojančiomis kategorijomis parinktas daugumos balsas (pašalinta klaidinga 1 įrašo kategorija *„Beglobių gyvūnų gaudymas“*, liko `27` kategorijos).
- **Prieš / po pavyzdys ([artifacts/data_prep_stats.json](artifacts/data_prep_stats.json)):** grupė `225d720dacb5d345` (`"KET pažeidimas."`) prieš konsolidavimą turėjo `88` eilutes (tik `3` iš jų turėjo atsakymą), o po konsolidavimo tapo `1` įrašu (`ISSUES-00237`, `group_size: 88`) su išsaugotu atsakymu `"Dėkojame už pranešimą."` ir be diakritikų lauku `"ket pazeidimas"`.

## NLP metodai

- **Bazinis paieškos modelis (`mode="baseline"`):** žodžių TF-IDF (`TfidfVectorizer(ngram_range=(1, 2))`) ant normalizuoto teksto (`search_text`) + kosinusinis panašumas.
- **Patobulintas hibridinis modelis (`mode="hybrid"`):**
  - **Semantinė šaka:** daugiakalbis įdėjinių modelis `BAAI/bge-m3` (veikiantis ant GPU/CPU; korpuso vektoriai kešuojami).
  - **Leksinė šaka be diakritikų:** `0.60 * char_wb(3–5)` + `0.40 * word(1–2)` TF-IDF ant `search_text_ascii` (atsparumas rašybos klaidoms ir diakritikų trūkumui).
  - **Sujungimas:** `score = semantic_weight * semantic_score + (1 - semantic_weight) * lexical_score` (numatytasis `semantic_weight = 0.65`).
  - **Atmetimo filtrai:** minimalus raidžių skaičius (`min_alpha_chars = 3`), kalbos patikra (`lt` palaikymas per `is_likely_non_lithuanian`) ir panašumo slenkstis `min_similarity = 0.42`.
- **Kodėl pakeistas modelis iš pradinio `multilingual-e5-small`:** testuojant `e5-small` kosinusiniai panašumai susispaudė siaurame `[0.72, 0.94]` intervale ir neskyrė lietuviškų perfrazavimų (*„nelegalių piešinių“* ↔ *„grafičiais“*), o `BAAI/bge-m3` pasiekė aiškų atskyrimą tarp tikrų atitikmenų (`0.68–1.00`) ir už srities ribų esančių tekstų (`0.44–0.49`).

## Įgyvendinimas

- [config.json](config.json) ir [src/config.py](src/config.py) – centralizuota projekto konfigūracija.
- [src/prepare_data.py](src/prepare_data.py) – duomenų valymas, normalizavimas ir dublikatų konsolidavimas.
- [src/split_data.py](src/split_data.py) – klasių atranka (`min_class_count = 15`: `11` klasių, `813` įrašų) ir `StratifiedGroupKFold(n_splits=5)` padalijimas pagal `duplicate_group` (`650` mokymui / `163` testavimui, `0` grupių persidengimo; `112` retų klasių įrašų atskirti į [artifacts/classifier_rare.jsonl](artifacts/classifier_rare.jsonl)).
- [src/retrieval.py](src/retrieval.py) – `RetrievalEngine` (`baseline`, `semantic`, `hybrid`), kešavimas, atmetimo filtrai ir `only_with_answers` filtras.
- [src/evaluate_retrieval.py](src/evaluate_retrieval.py) – abiejų paieškos modelių vertinimas ir [results.csv](results.csv) bei [artifacts/retrieval_eval.json](artifacts/retrieval_eval.json) generavimas.
- [src/classifier.py](src/classifier.py) – atskiras `report_type` klasifikatorius `CategoryClassifier`.
- [app.py](app.py) ir [static/index.html](static/index.html) – FastAPI serveris ir naršyklės vartotojo sąsaja.

## Papildomas modulis

- **Paskirtis:** rekomenduoti pranešimo kategoriją (`report_type` iš `11` pagrindinių klasių) naudojant **tik pranešimo tekstą**, be jokio nutekėjimo iš `division_name`, `status` ar `report_answer`.
- **Modelis:** tikimybinis ansamblis `0.65 * P(BGE-M3 + LogisticRegression) + 0.35 * P(TF-IDF word+char_wb + LogisticRegression)` (`class_weight="balanced"`), apmokytas ant `650` įrašų.
- **Atsisakymo sąlyga:** jei didžiausia tikimybė `< min_confidence` (`0.35`), įvestis yra triukšmas arba ne `lt` kalba, klasifikatorius atsisako prognozuoti (`status="abstain"`).
- **Rezultatai ant `163` testinių įrašų ([artifacts/classifier_eval.json](artifacts/classifier_eval.json)):**
  - `tfidf_logreg`: `Accuracy = 0.6994`, `Macro-F1 = 0.6187`, `SelAcc@0.35 = 0.8172` (padengimas `57.06 %`).
  - `bge_m3_logreg`: `Accuracy = 0.6564`, `Macro-F1 = 0.5860`, `SelAcc@0.35 = 0.7414` (padengimas `71.17 %`).
  - `hybrid_ensemble`: **`Accuracy = 0.6994`**, **`Macro-F1 = 0.6196`**, **`Weighted-F1 = 0.6948`**, **`SelAcc@0.35 = 0.8037`** (padengimas `65.64 %`).
  - Ant nematytų `112` retų klasių (`< 15` įrašų) slenkstis `0.35` atsisakė prognozuoti **`65/112` (`58.04 %`)** atvejų.

## Vartotojo sąsaja

Naršyklės aplikacija ([app.py](app.py) + [static/index.html](static/index.html)) turi tris skiltis:
1. **Paieška ir A/B palyginimas:** užklausos įvedimas, greitų pavyzdžių mygtukai, A/B palyginimas (*Bazinis TF-IDF* vs *Patobulintas hibridinis*), gyvas parametrų keitimas nekeičiant kodo (`mode`, `top_k`, `semantic_weight`, `min_similarity`, `min_confidence`, `only_with_answers`), rekomenduotos kategorijos kortelė su top-3 tikimybėmis ir aiškus `report_answer` arba `„atsakymo nėra“` atvaizdavimas.
2. **20 testinių pavyzdžių:** visa [results.csv](results.csv) lentelė su vieno paspaudimo mygtuku „Paleisti A/B“.
3. **Analitika ir metrikos:** duomenų paruošimo suvestinė, paieškos `Precision@5` / `MRR@5` pagal grupes ir klasifikatoriaus F1 pagal kategorijas.

## Patobulinimas

Palyginti su baziniu žodžių TF-IDF modeliu, hibridinė sistema įnešė tris esminius patobulinimus:
1. **Daugiakalbė semantika (`BAAI/bge-m3`):** randa perfrazuotas užklausas be bendrų žodžių (pvz., `T09`: *„Ant pastato sienos pripaišyta nelegalių piešinių“* randa *„Namas išpaišytas grafičiais“*, `T10`: *„nedega žibintai“* pasiekia `P@5 = 1.0`).
2. **Simbolių n-gramos be diakritikų (`char_wb` 3–5):** susidoroja su rašybos klaidomis ir lietuviškų raidžių trūkumu (pvz., `T13`: *„prasau izvezti siuksles prie konteineriu“* pakilo iš `MRR = 0.333` iki `1.000`).
3. **Atmetimo filtrai (`min_similarity = 0.42`, triukšmas ir kalbos patikra):** visi `5/5` nepalaikomų testų atvejai (`T16`–`T20`) buvo patikimai atmesti, kai bazinis praleido netikrus atitikmenis `T17` (*picos tešla*) ir `T18` (*orų prognozė*).

## Testai

- **Fiksuoti 20 demonstracinių testų ([results.csv](results.csv)):** po 5 `standard` (`T01`–`T05`), `paraphrase` (`T06`–`T10`), `noisy_or_ambiguous` (`T11`–`T15`) ir `unsupported` (`T16`–`T20`), užfiksuoti prieš derinant modelius.
- **Automatiniai testai (`pytest`):** `20` automatinių testų ([tests/test_config.py](tests/test_config.py), [tests/test_prepare_data.py](tests/test_prepare_data.py), [tests/test_split_and_tests.py](tests/test_split_and_tests.py), [tests/test_retrieval.py](tests/test_retrieval.py), [tests/test_classifier.py](tests/test_classifier.py), [tests/test_app.py](tests/test_app.py)), tikrinantys konfigūraciją, valymą/konsolidavimą, padalijimą be grupių nutekėjimo, paiešką, atmetimą, klasifikatoriaus atsisakymą ir FastAPI endpointus. Visi **`20/20` praėjo**.

## Rezultatai

| Vertinimo aspektas | Bazinis (TF-IDF) | Patobulintas (Hibridinis) |
| :--- | :---: | :---: |
| **`Precision@5`** (15 in-domain `T01`–`T15`) | `0.5067` | **`0.6800`** |
| **`MRR@5`** (15 in-domain `T01`–`T15`) | `0.6156` | **`0.8667`** |
| `standard` (`T01`–`T05`) `P@5` / `MRR@5` | `0.84` / `1.00` | **`0.92` / `1.00`** |
| `paraphrase` (`T06`–`T10`) `P@5` / `MRR@5` | `0.12` / `0.18` | **`0.44` / `0.80`** |
| `noisy_or_ambiguous` (`T11`–`T15`) `P@5` / `MRR@5` | `0.56` / `0.6667` | **`0.68` / `0.80`** |
| **Nepalaikomi atmesti** (`T16`–`T20`) | `3/5` (`60 %`) | **`5/5` (`100 %`)** |
| **Bendras 20 testų praeinamumas** | `15/20` (`75 %`) | **`18/20` (`90 %`)** |

## Klaidos ir ribos

- **Klaidingo rezultato pavyzdys (`T06`):** užklausoje *„Atvira nuotekų anga važiuojamojoje dalyje“* patobulintas modelis Top-5 grąžino `5` duobių įrašus (*„Duobė važiuojamojoje dalyje“*), nes dažna frazė *„važiuojamojoje dalyje“* lėmė aukštą tiek semantinį, tiek simbolinį panašumą ir išstūmė retesnį įrašą `ISSUES-01911` (*„Iš nuotekų šulinio važiuojamoje dalyje iššokęs dangtis“*).
- **Neatsakomo / dviprasmio ir be atsakymo atvejai:**
  - **Neatsakomas be šaltinio atsakymo (`T03`, `T14`):** užklausos apie apleistus automobilius ir `"DGA"` teisingai randa atitinkamus pranešimus, tačiau šaltinyje jų atsakymai nenurodyti, todėl sistema sąžiningai pateikia `„atsakymo nėra“`.
  - **Nepalaikomos užklausos (`T16`–`T20`):** `"!!!!!"`, `"How do I reset my Windows 11 password?"`, picos tešla, orų prognozė ir beprasmė seka atmetamos triukšmo, kalbos (`lt`) ir `min_similarity = 0.42` filtrais.
  - **Dviprasmė užklausa (`T15`):** *„Kada pagaliau sutvarkysite?“* neturi problemos objekto, todėl atitiko bendrus *„Kada...“* įrašus keliose skirtingose kategorijose (`0.622 > 0.42`).
- **Klasifikatoriaus ribos:** klasifikatorius prognozuoja tik `11` pagrindinių kategorijų (`≥ 15` įrašų), o didelė dalis „klaidų“ kyla dėl persidengiančių savivaldybės žymų (pvz., `ISSUES-18707` *„šaligatviui reikalingas remontas“* klasifikatorius teisingai priskyrė `Šaligatvių remontas` su `0.6101`, nors šaltinyje buvo `Gatvių remontas`) arba konteksto stokos be portalo nuotraukų (`ISSUES-14578`).
- **Kalbos riba:** sistema sukurta ir įvertinta tik lietuvių kalbai (`lt`); istorinis šaltinio atsakymas nėra dabartinis savivaldybės įsipareigojimas.

## Paleidimas

```bash
python3 -m venv .venv
source .venv/bin/activate
# GPU/CUDA arba lengvesnis CPU variantas:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# (Nebūtina, jei artifacts/*.jsonl ir *.json jau yra)
python -m src.prepare_data
python -m src.split_data
python -m src.evaluate_retrieval
python -m src.classifier

# Testai ir Web aplikacija
pytest -v
python app.py
# Naršyklėje atidaryti: http://127.0.0.1:8000
```

## Indėlis ir išvados

- **Autoriaus darbas ir sprendimai:** temos H01 analizė, duomenų kokybės ir dublikatų konsolidavimo taisyklių parinkimas, 20 fiksuotų testinių užklausų suformulavimas ir rankinis aktualumo vertinimas (`Precision@5`, `MRR@5`), modelių palyginimo ir klaidos analizės interpretavimas bei sistemos testavimas.
- **AI įrankių indėlis (Google Antigravity / Gemini):** padėjo struktūrizuoti projekto etapus, sugeneruoti ir refaktorinti Python modulius (`src/*.py`, `app.py`), FastAPI + `static/index.html` sąsają, `pytest` testus ir parengti pristatymo medžiagą; visi parametrai, vertinimo metrikos ir klaidų analizė patikrinti realiuose duomenyse.
- **Išvados:** hibridinė paieška (`BAAI/bge-m3` + be diakritikų `char_wb`/žodžių TF-IDF + atmetimo slenkstis) pagerino `Precision@5` nuo `0.5067` iki `0.6800`, `MRR@5` nuo `0.6156` iki `0.8667`, o nepalaikomų užklausų atmetimą – nuo `3/5` iki `5/5`, tuo tarpu tekstinis kategorijų klasifikatorius su `min_confidence = 0.35` pasiekė `80.37 %` selektyvų tikslumą.
