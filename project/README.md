# VK Information Retrieval -- VK MARCO

Дмитрий Купряков -- Kaggle **Dmitrii Kupryakov**

Итоговый сабмишн на Kaggle -- [`5_ltr_passage_e5.csv`](submissions/5_ltr_passage_e5.csv).

[Презентация для защиты](reports/vk_marco_presentation.pptx)

## Воспроизведение сабмишна

После клонирования перейдите в папку проекта.

```bash
cd project
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install kaggle
```

## Обучение и сабмишн

### 1. Проекция E5 на ДЗ2 и финальный CatBoost

```bash
# Скачать данные проекта и ДЗ2
mkdir -p data/raw data/hw2
kaggle competitions download -c search-project-vk-ir-hse-fall-2026 -p data/raw
unzip data/raw/search-project-vk-ir-hse-fall-2026.zip -d data/raw
kaggle competitions download -c text-ranking-homework-vk-ir-hse-fall-2026 -p data/hw2
unzip data/hw2/text-ranking-homework-vk-ir-hse-fall-2026.zip -d data/hw2

# Обучить проекцию E5 на ДЗ2, затем CatBoost на данных проекта
python solution.py data/raw --train-catboost --hw2-data data/hw2

# Создать финальный сабмишн
python solution.py data/raw --submission_file=submission.csv
```

### 2. Проекция E5 и CatBoost на данных проекта

```bash
# Скачать данные проекта
mkdir -p data/raw
kaggle competitions download -c search-project-vk-ir-hse-fall-2026 -p data/raw
unzip data/raw/search-project-vk-ir-hse-fall-2026.zip -d data/raw

# Обучить проекцию E5 и CatBoost
python solution.py data/raw --train-catboost

# Создать сабмишн с новой моделью
python solution.py data/raw --ranker catboost-new --submission_file=submission_new.csv
```


## Время и память

Замеры на Apple M4. CatBoost работает на CPU. E5 поддерживает CUDA, MPS и CPU.

| Этап | Время | Пиковая память |
|---|---:|---:|
| Формирование признаков | около 1 ч 30 мин | не измерялась |
| Обучение CatBoost на готовых признаках | около 13 с, включая подбор числа деревьев | не измерялась |
| Дообучение E5 на MPS | около 3 ч за 2 эпохи с валидацией | не измерялась |
| Финальный сабмишн с расчётом признаков на MPS | 10 мин 40 с | 2,17 ГиБ (memory footprint) |
| Финальный сабмишн с готовыми признаками на CPU | 0,6 с | 162 МиБ (RSS)|
