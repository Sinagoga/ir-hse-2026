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
```

Создайте папку `data/raw` и распакуйте в неё `vkmarco-docs.tsv`, `vkmarco-doceval-queries.tsv` и `objects.csv`. Корпус занимает 16,8 ГБ на диске. [Данные соревнования](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data)

## Обучение и сабмишн

```bash
# Скачать и распаковать данные ДЗ2 для обучения проекции E5
kaggle competitions download -c text-ranking-homework-vk-ir-hse-fall-2026 -p data/hw2
unzip data/hw2/text-ranking-homework-vk-ir-hse-fall-2026.zip -d data/hw2

# Обучить CatBoost с проекцией E5 по рецепту ДЗ4
python solution.py data/raw --train-catboost --hw2-data data/hw2

# Дообучить E5 на данных проекта
python solution.py data/raw --finetune-e5

# Воспроизвести финальный сабмишн
python solution.py data/raw --submission_file=submission.csv

# Обучить E5 и CatBoost на данных проекта
python solution.py data/raw --train-catboost
```

Для быстрой проверки на CPU достаточно тестовых запросов, `objects.csv` и готовых признаков из репозитория:

```bash
python solution.py data/raw --test-features references/test_features.pqt --submission_file=submission.csv
cmp submission.csv submissions/5_ltr_passage_e5.csv
```

## Время и память

Замеры на Apple M4. CatBoost работает на CPU. E5 поддерживает CUDA, MPS и CPU.

| Этап | Время | Пиковая память |
|---|---:|---:|
| Обучение CatBoost на готовых признаках | около 13 с, включая подбор числа деревьев | не измерялась |
| Дообучение E5 на MPS | около 3 ч за 2 эпохи с валидацией | не измерялась |
| Финальный сабмишн с расчётом признаков на MPS | 10 мин 40 с | 2,17 ГиБ (memory footprint) |
| Финальный сабмишн с готовыми признаками на CPU | 0,6 с | 162 МиБ (RSS)|
