# Исходный код экспериментов

Код подготовки данных, построения карты зеркального отражения S, обучения и оценки моделей. Все команды выполняются из каталога `code/`.

| Каталог | Содержание |
|---|---|
| `data_prep/` | отбор кадров из видеозаписей, обезличивание, разметка, публикация набора данных |
| `specular/` | построение карты S по соседним кадрам |
| `train/` | проверка входных данных и обучение DeepLabV3+ и SegFormer |
| `eval/` | показатели качества, время обработки кадра, доли классов вдоль видеозаписи |
| `figures/` | иллюстрации статьи |

## Окружение

Python 3.11 и PyTorch. Устройство (CUDA, MPS или CPU) выбирается автоматически.

```bash
conda env create --file environment.yml
conda activate misis-cv
python -m pip install -r train/requirements.txt
```

Для отдельных скриптов дополнительно нужны:

- `onnxruntime` для `data_prep/anonymize.py` и `data_prep/prelabel.py`;
- `matplotlib` и шрифт Times New Roman для `figures/`;
- программа `ffprobe` из FFmpeg для `data_prep/process_walks.py`.

Проверка установки на синтетических данных, без загрузки весов и набора данных:

```bash
python -m unittest -v train.test_pipeline
python specular/tests/test_smap.py
```

## Данные

Набор данных опубликован на Hugging Face: <https://huggingface.co/datasets/baoqn2001/slippery-sidewalk-segmentation>. Там же описаны классы, состав файлов и порядок разметки. Данные и результаты запусков хранятся вне репозитория, по умолчанию рядом с ним:

```
data/                              набор данных
experiments/runs/                  результаты запусков
slippery-sidewalk-segmentation/    этот репозиторий
```

Такое расположение получается после команд

```bash
hf download baoqn2001/slippery-sidewalk-segmentation --repo-type dataset --local-dir data
git clone https://github.com/baoqn2001/slippery-sidewalk-segmentation
cd slippery-sidewalk-segmentation/code
```

Другие пути задаются параметрами командной строки, их список выводит `--help`.

## Обучение и оценка

Подробности приведены в [train/README.md](train/README.md).

```bash
python -m train --model segformer_b2 --variant rgb_s
python -m eval ../../experiments/runs/<запуск> --save-masks
python -m eval.report ../../experiments/runs/<запуск>
```

## Карта зеркального отражения

Готовые карты входят в набор данных. Алгоритм находится в `specular/smap.py`, где функция `specular_map` получает яркость ключевого и соседних кадров и возвращает S. Остальные скрипты работают со всем набором:

```bash
python specular/compute_smaps.py                  # карты с выравниванием и без него
python specular/compute_smaps.py --benchmark 30   # время построения карты
python specular/tune_alpha.py                     # выбор параметров на валидационной выборке
```

Скрипты читают кадры из `data/raw/frames/`. Чтобы построить карты по опубликованным кадрам, достаточно символической ссылки:

```bash
mkdir -p ../../data/raw
ln -s ../frames ../../data/raw/frames
```

## Подготовка данных

Эти шаги нужны только для обработки новых видеозаписей: опубликованный набор уже содержит их результаты.

1. Отбор кадров. Исходные видеозаписи помещаются в `data/raw/walks/ГГГГ-ММ-ДД/`. Скрипт объединяет записи, близкие по времени и месту съёмки, в группы, отбирает ключевые кадры с соседними и формирует выборки. Каждая группа целиком относится к одной выборке.

   ```bash
   python data_prep/process_walks.py --dry-run
   python data_prep/process_walks.py --set-split W01=train W02=val W03=test
   ```

2. Обезличивание. Лица и номерные знаки автомобилей размываются, результат сохраняется в `data/frames/`. Веса детекторов загружаются автоматически, их контрольные суммы проверяются.

   ```bash
   python data_prep/anonymize.py
   ```

3. Разметка в labelme. Программе нужно отдельное окружение:

   ```bash
   conda create --name labeling python=3.11
   conda activate labeling
   python -m pip install labelme==6.3.1 osam==0.10.3 onnxruntime
   osam pull sam2:latest
   ```

   Скрипт `prelabel.py` строит черновые маски моделью SAM 2 по точкам и областям из файла `data/labels/prelabel_prompts.txt`. Черновик помечен флагом `draft`; после проверки в labelme флаг снимается, и маска попадает в набор данных.

   ```bash
   python data_prep/prepare_labeling.py       # каталоги и настройки labelme
   python data_prep/prelabel.py               # черновые маски
   bash data_prep/open_labeling.sh train      # проверка и исправление
   python data_prep/labels_to_masks.py        # маски PNG и статистика классов
   ```

4. Публикация. Скрипт `export_hf.py` собирает копию набора для Hugging Face, `hf_preview.py` добавляет таблицы для просмотра на сайте. Второму скрипту нужен пакет `datasets`.

   ```bash
   python data_prep/export_hf.py --repo-id <имя>/slippery-sidewalk-segmentation
   python data_prep/hf_preview.py
   ```

Проверки подготовки данных находятся в `data_prep/tests/`.

## Иллюстрации статьи

Результат записывается в каталог `figures/` репозитория.

```bash
python -m figures.dataset_examples
python -m figures.specular_examples
python -m figures.prediction_examples
python -m figures.route_profile ../../experiments/runs/<запуск а> ../../experiments/runs/<запуск б> \
    --titles "а) запись почти без скользких участков" "б) запись с блестящим покрытием"
```

Для `prediction_examples` нужны маски пяти конфигураций, сохранённые командой `python -m eval … --save-masks`; имена запусков указаны в начале файла. Для `route_profile` нужны запуски `python -m eval.route`, который обрабатывает видеозапись целиком. Исходные видеозаписи не публикуются.
