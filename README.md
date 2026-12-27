# Влияние признака зеркального отражения на качество сегментации зимнего покрытия тротуаров

Репозиторий научной статьи и исходного кода экспериментов по курсу «Компьютерное зрение» (НИТУ «МИСИС», осень 2026).

Автор: К. Б. Нгуен.

Набор данных: <https://huggingface.co/datasets/baoqn2001/slippery-sidewalk-segmentation>.

## Структура

- `article.tex` — исходный текст статьи (класс `misisarticle.cls` совпадает с шаблоном `sadekovlar/misis-article-latex`, коммит `7b16e2c`).
- `figures/` — иллюстрации статьи.
- `code/` — код подготовки данных, вычисления признака зеркального отражения, обучения и оценки моделей. Установка и порядок запуска описаны в [code/README.md](code/README.md).
- `.github/workflows/build.yml` — сборка PDF в GitHub Actions (`tectonic 0.17.0`, `windows-latest`).

## Сборка статьи

```bash
tectonic article.tex
# или в каталог build/:
make article
```

## Лицензии

Файл `LICENSE` (LPPL 1.3c) взят из шаблона статьи. Набор данных распространяется по лицензии CC BY 4.0.
