# Сегментация скользких участков и снежной каши на тротуарах с использованием признака зеркального отражения

Репозиторий научной статьи и исходного кода экспериментов по курсу «Компьютерное зрение» (НИТУ «МИСИС», осень 2026).

Набор данных: <https://huggingface.co/datasets/baoqn2001/slippery-sidewalk-segmentation>.

## Структура

- `article.tex` — исходный текст статьи (класс `misisarticle.cls`, без изменений от шаблона `sadekovlar/misis-article-latex`, commit `7b16e2c`).
- `figures/` — иллюстрации статьи.
- `code/` — код подготовки данных, вычисления признака зеркального отражения, обучения и оценки моделей. Установка и порядок запуска описаны в [code/README.md](code/README.md).
- `.github/workflows/build.yml` — сборка PDF в GitHub Actions (`tectonic 0.17.0`, `windows-latest`).

## Сборка статьи

```bash
tectonic article.tex
# или в каталог build/:
make article
```
