# nanovlm-minigrid

Дообучение небольшой vision-language модели (**NanoVLM**) для управления агентом в
**MiniGrid EmptyEnv** со сравнением **SFT**, **GRPO с прямым выводом действия** и
**GRPO с выводом «текст + действие»**.

---

## Что реализовано

| Часть | Скрипт |
|---|---|
| Эксперт + датасет (BFS-кратчайший путь) | `env/expert.py`, `expert_data/collect_sft.py` |
| 1. SFT-бэйзлайн (+ балансировка классов) | `train/sft.py` |
| 2. GRPO, прямое действие | `train/grpo.py --format action` |
| 3. GRPO, текст + действие | `train/grpo.py --format text_action` |
| Оценка (SR / return / длина) | `eval/evaluate.py` |
| Графики кривых обучения | `eval/plot_curves.py` |

Ядро без модели (оптимальность эксперта, обертки среды, парсер действий) покрыто
тестами `tests/` и работает без GPU.

---

## Ключевые проектные решения

- **Пространство действий сведено к `Discrete(3)`** — `{0:left, 1:right, 2:forward}`.
  pickup/drop/toggle/done в EmptyEnv бесполезны, поэтому их удаление сжимает и
  пространство меток SFT, и пространство поиска GRPO. (`env/make_env.py`)
- **Полностью наблюдаемый top-down RGB** через `RGBImgObsWrapper`. NanoVLM нужна
  картинка; частичный эгоцентрический вид 7x7 пустой комнаты — это в основном стены,
  и задача превращается в exploration/memory.
- **Эксперт = BFS-кратчайший путь** по `(x, y, dir)`. Поскольку награда за успех —
  `1 − 0.9·steps/max_steps`, минимизация числа шагов максимизирует return, то есть
  оптимальный планировщик является и оптимальным экспертом. Проверено: 100% успеха,
  каждая траектория решается ровно за число шагов из BFS-плана на 5x5/6x6.
- GRPO. Supervision: для фиксированного стартового seed сэмплируем группу из `G`
  траекторий, задаем advantage траектории как `(return − mean)/(std + eps)` внутри
  группы и broadcast на все токены действий. Без value-сети; KL к референсу-SFT
  не дает политике дрейфовать/коллапсировать. (`train/grpo_utils.py`)
- Стыковка с NanoVLM изолирована в `model/nanovlm_backend.py`. Промпт строится
  через chat-шаблон + `get_image_string`, генерация — через `model.generate`,
  логпробы — через `forward(targets=None)` + `decoder.head`.

---

## Установка

```bash
# 1. зависимости репозитория
pip install -r requirements.txt

# 2. NanoVLM (пин коммита для воспроизводимости)
git clone https://github.com/huggingface/nanoVLM
cd nanoVLM && git checkout 4e0c096 && cd ..
export PYTHONPATH=$PYTHONPATH:$(pwd)/nanoVLM

# 3. проверка ядра без модели (GPU не нужен)
pytest tests/ -q
```

Чекпойнт по умолчанию — `lusxvr/nanoVLM-230M-8k` (совместим с запиненным коммитом).
Кадры MiniGrid небольшие, поэтому адаптер обрабатывает их одним 512px-тайлом
(`single_tile=True`), что экономит память.

---

## Полный пайплайн

**Быстрый старт:** ноутбук `notebooks/run_pipeline.ipynb` в Colab (GPU-рантайм). Он
прогоняет все исследование от начала до конца — данные -> SFT -> GRPO-action ->
GRPO-text+action -> сводная таблица + графики — с переключателем `MODE` (`"demo"`
проходит за одну сессию, `"full"` для отчетных цифр, `"cpu_smoke"` проверяет весь
цикл за +-1 минуту без GPU). Эквивалент в командной строке ниже.

```bash
# --- Данные: сбор траекторий оптимального эксперта ---------------------------
python -m expert_data.collect_sft --out datasets/sft_5x5 \
    --env-ids MiniGrid-Empty-Random-5x5-v0 MiniGrid-Empty-Random-6x6-v0 \
    --episodes 2000
# печатает баланс действий (доминирует forward -> мотивирует --balance)

# --- Часть 1: SFT-бэйзлайны (по одному на формат вывода) ----------------------
python -m train.sft --data datasets/sft_5x5 --format action \
    --out runs/sft_action --steps 3000 --balance
python -m train.sft --data datasets/sft_5x5 --format text_action \
    --out runs/sft_text --steps 3000 --balance

# Абляция улучшения SFT: перезапустить без --balance.

# --- Часть 2: GRPO, прямое действие (инициализация из SFT) --------------------
python -m train.grpo --init runs/sft_action/checkpoint --format action \
    --out runs/grpo_action --iterations 300

# --- Часть 3: GRPO, текст + действие (инициализация из SFT) -------------------
python -m train.grpo --init runs/sft_text/checkpoint --format text_action \
    --out runs/grpo_text --iterations 300

# --- Оценка + графики --------------------------------------------------------
python -m eval.evaluate --checkpoint runs/grpo_action/checkpoint --format action
python -m eval.plot_curves \
    --sft runs/sft_action/curve.json \
    --grpo-action runs/grpo_action/curve.json \
    --grpo-text runs/grpo_text/curve.json \
    --out figures/
```

Все кривые логируются по **накопленному числу шагов среды**, поэтому части 2 и 3
напрямую сравнимы по **sample efficiency** (число шагов среды до SR >= 0.8, печатает
`plot_curves`) и по **итоговому качеству** (финальные SR / return из `evaluate`).

---

## Структура репозитория

```
env/          make_env.py (обертки, маппинг действий), expert.py (BFS)
expert_data/  collect_sft.py (траектории эксперта -> картинки + jsonl + планы)
model/        nanovlm_backend.py (адаптер NanoVLM), policy.py (промпты/парсинг/скоринг)
train/        sft.py, grpo.py, grpo_utils.py (advantage + клиппированный surrogate + KL)
eval/         evaluate.py (SR/return/длина), plot_curves.py
configs/      sft_action.yaml, grpo_action.yaml, grpo_text.yaml
tests/        test_expert.py, test_grpo_smoke.py (ядро без модели)
```

---

## Реализованные и предлагаемые улучшения

- **Реализовано:** балансировка классов (`--balance`), weight decay + клиппинг
  градиентов, оценка на held-out размерах (8x8/16x16) для проверки обобщения,
  single-tile обработка картинки ради памяти.
- **Легкие следующие шаги (заделы есть):** DAgger-агрегация против covariate shift,
  curriculum по размеру (5x5->6x6->8x8->16x16 через `--env-ids`), аугментация RGB,
  LoRA-дообучение, entropy-бонус / расписание температуры в GRPO против коллапса
  группы, абляция с частичным наблюдением.
