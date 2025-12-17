---
marp: true
theme: default
paginate: true
math: true
style: |
  section { font-family: 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 26px; }
  h1 { font-size: 1.8em; color: #2d3748; }
  h2 { font-size: 1.3em; color: #2b6cb0; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }
  .col-container { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; align-items: top; }
  .card { padding: 20px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); min-height: 35%; }
  .problem { background-color: #fff5f5; border-left: 6px solid #e53e3e; }
  .solution { background-color: #f0fff4; border-left: 6px solid #38a169; }
  .definition { background-color: #ebf8ff; border-left: 6px solid #3182ce; padding: 15px; margin-top: 10px; font-size: 0.9em; }
  .caption { font-size: 0.6em; color: #718096; text-align: center; margin-top: 5px; }
  code { color: #d53f8c; background: #f7fafc; padding: 2px 6px; border-radius: 4px; }
  img { border-radius: 6px; }
---

<!-- _class: lead -->

# Scaling Latent Reasoning via Looped Language Models
## Ouro / LoopLM

---

## Проблема vs Решение

<div class="col-container">

<div class="card problem">

### Ограничения LLM
1. **Фиксированная глубина:** Вычисления ограничены числом слоев.
2. **Масштабирование:** Требует огромного роста параметров.
3. **Inference-time CoT:**
   * Reasoning вынесен в токены.
   * Рост контекста и latency.
</div>

<div class="card solution">

### Подход LoopLM
1. **Рекуррентность:** Повторное использование слоев ($T$ раз).
2. **Latent Reasoning:** Рассуждение внутри скрытых состояний.
3. **Адаптивность:** Exit-Gate решает, когда остановить вычисления.
</div>

</div>

---

## Архитектура LoopLM

<div class="col-container">

<div>

Стек из $L$ блоков применяется $T$ раз.

<div class="definition">

**Формализация ($t$ итераций):**
$$ F^{(t)}(x) = \text{lmhead} \circ \underbrace{\mathcal{M}^L \circ \dots \circ \mathcal{M}^L}_{t \text{ times}} \circ \text{emb}(x) $$

</div>

*   **Training:** Обучение с макс. глубиной.
*   **Inference:** Ранний выход через Gate.

</div>

<div style="text-align: center;">

<!-- Вставьте скриншот Figure 3 из статьи (стр. 4) -->
![h:450](assets/inference.png)
<p class="caption">Figure 3: Схема LoopLM (слева: обучение, справа: inference)</p>

</div>
</div>

---

## Адаптивные вычисления (Exit-Gate)

**Идея:** Простые токены требуют $T=1$, сложные $T=T_{max}$.

<div class="col-container">
<div>

**Механизм:**
На каждом шаге $t$ Gate предсказывает вероятность выхода:
$$ \lambda_t(x) = \sigma(\text{Linear}_\phi(h^{(t)})) $$

**Логика:**
Если $\text{CDF}(\lambda) \ge Threshold \to$ **Early Exit**.

</div>
<div>

**Преимущества:**
*   Decoupling: Глубина вычислений отвязана от размера модели.
*   Эффективность: Не тратим ресурсы на "легкие" токены.

</div>
</div>

---

## Обучение: Две стадии

Чтобы Gate работал корректно, процесс разбит на этапы:

1.  **Stage I: Joint Training**
    *   LM и Gate учатся вместе.
    *   Entropy Regularization: Штраф за коллапс в один шаг.
    *   $$ \mathcal{L} = \mathbb{E}[\text{Loss}] - \beta H(\text{Gate}) $$

2.  **Stage II: Focused Gate Training**
    *   LM заморожена
    *   Gate доучивается на сигнале **реального улучшения Loss** между итерациями.

---

## Результаты

<div class="col-container">

<div style="text-align: center;">

<!-- Вставьте скриншот Figure 1 из статьи (стр. 1, Radar plot) -->
![h:480](assets/radar.png)

</div>

<div>

**Ключевые выводы:**

*   **Ouro 1.4B** (4 итерации) $\approx$ Qwen 4B.
*   **Ouro 2.6B** конкурирует с моделями 8B-12B.
*   Выигрыш особенно заметен на задачах рассуждения (Math, Code, Science).

</div>
</div>

---

## Поведение: Capability vs Safety

Эффект экстраполяции ($T > T_{train}$) показывает интересную динамику:

<div class="col-container">

<div class="card" style="border-top: 5px solid #d69e2e">

### Качество
Метрики (MMLU) растут до $T=4$, затем **падают**.

</div>

<div class="card" style="border-top: 5px solid #3182ce">

### Безопасность
Безопасность **растет** даже при $T > 4$.

</div>

</div>

---

# Практическая часть

**Цель:** Оценить влияние количества шагов мышления на точность

<div class="col-container">

<div class="card setup">

## Модели
**ByteDance/Ouro** (1.4B и 2.6B)


</div>

<div class="card data">

## Данные
BigBench Hard 
(Boolean Expressions, Web Of Lies)

</div>

</div>



---

# Практическая часть. Примеры задач


```
Question: True or ( ( not True ) ) is

Answer: True
```


```
Question: Raymond tells the truth. Sal says Raymond lies. 
Alexis says Sal lies. Helene says Alexis lies. 
Elanor says Helene lies. Does Elanor tell the truth?

Answer: Yes
```

---

# Практическая часть. Итоги

<div align="center">

![h:480](assets/ouro_bbh_results.png)

</div>

---

