# 🎯 Prescriptive Uplift Modeling: The "Persuadable Customer" Engine

A practical, business-first machine learning solution that uses **Causal Inference (T-Learner Uplift Modeling)** to maximize marketing campaign ROI. 

Instead of asking *"Who is likely to buy or churn?"* like traditional predictive models, this engine answers the far more profitable business question: **"Who will buy *specifically because* we sent them an offer?"**

---

## 💡 The Business Problem

Standard churn or conversion models often **waste marketing budgets** by offering discounts to:
* **Sure Things:** Customers who were already going to buy at full price (eroding profit margins).
* **Lost Causes:** Customers who will not convert regardless of the incentive (wasting campaign spend).
* **Sleeping Dogs:** Customers who actually get annoyed by promotional emails and unsubscribe or churn.

This program solves that problem by predicting the **incremental lift** ($\text{Uplift Score} = P(\text{convert} \mid \text{offer}) - P(\text{convert} \mid \text{no offer})$) for every individual customer and automatically translating predictions into dollar-value ROI decisions.

---

## 🧠 How It Works (T-Learner Architecture)

The `BusinessUpliftOptimizer` uses a **Two-Model (T-Learner)** approach built with `scikit-learn`:

1. **Treatment Model ($M_1$):** Trained exclusively on customers who received the offer/discount ($T=1$). Predicts $P(Y=1 \mid X, T=1)$.
2. **Control Model ($M_0$):** Trained exclusively on customers who received no offer ($T=0$). Predicts $P(Y=1 \mid X, T=0)$.
3. **Uplift Scoring:** For each unseen customer, calculates the net effect of the campaign:
   $$\tau(x) = P(\text{with offer}) - P(\text{without offer})$$
4. **Strategic Segmentation:** Categorizes every customer into one of four actionable business quadrants:

| Quadrant | Uplift Profile | Recommended Action |
| :--- | :--- | :--- |
| **Persuadable** | High positive lift (`u > 0.15`) | **Target** — Send the discount/offer. |
| **Sure Thing** | High baseline conversion (`p > 0.60`) | **Skip Discount** — They buy anyway; preserve margin. |
| **Lost Cause** | Low conversion with or without offer | **Save Budget** — Do not spend marketing dollars here. |
| **Sleeping Dog** | Negative lift (`u < -0.05`) | **Do Not Disturb** — Promo hurts conversion/retention. |

---

## 🚀 Features

* **Executive-Ready Outputs:** Translates ML probabilities directly into **Net Profit Gain** and **Marketing Budget Saved**.
* **Built-In ROI Simulator:** Compares the expected profit of a **Blanket Campaign** (targeting everyone) against an **Uplift-Targeted Campaign** (targeting only Persuadables).
* **Zero Heavy Dependencies:** Runs locally out of the box using only `numpy`, `pandas`, and `scikit-learn`.
* **Plug-and-Play Design:** Easily accepts any real-world A/B test CSV dataset (e-commerce discounts, SaaS retention emails, banking loan offers).

---

## 🛠️ Installation & Usage

### 1. Install Dependencies
```bash
pip install numpy pandas scikit-learn
```

### 2. Run the Program
Save the Python script as `uplift_optimizer.py` and run:
```bash
python uplift_optimizer.py
```

### 3. Expected Output Structure
The script generates synthetic A/B test customer data, trains the T-Learner, and outputs:
1. **Strategic Customer Segmentation:** Counts of customers in each of the 4 quadrants.
2. **Campaign ROI Comparison:**
   * `Total Customers`
   * `Customers Targeted`
   * `Blanket Campaign Profit`
   * `Uplift Targeted Profit`
   * `Net Profit Gain`
   * `Marketing Budget Saved`
3. **Sample Customer Decisions:** Customer-level table showing `prob_with_offer`, `prob_without_offer`, `uplift_score`, and assigned `strategy_segment`.

---

## 📊 Using Your Own A/B Test Data

To run this engine on your own historical campaign data, ensure your DataFrame includes:
* **Feature columns (`X`):** Customer attributes (e.g., `recency`, `avg_order_value`, `site_visits`, `support_tickets`).
* **Treatment column (`treatment`):** Binary indicator (`1` = received offer, `0` = control group).
* **Outcome column (`y`):** Binary target (`1` = converted/retained, `0` = did not convert/churned).

```python
optimizer = BusinessUpliftOptimizer(offer_cost=10.0, conversion_value=100.0)
optimizer.fit(X_train, t_train, y_train)

analyzed = optimizer.analyze_customers(X_test)
roi_summary = optimizer.simulate_roi(analyzed, y_test, t_test)
```

---

## 🔮 Future Enhancements

* **Qini & Uplift Curve Visualization:** Add `matplotlib` plots to evaluate ranking quality across deciles.
* **Interactive Dashboard:** Wrap the optimizer in a **Streamlit** web app so stakeholders can adjust discount cost and conversion value sliders in real time.
* **Advanced Learners:** Extend support to `X-Learner` or `CausalForest` for imbalanced treatment/control splits.

---

## 📄 License

This project is open-source and available under the [MIT License](https://opensource.org/licenses/MIT).