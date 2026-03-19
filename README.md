# ft_linear_regression

An introduction to machine learning — predicting car prices from mileage using linear regression and gradient descent.

---

## Overview

This project implements a simple **univariate linear regression** from scratch. Given a dataset of cars with their mileage and price, the model learns to predict the price of a car based on its mileage.

No libraries that do the math for you are used — the algorithm is implemented manually.

---

## How It Works

### The Hypothesis

The model uses a linear function to predict price:

```
estimatePrice(mileage) = θ0 + (θ1 × mileage)
```

- **θ0** — the intercept (base price)
- **θ1** — the slope (how much price changes per km)

### Training — Gradient Descent

To find the best θ0 and θ1, the training program minimizes the error between predictions and actual prices using gradient descent. At each iteration:

```
tmpθ0 = learningRate × (1/m) × Σ (estimatePrice(mileage[i]) − price[i])
tmpθ1 = learningRate × (1/m) × Σ (estimatePrice(mileage[i]) − price[i]) × mileage[i]
```

Both thetas are updated **simultaneously** (using the tmp values).

`m` is the number of data points in the dataset.

### Normalization

Raw mileage values (e.g. 240000 km) would cause gradient descent to converge very slowly or diverge. During training, both mileage and price are normalized to the [0, 1] range:

```
x_norm = (x − x_min) / (x_max − x_min)
```

After training, the thetas are converted back to the original scale and saved — so `predict.py` works directly with raw km values, no extra steps needed.

### Precision — R² Score

After training, the model's precision is measured using the **coefficient of determination (R²)**:

```
R² = 1 − (SS_res / SS_tot)
```

- **SS_res** = sum of squared residuals (prediction errors)
- **SS_tot** = total variance in the price data
- R² = 1.0 means a perfect fit; R² = 0 means the model is no better than predicting the mean

---

## Files

| File | Description |
|------|-------------|
| `train.py` | Trains the model on `data.csv`, saves θ0/θ1 to `thetas.csv`, plots the result |
| `predict.py` | Loads θ0/θ1 and estimates a car price for a given mileage |
| `data.csv` | Dataset of 24 cars with mileage (`km`) and `price` columns |
| `thetas.csv` | Generated after training — stores θ0 and θ1 |
| `regression_plot.png` | Generated after training — scatter plot + regression line |

---

## Usage

### 1. Train the model

```bash
python3 train.py
```

This will:
- Load `data.csv`
- Run gradient descent (1000 iterations, learning rate 0.1)
- Print θ0, θ1, and the R² precision score
- Save the thetas to `thetas.csv`
- Display and save a plot of the data and the regression line

Example output:
```
Loaded 24 data points. Training...
theta0 = 8481.172797
theta1 = -0.021274
Precision (R²) = 0.7329 (73.29%)
```

### 2. Predict a price

```bash
python3 predict.py
```

You will be prompted to enter a mileage. The program outputs the estimated price.

```
Enter mileage (km): 100000
Estimated price: 6353.80
```

> If `thetas.csv` does not exist (model not yet trained), both thetas default to 0 and the predicted price will be 0.

---

## Dependencies

- Python 3
- `matplotlib` (for plotting only — `pip install matplotlib`)

No machine learning libraries are used. The gradient descent algorithm is implemented from scratch using only Python's standard library.

---

## Dataset

The dataset (`data.csv`) contains 24 cars with columns:
- `km` — mileage of the car
- `price` — price of the car in euros

The data shows a clear negative correlation: higher mileage → lower price.
