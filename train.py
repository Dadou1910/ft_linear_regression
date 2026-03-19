import csv
import matplotlib.pyplot as plt


def load_data(filename='data.csv'):
    mileages, prices = [], []
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mileages.append(float(row['km']))
            prices.append(float(row['price']))
    return mileages, prices


def estimate_price(mileage, theta0, theta1):
    return theta0 + (theta1 * mileage)


def normalize(data):
    min_val = min(data)
    max_val = max(data)
    return [(x - min_val) / (max_val - min_val) for x in data], min_val, max_val


def train(mileages, prices, learning_rate=0.1, iterations=1000):
    m = len(mileages)

    norm_km, km_min, km_max = normalize(mileages)
    norm_price, price_min, price_max = normalize(prices)

    theta0, theta1 = 0.0, 0.0

    for _ in range(iterations):
        sum0 = sum(estimate_price(norm_km[i], theta0, theta1) - norm_price[i] for i in range(m))
        sum1 = sum((estimate_price(norm_km[i], theta0, theta1) - norm_price[i]) * norm_km[i] for i in range(m))

        tmp_theta0 = learning_rate * (1 / m) * sum0
        tmp_theta1 = learning_rate * (1 / m) * sum1

        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

    # Denormalize: convert thetas from normalized space back to original scale
    # price_norm = t0 + t1 * km_norm (replace each normalized value with its formula)
    # (price - price_min) / (price_max - price_min) = t0 + t1 * (km - km_min) / (km_max - km_min)
    theta1_real = (price_max - price_min) * theta1 / (km_max - km_min)
    theta0_real = price_min + (price_max - price_min) * (theta0 - theta1 * km_min / (km_max - km_min))

    return theta0_real, theta1_real


def save_thetas(theta0, theta1):
    with open('thetas.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['theta0', 'theta1'])
        writer.writerow([theta0, theta1])


def calculate_precision(mileages, prices, theta0, theta1):
    m = len(mileages)
    mean_price = sum(prices) / m
    predictions = [estimate_price(mileages[i], theta0, theta1) for i in range(m)]

    ss_res = sum((prices[i] - predictions[i]) ** 2 for i in range(m))
    ss_tot = sum((prices[i] - mean_price) ** 2 for i in range(m))

    return 1 - (ss_res / ss_tot)


def plot_results(mileages, prices, theta0, theta1):
    plt.figure(figsize=(10, 6))

    plt.scatter(mileages, prices, color='steelblue', label='Data points', zorder=5)

    x_min, x_max = min(mileages), max(mileages)
    x_line = [x_min, x_max]
    y_line = [estimate_price(x, theta0, theta1) for x in x_line]
    plt.plot(x_line, y_line, color='red', linewidth=2,
             label=f'Regression line\nθ0={theta0:.2f}, θ1={theta1:.6f}')

    plt.xlabel('Mileage (km)')
    plt.ylabel('Price (€)')
    plt.title('Car Price vs Mileage — Linear Regression')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('regression_plot.png')
    plt.show()


def main():
    mileages, prices = load_data()

    print(f"Loaded {len(mileages)} data points. Training...")
    theta0, theta1 = train(mileages, prices)

    save_thetas(theta0, theta1)
    print(f"theta0 = {theta0:.6f}")
    print(f"theta1 = {theta1:.6f}")

    r2 = calculate_precision(mileages, prices, theta0, theta1)
    print(f"Precision (R²) = {r2:.4f} ({r2 * 100:.2f}%)")

    try:
        plot_results(mileages, prices, theta0, theta1)
    except Exception as e:
        print(f"Error occurred while plotting results: {e}")
    except (KeyboardInterrupt, EOFError):
        print("\nPlotting cancelled.")


if __name__ == '__main__':
    main()
