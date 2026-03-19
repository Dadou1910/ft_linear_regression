import csv
import os


def load_thetas():
    theta0, theta1 = 0.0, 0.0
    if os.path.exists('thetas.csv'):
        with open('thetas.csv', 'r') as f:
            reader = csv.DictReader(f)
            row = next(reader)
            theta0 = float(row['theta0'])
            theta1 = float(row['theta1'])
    return theta0, theta1


def estimate_price(mileage, theta0, theta1):
    return theta0 + (theta1 * mileage)


def main():
    theta0, theta1 = load_thetas()

    try:
        mileage = float(input("Enter mileage (km): "))
    except (ValueError, TypeError):
        print("Error: please enter a valid number.")
        return
    except (KeyboardInterrupt, EOFError):
        print("\nInput cancelled.")
        return

    if mileage < 0:
        print("Error: mileage cannot be negative.")
        return

    price = estimate_price(mileage, theta0, theta1)
    print(f"Estimated price: {price:.2f}")


if __name__ == '__main__':
    main()
