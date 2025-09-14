

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

try:
    data = pd.read_csv("train.csv")
except FileNotFoundError:
    print("Error: Could not find train.csv file. Make sure it exists in the current directory.")
    exit(1)
except pd.errors.EmptyDataError:
    print("Error: The train.csv file is empty.")
    exit(1)
except Exception as e:
    print(f"An unexpected error occurred: {e}")
    exit(1)


try:
    # Plot 1: Survival Count
    sns.countplot(x="Survived", data=data)
    plt.title("Survival Count (0 = Not Survived, 1 = Survived)")
    plt.show()
    plt.close()

    # Plot 2: Survival by Gender
    sns.countplot(x="Survived", hue="Sex", data=data)
    plt.title("Survival by Gender")
    plt.show()
    plt.close()

    # Plot 3: Survival by Passenger Class
    sns.countplot(x="Survived", hue="Pclass", data=data)
    plt.title("Survival by Passenger Class")
    plt.show()
    plt.close()

    # Plot 4: Age Distribution by Survival
    plt.figure(figsize=(10, 6))
    sns.kdeplot(data=data[data["Survived"]==1]["Age"].dropna(), label="Survived", fill=True)
    sns.kdeplot(data=data[data["Survived"]==0]["Age"].dropna(), label="Not Survived", fill=True)
    plt.title("Age Distribution: Survived vs Not Survived")
    plt.legend()
    plt.show()
    plt.close()

    # Plot 5: Age Distribution by Class
    sns.boxplot(x="Pclass", y="Age", data=data)
    plt.title("Age Distribution by Passenger Class")
    plt.show()
    plt.close()

except Exception as e:
    print(f"An error occurred while creating the visualizations: {e}")
    exit(1)
