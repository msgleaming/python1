#! .venv\Scripts\python.exe

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

# Данные
X = np.array([[1, 2], [2, 3], [3, 1], [4, 3]])
y = np.array([0, 0, 1, 1])
model = LogisticRegression().fit(X, y)

# Функция для границы
def plot_boundary(threshold):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    plt.scatter(X[:, 0], X[:, 1], c=predictions, cmap='bwr', alpha=0.7)
    plt.title(f"Threshold = {threshold}")
    plt.show()

plot_boundary(0.5)  # Стандартная граница
plot_boundary(0.7)  # Сдвиг в сторону класса 0
plot_boundary(0.3)  # Сдвиг в сторону класса 1

