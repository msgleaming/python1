#! .venv\Scripts\python.exe

import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs

# 1️⃣ Генерируем данные — две "группы" точек
X, y_true = make_blobs(n_samples=300, centers=2,
                       cluster_std=1.2, random_state=42)

# 2️⃣ Создаём и обучаем модель GMM
gmm = GaussianMixture(n_components=2, covariance_type='full', random_state=42)
gmm.fit(X)

# 3️⃣ Предсказываем метки кластеров
labels = gmm.predict(X)

# 4️⃣ Получаем центры и ковариации
means = gmm.means_
covariances = gmm.covariances_
print(covariances)

# 5️⃣ Визуализация
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=labels, s=40, cmap='coolwarm', alpha=0.6)
plt.scatter(means[:, 0], means[:, 1], c='black', s=100, marker='x')

# Отобразим эллипсы гауссиан
from matplotlib.patches import Ellipse

def plot_cov_ellipse(mean, cov, ax, color):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * np.sqrt(vals)
    ellip = Ellipse(xy=mean, width=width, height=height,
                    angle=theta, edgecolor=color, fc='None', lw=2)
    ax.add_artist(ellip)

ax = plt.gca()
for mean, cov, color in zip(means, covariances, ['red', 'blue']):
    plot_cov_ellipse(mean, cov, ax, color)

plt.title("Gaussian Mixture Model Clustering")
#plt.show()

#print(labels)