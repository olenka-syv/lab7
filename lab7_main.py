import numpy as np
import matplotlib.pyplot as plt
import time
# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

N = 256
T = 1.0
fs = N/T
t = np.linspace(0, T, N, endpoint = False)
x0 = 2.5 * np.sin(2 * np.pi *5 *t) + 0.8 * np.sin(2 * np.pi * 15 *t + np.pi / 4)
rng = np.random.default_rng(seed=1)
noise = rng.normal(loc = 0.0, scale = 20.0, size = N)
x = x0 + noise
np.savez("signal_data.npz", t=t, x=x, x0=x0)
data = np.load("signal_data.npz")
t_loaded, x_loaded = data["t"], data["x"]

def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    # TODO: 1. Створити нульовий комплексний масив X_trunc такої ж форми, як X

    X_trunc = np.zeros_like(X, dtype = np.complex128)

    # TODO: 2. Перенести постійну складову X[0] та симетричні гармоніки [1:M+1] і [-M:]

    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1]
    X_trunc[-M:] = X[-M:]

    # TODO: 3. Виконати обернене перетворення і повернути дійсну частину (np.real)

    N = X.size
    n = np.arange(N).reshape((N, 1))
    k = np.arange(N)
    W_inv = np.exp(2j * np.pi * k * n / N) / N
    x_rec = W_inv @ X_trunc 
    return np.real(x_rec)

def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]

    N = x.size
    if N <= 1:
        return x.astype(np.complex128)
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])

X_dft = dft_matrix(x)
X_fft = fft_recursive(x)
X_ref = np.fft.fft(x)
match_dft = np.allclose(X_dft, X_ref)
match_fft = np.allclose(X_fft, X_ref)

x_bench = rng.normal(0, 1, 1024)
t0 = time.perf_counter()
dft_matrix(x_bench)
time_dft = (time.perf_counter() - t0) * 1000
t0 = time.perf_counter()
fft_recursive(x_bench)
time_fft = (time.perf_counter() - t0) * 1000
ratio = time_dft / time_fft

X = fft_recursive(x)
rmses = []
M_values = np.arange(1, N // 2 + 1)
for M in M_values:
    x_rec = idft_approx(X, M)
    rmse = np.sqrt(np.mean((x - x_rec) ** 2))
    rmses.append(rmse)
rmses = np.array(rmses)
M_opt = M_values[np.where(rmses <= 0.28)[0][0]]