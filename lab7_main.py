import numpy as np
import matplotlib.pyplot as plt
import time
import matplotlib.gridspec as gridspec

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
noise = rng.normal(loc = 0.0, scale = 0.25, size = N)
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
RMSE_max = 0.28
M_values = np.arange(1, N // 2 + 1)
for M in M_values:
    x_rec = idft_approx(X, M)
    rmse = np.sqrt(np.mean((x - x_rec) ** 2))
    rmses.append(rmse)
rmses = np.array(rmses)
M_opt = M_values[np.where(rmses <= RMSE_max)[0][0]]

M1 = 5   
M2 = 10  

x_rec_M1 = idft_approx(X_fft, M1)
x_rec_opt = idft_approx(X_fft, M_opt)
x_rec_M2 = idft_approx(X_fft, M2)

half_N = N // 2
freqs = np.arange(half_N)
A = np.abs(X_fft[:half_N]) / N
A[1:] = 2 * A[1:]

rmse_M1 = np.sqrt(np.mean((x - x_rec_M1) ** 2))
rmse_M2 = np.sqrt(np.mean((x - x_rec_M2) ** 2))
rmse_opt = rmses[M_opt - 1]

f1_idx = np.argmax(A[1:]) + 1
f1_val = freqs[f1_idx]
A1_val = A[f1_idx]

residuals = x - x_rec_opt
sigma_res = np.std(residuals)

fig = plt.figure(figsize=(13, 8.5))
fig.suptitle("Результати спектрального аналізу сигналу", fontsize=12, fontweight="bold")

gs = gridspec.GridSpec(3, 2, height_ratios=[1.15, 1, 1], hspace=0.45, wspace=0.18)

# Часова область
ax_time = fig.add_subplot(gs[0, :])
ax_time.scatter(t, x, color="lightblue", s=12, alpha=0.8, label="Виміри датчика (з шумом)")
ax_time.plot(t, x_rec_M1, color="red", linestyle="--", linewidth=1.3, label=f"M₁ = {M1} (RMSE = {rmse_M1:.2f} В)")
ax_time.plot(t, x_rec_M2, color="lightgreen", linestyle="-.", linewidth=1.5, label=f"M₂ = {M2} (RMSE = {rmse_M2:.2f} В)")
ax_time.plot(t, x_rec_opt, color="tab:purple", linewidth=1.8, label=f"M_opt = {M_opt} (RMSE = {rmse_opt:.2f} В)")
ax_time.set_title("Часова область: виміряний сигнал та апроксимація рядом Фур'є", fontsize=11)
ax_time.set_xlabel("Час t, с")
ax_time.set_ylabel("Напруга U, В")
ax_time.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.95)

# Амплітудний спектр 
ax_spec = fig.add_subplot(gs[1:, 0])
ax_spec.bar(freqs[:61], A[:61], width=0.8, color="green", edgecolor="darkgray")
ax_spec.set_title("Амплітудний спектр сигналу (0–60 Гц)", fontsize=11)
ax_spec.set_xlabel("Частота f, Гц")
ax_spec.set_ylabel("Амплітуда A, В")
ax_spec.set_ylim(0, max(A[:61]) * 1.18)

ax_spec.annotate(
    f"f₁ = {f1_val} Гц\n(A = {A1_val:.2f} В)",
    xy=(f1_val, A1_val),
    xytext=(f1_val + 6, A1_val * 0.92),
    arrowprops=dict(arrowstyle="->", color="black", lw=1),
    fontsize=9, fontweight="bold"
)

bench_text = (
    f"Верифікація та швидкодія (N = 1024):\n"
    f"• Збіг ДПФ з np.fft.fft: {match_dft}\n"
    f"• Збіг ШПФ з np.fft.fft: {match_fft}\n"
    f"• Час ДПФ: {time_dft:.1f} мс | ШПФ: {time_fft:.1f} мс\n"
    f"• Прискорення ШПФ: {ratio:.1f}×"
)
ax_spec.text(
    0.97, 0.96, bench_text,
    transform=ax_spec.transAxes,
    fontsize=8.5, verticalalignment="top", horizontalalignment="right",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.95)
)

# Похибка апроксимації
ax_rmse = fig.add_subplot(gs[1, 1])
ax_rmse.semilogy(M_values, rmses, color="tab:blue", linewidth=1.6, label="RMSE(M)")
ax_rmse.axhline(RMSE_max, color="red", linestyle="--", linewidth=1.2, label=f"Поріг ({RMSE_max} В)")
ax_rmse.scatter([M_opt], [rmse_opt], color="red", zorder=5, s=35)

ax_rmse.annotate(
    f"M_opt = {M_opt}\n(RMSE = {rmse_opt:.4f} В)",
    xy=(M_opt, rmse_opt),
    xytext=(max(5, M_opt + 12), rmse_opt * 1e-4),
    arrowprops=dict(arrowstyle="->", color="red", lw=1),
    fontsize=8.5, fontweight="bold", color="red",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="pink", edgecolor="red", alpha=0.9)
)
ax_rmse.set_title("Похибка апроксимації залежно від кількості гармонік", fontsize=11)
ax_rmse.set_xlabel("Кількість гармонік M")
ax_rmse.set_ylabel("RMSE, В (log)")
ax_rmse.legend(loc="lower left", fontsize=8.5)

# Розподіл залишків при M_opt
ax_hist = fig.add_subplot(gs[2, 1])
ax_hist.hist(residuals, bins=16, density=True, color="lightblue", edgecolor="white", label="Залишки e")

e_grid = np.linspace(residuals.min() * 1.2, residuals.max() * 1.2, 200)
norm_pdf = (1 / (sigma_res * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (e_grid / sigma_res) ** 2)
ax_hist.plot(e_grid, norm_pdf, color="red", linewidth=1.6, label=f"N(0, {sigma_res:.2f}²)")

ax_hist.set_title(f"Розподіл залишків при M_opt = {M_opt}", fontsize=11)
ax_hist.set_xlabel("Залишок e, В")
ax_hist.set_ylabel("Щільність")
ax_hist.legend(loc="upper right", fontsize=8.5)

plt.show()