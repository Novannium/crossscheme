import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# Параметры задачи

a = 1.0           # Длина области по x
T = 2.0           # Конечное время
beta = 0.5        # Коэффициент трения
hx = 0.01         # Шаг по пространству
ht = 0.005        # Шаг по времени
Nx = int(a / hx) + 1  # Число узлов по пространству
Nt = int(T / ht) + 1  # Число узлов по времени
x = np.linspace(0, a, Nx)
t = np.linspace(0, T, Nt)


# Численное решение (с трением)

u_num = np.zeros((Nt, Nx))
u_num[0, :] = np.sin(np.pi * x)  # Начальное условие u(x,0)
u_num[1, :] = u_num[0, :]        # Начальная скорость ∂u/∂t(x,0) = 0

for m in range(1, Nt-1):
    for n in range(1, Nx-1):
        u_num[m+1, n] = (
            2 * u_num[m, n] - u_num[m-1, n] 
            + (ht**2 / hx**2) * (u_num[m, n-1] - 2*u_num[m, n] + u_num[m, n+1]) 
            + beta * ht * u_num[m-1, n]
        ) / (1 + beta * ht)
    # Граничные условия
    u_num[m+1, 0] = 0
    u_num[m+1, -1] = 0


# Точное решение

omega = np.sqrt((np.pi/a)**2 - (beta/2)**2)
u_exact = np.zeros_like(u_num)
for m in range(Nt):
    decay = np.exp(-beta * t[m] / 2)
    oscillation = np.cos(omega * t[m])
    spatial = np.sin(np.pi * x / a)  
    u_exact[m, :] = decay * spatial * oscillation



# Анализ амплитуды и показателя γ

amplitude_num = np.max(np.abs(u_num), axis=1)       
amplitude_theory = np.exp(-beta * t / 2)            

plt.figure(figsize=(10, 6))
plt.plot(t, amplitude_num, 'bo', markersize=4, label='Численная амплитуда')
plt.plot(t, amplitude_theory, 'r-', linewidth=2, label='Теория: $e^{-\\beta t/2}$')
plt.xlabel('Время $t$', fontsize=12)
plt.ylabel('Амплитуда', fontsize=12)
plt.legend()
plt.grid(True)
plt.title('Затухание амплитуды ($\\beta = 0.5$)')


# Сравнение с нулевым порядком (без трения)

beta_zero = 0.0
u_zero = np.zeros((Nt, Nx))
u_zero[0, :] = np.sin(np.pi * x)
u_zero[1, :] = u_zero[0, :]

for m in range(1, Nt-1):
    for n in range(1, Nx-1):
        u_zero[m+1, n] = (
            2 * u_zero[m, n] - u_zero[m-1, n] 
            + (ht**2 / hx**2) * (u_zero[m, n-1] - 2*u_zero[m, n] + u_zero[m, n+1])
        )
    u_zero[m+1, 0] = 0
    u_zero[m+1, -1] = 0

omega0 = np.sqrt((np.pi/a)**2 - (beta_zero/2)**2)
u_exact0 = np.zeros_like(u_num)
for m in range(Nt):
    decay = np.exp(-beta_zero * t[m] / 2)
    oscillation = np.cos(omega0 * t[m])
    spatial = np.sin(np.pi * x / a) 
    u_exact0[m, :] = decay * spatial * oscillation

plt.figure(figsize=(12, 6))
for ti in [0, 50, 100, 150]:
    plt.plot(x, u_zero[ti, :], '--', linewidth=2, label=f'Численное (t={ti*ht:.2f})')
    plt.plot(x, u_exact0[ti, :], linewidth=1, label=f'Точное (t={ti*ht:.2f})')
plt.xlabel('x', fontsize=12)
plt.ylabel('u(x,t)', fontsize=12)
plt.legend()
plt.grid(True)
plt.title('Сравнение численного и точного решений нулевое приближение')

# Сравнение с первым порядком

plt.figure(figsize=(12, 6))
for ti in [0, 50, 100, 150]:
    plt.plot(x, u_num[ti, :], '--', linewidth=2, label=f'Численное (t={ti*ht:.2f})')
    plt.plot(x, u_exact[ti, :], linewidth=1, label=f'Точное (t={ti*ht:.2f})')
plt.xlabel('x', fontsize=12)
plt.ylabel('u(x,t)', fontsize=12)
plt.legend()
plt.grid(True)
plt.title('Сравнение численного и точного решений первое приближение')

# Оценка погрешности

error = np.abs(u_num - u_exact)
max_error = np.max(error, axis=1)

plt.figure(figsize=(10, 6))
plt.plot(t, max_error, 'k-', linewidth=2)
plt.xlabel('$t$', fontsize=12)
plt.ylabel('$\\varepsilon(t)$', fontsize=12)
plt.grid(True)
plt.title('Максимальная погрешность $|u_{числ} - u_{точн}|$')

#Визуализация

fig = plt.figure(figsize=(14, 8))
ax = fig.add_subplot(111, projection='3d')
X_mesh, T_mesh = np.meshgrid(x, t)
ax.plot_surface(X_mesh, T_mesh, u_num, cmap='viridis', alpha=0.7)
ax.set_xlabel('$x$', fontsize=12)
ax.set_ylabel('$t$', fontsize=12)
ax.set_zlabel('$u(x, t)$', fontsize=12)
plt.title('3D: Численное решение уравнения колебаний с трением')


# Проверка сходимости (пример для hx = 0.02, 0.01, 0.005)

h_list = [0.02, 0.01, 0.005]
errors = []

for h in h_list:
    Nx_h = int(a / h) + 1
    x_h = np.linspace(0, a, Nx_h)
    u_h = np.zeros((Nt, Nx_h))
    u_h[0, :] = np.sin(np.pi * x_h)
    u_h[1, :] = u_h[0, :]
    
    for m in range(1, Nt-1):
        for n in range(1, Nx_h-1):
            u_h[m+1, n] = (
                2 * u_h[m, n] - u_h[m-1, n] 
                + (ht**2 / h**2) * (u_h[m, n-1] - 2*u_h[m, n] + u_h[m, n+1]) 
                + beta * ht * u_h[m-1, n]
            ) / (1 + beta * ht)
        u_h[m+1, 0] = 0
        u_h[m+1, -1] = 0
    
    error_h = np.max(np.abs(u_h[-1, :] - np.exp(-beta*T/2) * np.sin(np.pi*x_h) * np.cos(omega*T)))
    errors.append(error_h)

plt.figure(figsize=(10, 6))
plt.plot(h_list, errors, 'o-', label='Погрешность')
plt.xlabel('Шаг сетки $h$', fontsize=12)
plt.ylabel('$\\varepsilon$', fontsize=12)
plt.legend()
plt.grid(True)
plt.title('зависимость погрешности от шага сетки')


plt.figure(figsize=(10, 6))
plt.plot(h_list, [h**2+ht**2 for h in h_list], 'r--', label='$O(h^2)$')
plt.xlabel('Шаг сетки $h$', fontsize=12)
plt.ylabel('$\\varepsilon$', fontsize=12)
plt.legend()
plt.grid(True)
plt.title('Порядок сходимости метода')


plt.tight_layout()
plt.show()