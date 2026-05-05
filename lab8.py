import math
import cmath
import matplotlib.pyplot as plt
import numpy as np


# =====================================================================
# Хід роботи: Пункт 1. Табуляція та виділення коренів
# =====================================================================
#  трансцендентна функція F(x) = e^x - 2x - 2
def F(x):
    return math.exp(x) - 2 * x - 2


def dF(x):
    return math.exp(x) - 2


def d2F(x):
    return math.exp(x)


def task_1_tabulation():
    print("--- ПУНКТ 1: Табуляція ---")
    a, b = -2.0, 3.0
    h = 0.1

    # Запис у текстовий файл
    with open("tabulation.txt", "w") as f:
        x = a
        while x <= b:
            y = F(x)
            f.write(f"{x:.2f}\t{y:.4f}\n")
            x += h

    print("Табуляцію завершено, результати збережено у 'tabulation.txt'.")
    print("З графіку видно зміну знаку:")
    print("1) Корінь 1 (спадання) знаходиться біля x = -0.7")
    print("2) Корінь 2 (зростання) знаходиться біля x = 1.6\n")


# =====================================================================
# Хід роботи: Пункти 2, 3, 4. Ітераційні методи
# Критерій зупинки: |F(x_n+1)| < eps ТА |x_n+1 - x_n| < eps[cite: 1]
# =====================================================================
EPS = 1e-10 # наперед задана точність


def check_stop(x_next, x_curr):
    # умова досягнення точності
    return abs(F(x_next)) < EPS and abs(x_next - x_curr) < EPS


# 1. Метод простої ітерації (релаксації)
def simple_iteration(x0, tau):
    x_curr = x0
    iters = 0
    while True:
        iters += 1
        x_next = x_curr + tau * F(x_curr)
        if check_stop(x_next, x_curr):
            return x_next, iters
        x_curr = x_next
        if iters > 1000: return None, iters

    # 2. Метод Ньютона
def newton(x0):
    x_curr = x0
    iters = 0
    while True:
        iters += 1
        x_next = x_curr - F(x_curr) / dF(x_curr)
        if check_stop(x_next, x_curr):
            return x_next, iters
        x_curr = x_next


# 3. Метод Чебишева
def chebyshev(x0):
    x_curr = x0
    iters = 0
    while True:
        iters += 1
        f_val = F(x_curr)
        df_val = dF(x_curr)
        d2f_val = d2F(x_curr)

        term1 = f_val / df_val
        term2 = 0.5 * (f_val ** 2 * d2f_val) / (df_val ** 3)
        x_next = x_curr - term1 - term2

        if check_stop(x_next, x_curr):
            return x_next, iters
        x_curr = x_next


# 4. Метод хорд
def chord(x0, x1):
    iters = 0
    while True:
        iters += 1
        f_x1 = F(x1)
        f_x0 = F(x0)
        x_next = x1 - f_x1 * (x1 - x0) / (f_x1 - f_x0)

        if check_stop(x_next, x1):
            return x_next, iters
        x0, x1 = x1, x_next


# 5. Метод парабол
def parabola(x0, x1, x2):
    iters = 0
    while True:
        iters += 1
        f_x2_x1 = (F(x2) - F(x1)) / (x2 - x1)
        f_x1_x0 = (F(x1) - F(x0)) / (x1 - x0)
        f_x2_x1_x0 = (f_x2_x1 - f_x1_x0) / (x2 - x0)

        A = f_x2_x1_x0
        B = (x2 - x1) * f_x2_x1_x0 + f_x2_x1
        C = F(x2)

        D = cmath.sqrt(B ** 2 - 4 * A * C)

        delta1 = (-B + D) / (2 * A)
        delta2 = (-B - D) / (2 * A)

        if abs(delta1) < abs(delta2):
            delta = delta1
        else:
            delta = delta2

        x_next = x2 + delta.real

        if check_stop(x_next, x2):
            return x_next, iters
        x0, x1, x2 = x1, x2, x_next


# 6. Метод зворотної інтерполяції
def inverse_interp(x0, x1, x2):
    iters = 0
    while True:
        iters += 1
        y0, y1, y2 = F(x0), F(x1), F(x2)

        term1 = (y1 * y2) / ((y0 - y1) * (y0 - y2)) * x0
        term2 = (y0 * y2) / ((y1 - y0) * (y1 - y2)) * x1
        term3 = (y0 * y1) / ((y2 - y0) * (y2 - y1)) * x2

        x_next = term1 + term2 + term3

        if check_stop(x_next, x2):
            return x_next, iters
        x0, x1, x2 = x1, x2, x_next


def run_all_methods():
    print("--- ПУНКТ 4: Порівняння ітераційних методів ---")
    print(">> Дослідження кореня 1 (спадання функції):")
    x, it = simple_iteration(-0.7, 0.5);
    print(f"Проста ітерація: x = {x:.10f}, ітерацій = {it}")
    x, it = newton(-0.7);
    print(f"Ньютон:          x = {x:.10f}, ітерацій = {it}")
    x, it = chebyshev(-0.7);
    print(f"Чебишев:         x = {x:.10f}, ітерацій = {it}")
    x, it = chord(-0.8, -0.7);
    print(f"Хорд:            x = {x:.10f}, ітерацій = {it}")
    x, it = parabola(-0.9, -0.8, -0.7);
    print(f"Парабол:         x = {x:.10f}, ітерацій = {it}")
    x, it = inverse_interp(-0.9, -0.8, -0.7);
    print(f"Зворотна інт.:   x = {x:.10f}, ітерацій = {it}\n")

    print(">> Дослідження кореня 2 (зростання функції):")
    x, it = simple_iteration(1.6, -0.3);
    print(f"Проста ітерація: x = {x:.10f}, ітерацій = {it}")
    x, it = newton(1.6);
    print(f"Ньютон:          x = {x:.10f}, ітерацій = {it}")
    x, it = chebyshev(1.6);
    print(f"Чебишев:         x = {x:.10f}, ітерацій = {it}")
    x, it = chord(1.5, 1.6);
    print(f"Хорд:            x = {x:.10f}, ітерацій = {it}")
    x, it = parabola(1.4, 1.5, 1.6);
    print(f"Парабол:         x = {x:.10f}, ітерацій = {it}")
    x, it = inverse_interp(1.4, 1.5, 1.6);
    print(f"Зворотна інт.:   x = {x:.10f}, ітерацій = {it}\n")


# =====================================================================
# Хід роботи: Пункти 5, 6, 7. Алгебраїчне рівняння
# =====================================================================
def write_read_poly():
    print(" Робота з алгебраїчним рівнянням ")
    # ЗАДАЄМО рівняння третього порядку:
    # a0 = -2, a1 = -1, a2 = -1, a3 = 1
    # відповідає рівнянню: -2 - x - x^2 + x^3 = 0
    coeffs = [-2, -1, -1, 1]


    with open("poly.txt", "w") as f:
        for c in coeffs:
            f.write(f"{c}\n")

    read_coeffs = []
    with open("poly.txt", "r") as f:
        for line in f:
            read_coeffs.append(float(line.strip()))

    print(f"Зчитані коефіцієнти (a0, a1, a2, a3): {read_coeffs}")
    return read_coeffs


def poly_val(coeffs, x):
    res = 0
    for i, a in enumerate(coeffs):
        res += a * (x ** i)
    return res


# =====================================================================
# Хід роботи: Пункт 8. Метод Ньютона + схема Горнера
# =====================================================================
def horner_newton(coeffs, x0):
    print("--- ПУНКТ 8: Метод Ньютона (схема Горнера) ---")
    m = len(coeffs) - 1
    x_curr = x0
    iters = 0

    while True:
        iters += 1
        b = [0] * (m + 1)
        c = [0] * (m + 1)

        # Обчислення значень за схемою Горнера
        b[m] = coeffs[m]
        for i in range(m - 1, -1, -1):
            b[i] = coeffs[i] + x_curr * b[i + 1]

        c[m] = b[m]
        for i in range(m - 1, 0, -1):
            c[i] = b[i] + x_curr * c[i + 1]

        f_val = b[0]
        df_val = c[1]

        x_next = x_curr - f_val / df_val

        if abs(f_val) < EPS and abs(x_next - x_curr) < EPS:
            #  виводимо знайдений корінь і кількість ітерацій на екран
            print(f"Дійсний корінь: x = {x_next:.10f}, ітерацій = {iters}\n")
            return x_next
        x_curr = x_next



#  Пункт 9. Метод Ліна для комплексних коренів

def lin_method(coeffs, alpha0, beta0):
    print("--- ПУНКТ 9: Метод Ліна ---")
    iters = 0
    m = len(coeffs) - 1

    alpha, beta = alpha0, beta0

    while True:
        iters += 1
        # Обчислення p0, q0
        p0 = -2 * alpha
        q0 = alpha ** 2 + beta ** 2

        b = [0] * (m + 1)
        b[m] = coeffs[m]
        b[m - 1] = coeffs[m - 1] - p0 * b[m]

        for i in range(m - 2, 1, -1):
            b[i] = coeffs[i] - p0 * b[i + 1] - q0 * b[i + 2]

        # Запобіжник від ZeroDivisionError
        if abs(b[2]) < 1e-15:
            print(f"Помилка: b[2] стало нулем на ітерації {iters}.")
            print("Спробуйте інші початкові наближення (alpha, beta).")
            return None, None

        # Уточнення q1 та p1
        q1 = coeffs[0] / b[2]
        p1 = (coeffs[1] * b[2] - coeffs[0] * b[3]) / (b[2] ** 2)

        alpha_next = -p1 / 2

        val = q1 - alpha_next ** 2
        if val < 0:
            beta_next = math.sqrt(-val)
        else:
            beta_next = math.sqrt(val)

        if abs(alpha_next - alpha) < EPS and abs(beta_next - beta) < EPS:
            print(f"Комплексні корені: {alpha_next:.6f} ± {beta_next:.6f}i")
            print(f"Ітерацій витрачено: {iters}\n")
            return alpha_next, beta_next

        alpha, beta = alpha_next, beta_next


# =====================================================================
# ПОБУДОВА ГРАФІКІВ
# =====================================================================
def plot_functions():
    print("---ГРАФІКИ---")
    x_trans = np.linspace(-2, 3, 400)
    y_trans = [F(x) for x in x_trans]

    x_poly = np.linspace(-1.5, 3, 400)
    coeffs = [-2, -1, -1, 1]
    y_poly = [poly_val(coeffs, x) for x in x_poly]

    plt.figure(figsize=(12, 5))

    # Перший графік
    plt.subplot(1, 2, 1)
    plt.plot(x_trans, y_trans, label='F(x) = e^x - 2x - 2', color='blue')
    plt.axhline(0, color='black', linewidth=1)
    plt.axvline(0, color='black', linewidth=1)
    plt.title('Трансцендентна функція')
    plt.xlabel('x')
    plt.ylabel('F(x)')
    plt.grid(True)
    plt.legend()

    # Другий графік
    plt.subplot(1, 2, 2)
    plt.plot(x_poly, y_poly, label='P(x) = x^3 - x^2 - x - 2', color='red')
    plt.axhline(0, color='black', linewidth=1)
    plt.axvline(0, color='black', linewidth=1)
    plt.title('Алгебраїчне рівняння')
    plt.xlabel('x')
    plt.ylabel('P(x)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    task_1_tabulation()
    run_all_methods()

    A = write_read_poly()
    horner_newton(A, 1.5)

    # ВИПРАВЛЕННЯ: замість (0.5, 0.5) використовуємо інше початкове наближення
    # щоб уникнути ділення на нуль в b[2]
    lin_method(A, -1.0, 1.0)

    # Виклик функції графіків
    plot_functions()