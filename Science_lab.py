import sys
import numpy as np
import sympy as sp
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QLineEdit, QPushButton, QLabel, QHBoxLayout, QFormLayout, QDialog, QTextEdit
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy.optimize import fsolve
from scipy.optimize import brentq


class FunctionPlotter(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🔍 Исследование функции")
        self.setStyleSheet("""
            QWidget {
                font-family: Arial;
                font-size: 14px;
                background-color: #2b2b2b;
                color: #ffffff;
            }
            QLineEdit {
                padding: 5px;
                border-radius: 6px;
                border: 1px solid #888;
                font-size: 16px;
                background-color: #3c3f41;
                color: #ffffff;
            }
            QPushButton {
                padding: 6px 12px;
                font-size: 14px;
                border-radius: 6px;
                background-color: #3498db;
                color: white;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QLabel {
                font-size: 16px;
                color: #ffffff;
            }
        """)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout()
        self.central_widget.setLayout(self.layout)

        self.function_input = QLineEdit()
        self.function_input.setPlaceholderText("Введите функцию от x, например sin(x) + x**2")

        self.xmin_input = QLineEdit("-10")
        self.xmax_input = QLineEdit("10")

        range_layout = QFormLayout()
        range_layout.addRow("X min:", self.xmin_input)
        range_layout.addRow("X max:", self.xmax_input)

        self.plot_button = QPushButton("Построить график")
        self.plot_button.clicked.connect(self.plot_function)

        self.derivative_button = QPushButton("Построить производную")
        self.derivative_button.clicked.connect(self.plot_derivative)

        self.extrema_button = QPushButton("Найти экстремумы")
        self.extrema_button.clicked.connect(self.find_extrema)

        self.zeros_button = QPushButton("Нули функции")
        self.zeros_button.clicked.connect(self.find_zeros)

        self.parity_button = QPushButton("Проверить чётность")
        self.parity_button.clicked.connect(self.check_parity)

        self.domain_button = QPushButton("Область определения")
        self.domain_button.clicked.connect(self.find_domain)

        self.help_button = QPushButton("Справка")
        self.help_button.clicked.connect(self.show_help)

        self.asymptote_button = QPushButton("Асимптоты")
        self.asymptote_button.clicked.connect(self.find_asymptotes)

        button_layout = QHBoxLayout()
        for btn in [
            self.plot_button, self.derivative_button, self.extrema_button,
            self.zeros_button, self.asymptote_button,
            self.domain_button, self.parity_button, self.help_button
        ]:
            button_layout.addWidget(btn)


        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: darkred; font-size: 16px;")

        self.layout.addWidget(self.function_input)
        self.layout.addLayout(range_layout)
        self.layout.addLayout(button_layout)
        self.layout.addWidget(self.canvas)
        self.layout.addWidget(self.error_label)


    def get_x_range(self):
        try:
            xmin = float(self.xmin_input.text())
            xmax = float(self.xmax_input.text())
            if xmin >= xmax:
                raise ValueError("X min должен быть меньше X max")
            return xmin, xmax
        except Exception as e:
            raise ValueError(f"Некорректный диапазон X: {str(e)}")

    def plot_function(self):
        expr_text = self.function_input.text()
        x = sp.symbols('x')

        try:
            self.expr = sp.sympify(expr_text)
            func = sp.lambdify(x, self.expr, modules=["numpy"])

            xmin, xmax = self.get_x_range()
            self.x_vals = np.linspace(xmin, xmax, 400)
            self.y_vals = func(self.x_vals)

            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.plot(self.x_vals, self.y_vals, label=f'f(x) = {expr_text}', color='blue')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_title('График функции')
            ax.legend()
            ax.grid(True)

            self.canvas.draw()
            self.error_label.setText("")
        except Exception as e:
            self.error_label.setText(f"Ошибка: {str(e)}")

    def plot_derivative(self):
        if not hasattr(self, 'expr'):
            self.error_label.setText("Сначала постройте график функции!")
            return

        x = sp.symbols('x')
        try:
            derivative = sp.diff(self.expr, x)
            func_derivative = sp.lambdify(x, derivative, modules=["numpy"])

            y_derivative_vals = func_derivative(self.x_vals)

            ax = self.figure.gca()
            ax.plot(self.x_vals, y_derivative_vals, label=f"f'(x)", color='red', linestyle='--')
            ax.legend()
            self.canvas.draw()

            self.error_label.setText("")
        except Exception as e:
            self.error_label.setText(f"Ошибка: {str(e)}")

    def find_extrema(self):
        if not hasattr(self, 'expr'):
            self.error_label.setText("Сначала постройте график функции!")
            return

        x = sp.symbols('x')
        try:
            first_derivative = sp.diff(self.expr, x)
            second_derivative = sp.diff(first_derivative, x)
            func_deriv = sp.lambdify(x, first_derivative, modules=["numpy"])
            func = sp.lambdify(x, self.expr, modules=["numpy"])
            xmin, xmax = self.get_x_range()
            guesses = np.linspace(xmin, xmax, 20)

            extrema_x = []
            for guess in guesses:
                try:
                    root = fsolve(func_deriv, guess)[0]
                    if xmin <= root <= xmax and all(abs(root - r) > 1e-3 for r in extrema_x):
                        extrema_x.append(root)
                except Exception:
                    continue

            extrema_y = [func(x0) for x0 in extrema_x]
            extrema_types = []
            for x0 in extrema_x:
                second_val = second_derivative.subs(x, x0).evalf()
                if second_val > 0:
                    extrema_types.append("минимум")
                elif second_val < 0:
                    extrema_types.append("максимум")
                else:
                    extrema_types.append("не определено")

            ax = self.figure.gca()
            ax.scatter(extrema_x, extrema_y, color='green', marker='o', label='Экстремумы', zorder=5)
            ax.legend()
            self.canvas.draw()

            if extrema_x:
                info = [
                    f"{t} в x = {round(x0, 2)}, y = {round(y0, 2)}"
                    for x0, y0, t in zip(extrema_x, extrema_y, extrema_types)
                ]
                self.error_label.setText("Найдены:\n" + "\n".join(info))
            else:
                self.error_label.setText("Экстремумов не найдено.")

        except Exception as e:
            self.error_label.setText(f"Ошибка: {str(e)}")

    def find_zeros(self):
        if not hasattr(self, 'expr'):
            self.error_label.setText("Сначала постройте график функции!")
            return

        x = sp.symbols('x')
        try:
            xmin, xmax = self.get_x_range()
            zeros = sp.solve(self.expr, x)
            zeros_real = []
            for r in zeros:
                if r.is_real:
                    val = float(r.evalf())
                    if xmin <= val <= xmax:
                        zeros_real.append(val)

            if not zeros_real:
                func = sp.lambdify(x, self.expr, modules=["numpy"])
                x_vals = np.linspace(xmin, xmax, 1000)
                y_vals = func(x_vals)
                zeros_numeric = []
                for i in range(len(x_vals) - 1):
                    if y_vals[i] * y_vals[i + 1] < 0:
                        try:
                            root = brentq(func, x_vals[i], x_vals[i + 1])
                            if all(abs(root - r) > 1e-4 for r in zeros_numeric):
                                zeros_numeric.append(root)
                        except ValueError:
                            continue
                    elif abs(y_vals[i]) < 1e-4:
                        candidate = x_vals[i]
                        if all(abs(candidate - r) > 1e-4 for r in zeros_numeric):
                            zeros_numeric.append(candidate)
                zeros_real = zeros_numeric

            if zeros_real:
                ax = self.figure.gca()
                func = sp.lambdify(x, self.expr, modules=["numpy"])
                y_zeros = [func(float(z)) for z in zeros_real]
                ax.scatter(zeros_real, y_zeros, color='purple', marker='x', label='Нули')
                ax.legend()
                self.canvas.draw()

                info = [f"x = {round(z, 5)}" for z in zeros_real]
                self.error_label.setText("Нули функции:\n" + ", ".join(info))
            else:
                self.error_label.setText("Определить невозможно")

        except Exception as e:
            self.error_label.setText(f"Ошибка: {str(e)}")

    def check_parity(self):
        if not hasattr(self, 'expr'):
            self.error_label.setText("Сначала введите функцию!")
            return
        x = sp.symbols('x')
        try:
            even = sp.simplify(self.expr.subs(x, -x) - self.expr) == 0
            odd = sp.simplify(self.expr.subs(x, -x) + self.expr) == 0
            if even:
                self.error_label.setText("Функция чётная.")
            elif odd:
                self.error_label.setText("Функция нечётная.")
            else:
                self.error_label.setText("Функция не является ни чётной, ни нечётной.")
        except Exception as e:
            self.error_label.setText(f"Ошибка при проверке чётности: {str(e)}")

    def find_domain(self):
        if not hasattr(self, 'expr'):
            self.error_label.setText("Сначала введите функцию!")
            return
        x = sp.symbols('x')
        try:
            domain = sp.calculus.util.continuous_domain(self.expr, x, sp.S.Reals)
            self.error_label.setText(f"Область определения: {sp.pretty(domain)}")
        except Exception as e:
            self.error_label.setText(f"Ошибка при определении области: {str(e)}")

    def show_help(self):
        dialog = HelpDialog()
        dialog.exec_()

    def find_asymptotes(self):
        func_str = self.function_input.text()
        if not func_str:
            self.error_label.setText("Сначала введите функцию!")
            return

        x = sp.Symbol('x')
        try:
            func = sp.sympify(func_str)
            vertical = sp.solve(sp.denom(func), x)
            hor_limit_pos_inf = sp.limit(func, x, sp.oo)
            hor_limit_neg_inf = sp.limit(func, x, -sp.oo)

            k = sp.limit(func / x, x, sp.oo)
            b = sp.limit(func - k * x, x, sp.oo) if k.is_finite else None

            result = "Асимптоты:\n"

            if vertical:
                result += f"Вертикальные: x = {', '.join(str(v) for v in vertical)}\n"
            else:
                result += "Вертикальные: нет\n"

            h_asymptotes = []

            def format_limit(limit_val):
                if isinstance(limit_val, sp.AccumBounds):
                    return f"{limit_val.min} ≤ y ≤ {limit_val.max}"
                elif limit_val.is_finite:
                    return f"y = {limit_val}"
                return None

            formatted_pos = format_limit(hor_limit_pos_inf)
            formatted_neg = format_limit(hor_limit_neg_inf)

            if formatted_pos:
                h_asymptotes.append(formatted_pos)
            if formatted_neg and formatted_neg != formatted_pos:
                h_asymptotes.append(formatted_neg)

            result += "Горизонтальные: " + (", ".join(h_asymptotes) if h_asymptotes else "нет") + "\n"

            if k.is_finite and k != 0 and b is not None:
                result += f"Наклонная: y = {k}*x + {b}\n"
            else:
                result += "Наклонная: нет\n"

            self.error_label.setText(result)
        except Exception as e:
            self.error_label.setText(f"Ошибка: {str(e)}")


class HelpDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Справка по функциям")
        self.resize(400, 300)
        layout = QVBoxLayout()
        self.setLayout(layout)

        help_text = QTextEdit()
        help_text.setReadOnly(True)
        help_text.setText(
            "Примеры допустимых функций:\n"
            "\n"
            "  - x**2       — квадрат x\n"
            "  - sin(x)     — синус\n"
            "  - cos(x)     — косинус\n"
            "  - tan(x)     — тангенс\n"
            "  - log(x)     — натуральный логарифм (основание e)\n"
            "  - log(x, 10) — логарифм по основанию 10\n"
            "  - exp(x)     — экспонента (e^x)\n"
            "  - sqrt(x)    — квадратный корень\n"
            "\n"
            "Переменная должна быть обозначена как x.\n"
            "Например: sin(x) + log(x) + x**2"
        )
        layout.addWidget(help_text)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FunctionPlotter()
    window.resize(1000, 700)
    window.show()
    sys.exit(app.exec_())