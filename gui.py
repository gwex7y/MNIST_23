"""Окно рисования, монитор обучения и анализ ошибок MNIST."""

import queue
import threading
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk
import torch

import classifier as cnn

BG, WHITE, INK, MUTED = "#edf2f6", "#ffffff", "#183047", "#526779"
DARK, BLUE, GREEN = "#102f46", "#176d9a", "#16876e"
SIDE = 260


def label(parent, text="", size=11, bold=False, bg=WHITE, fg=INK, **options):
    return tk.Label(parent, text=text, bg=bg, fg=fg,
                    font=("Segoe UI", size, "bold" if bold else "normal"), **options)


class DigitApp:
    def __init__(self, root):
        self.root = root
        root.title("Рукописные цифры · MNIST")
        root.geometry("1060x700")
        root.minsize(910, 625)
        root.configure(bg=BG)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 11), background=BG, foreground=INK)
        style.configure("TButton", padding=(12, 7), background="#e0eaf0")
        style.configure("Accent.TButton", background=BLUE, foreground=WHITE)
        style.map("Accent.TButton", background=[("active", "#12587c")],
                  foreground=[("active", WHITE)])
        style.configure("TNotebook", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(19, 9), background="#dce8ee")
        style.map("TNotebook.Tab", background=[("selected", WHITE)])

        self.model = self.report = self.dataset = None
        self.error_index = 0
        self.history = []
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.running = False
        self.drawing = Image.new("L", (SIDE, SIDE))
        self.last = None
        self.status = tk.StringVar(value="Нарисуйте одну цифру от 0 до 9.")
        self.training_status = tk.StringVar(value="Загрузка результатов…")

        banner = tk.Frame(root, bg=DARK, padx=26, pady=14)
        banner.pack(fill="x")
        label(banner, "Распознавание рукописных цифр", 22, True, DARK, WHITE).pack(anchor="w")
        label(banner, "Свёрточная сеть PyTorch  /  MNIST", bg=DARK, fg="#c1d9e7").pack(anchor="w")

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=22, pady=(14, 8))
        self.draw_tab = tk.Frame(self.tabs, bg=WHITE, padx=20, pady=16)
        self.train_tab = tk.Frame(self.tabs, bg=WHITE, padx=20, pady=16)
        self.errors_tab = tk.Frame(self.tabs, bg=WHITE, padx=20, pady=16)
        for title, tab in (("Распознавание", self.draw_tab), ("Обучение", self.train_tab),
                           ("Ошибки модели", self.errors_tab)):
            self.tabs.add(tab, text=title)
        label(root, textvariable=self.status, fg=BLUE, bg=BG).pack(anchor="w", padx=24, pady=(0, 10))
        self.build_draw()
        self.build_train()
        self.build_errors()
        self.reload()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def build_draw(self):
        left = tk.Frame(self.draw_tab, bg=WHITE)
        left.pack(side="left", anchor="n", padx=(0, 26))
        label(left, "Поле для рисования", 15, True).pack(anchor="w")
        self.pad = tk.Canvas(left, width=SIDE, height=SIDE, bg="#0f1f2c", highlightthickness=0)
        self.pad.pack(pady=(8, 10), anchor="w")
        self.pad.bind("<Button-1>", self.stroke)
        self.pad.bind("<B1-Motion>", self.stroke)
        self.pad.bind("<ButtonRelease-1>", self.end_stroke)
        ttk.Button(left, text="Распознать", style="Accent.TButton", command=self.recognize).pack(
            fill="x", pady=(0, 6))
        actions = tk.Frame(left, bg=WHITE)
        actions.pack(fill="x")
        ttk.Button(actions, text="Пример MNIST", command=self.sample).pack(side="left")
        ttk.Button(actions, text="Очистить", command=self.clear).pack(side="right")

        right = tk.Frame(self.draw_tab, bg=WHITE)
        right.pack(side="left", fill="both", expand=True)
        label(right, "Предсказание", 15, True).pack(anchor="w")
        summary = tk.Frame(right, bg=WHITE)
        summary.pack(fill="x", pady=(2, 4))
        self.answer = label(summary, "—", 31, True, fg=BLUE)
        self.answer.pack(side="left")
        self.confidence = label(summary, "Нарисуйте цифру и нажмите «Распознать».", fg=MUTED)
        self.confidence.pack(side="left", padx=12)
        self.input_preview = label(summary, "28 × 28", size=10, bg=BG, fg=MUTED)
        self.input_preview.pack(side="right", padx=(4, 0))
        self.bars = tk.Canvas(right, bg=WHITE, height=235, highlightthickness=0)
        self.bars.pack(fill="x")
        self.probabilities = None
        self.bars.bind("<Configure>", lambda _: self.draw_scores())

    def build_train(self):
        bar = tk.Frame(self.train_tab, bg=WHITE)
        bar.pack(fill="x")
        label(bar, "Динамика обучения", 15, True).pack(side="left")
        self.train_button = ttk.Button(bar, text="Обучить заново", style="Accent.TButton",
                                       command=self.start_training)
        self.train_button.pack(side="right")
        self.epochs = tk.StringVar(value="5")
        ttk.Spinbox(bar, from_=1, to=50, width=4, textvariable=self.epochs).pack(side="right", padx=8)
        label(bar, "Эпохи", fg=MUTED).pack(side="right")
        label(self.train_tab, textvariable=self.training_status, fg=MUTED).pack(anchor="w", pady=8)
        self.charts = tk.Canvas(self.train_tab, bg=WHITE, highlightthickness=0)
        self.charts.pack(fill="both", expand=True)
        self.charts.bind("<Configure>", lambda _: self.draw_charts())

    def build_errors(self):
        row = tk.Frame(self.errors_tab, bg=WHITE)
        row.pack(fill="both", expand=True)
        left = tk.Frame(row, bg=WHITE)
        left.pack(side="left", fill="both", expand=True)
        label(left, "Матрица ошибок", 15, True).pack(anchor="w")
        label(left, "Строки — верная цифра, столбцы — предсказание", fg=MUTED).pack(anchor="w")
        self.matrix = tk.Canvas(left, width=455, height=355, bg=WHITE, highlightthickness=0)
        self.matrix.pack(anchor="w", pady=6)
        right = tk.Frame(row, bg=BG, padx=16, pady=12)
        right.pack(side="right", fill="y", padx=(12, 0))
        label(right, "Неверные предсказания", 15, True, BG).pack(anchor="w")
        self.error_summary = label(right, bg=BG, fg=MUTED, justify="left", wraplength=265)
        self.error_summary.pack(anchor="w", pady=(5, 6))
        self.error_image = label(right, "—", bg=BG)
        self.error_image.pack()
        self.error_details = label(right, bg=BG, justify="left")
        self.error_details.pack(anchor="w", pady=8)
        buttons = tk.Frame(right, bg=BG)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Назад", command=lambda: self.move_error(-1)).pack(side="left")
        ttk.Button(buttons, text="Далее", command=lambda: self.move_error(1)).pack(side="right")

    def reload(self):
        try:
            self.model, self.report = cnn.load_model()
        except (OSError, RuntimeError, ValueError):
            self.training_status.set("Нажмите «Обучить заново», чтобы создать модель.")
            return
        self.history = self.report["history"]
        total = int(self.report["matrix"].sum())
        self.training_status.set(f"Тест MNIST: {self.report['accuracy']:.2%} на {total:,} цифрах"
                                 f"   ·   Лучшая эпоха: {self.report['best_epoch']}".replace(",", " "))
        self.draw_charts()
        self.draw_matrix()
        self.error_index = 0
        self.show_error()

    def stroke(self, event):
        x, y = max(0, min(event.x, SIDE - 1)), max(0, min(event.y, SIDE - 1))
        if self.last is None:
            self.reset_prediction()
        draw = ImageDraw.Draw(self.drawing)
        if self.last is not None:
            self.pad.create_line(*self.last, x, y, width=19, fill=WHITE, capstyle="round")
            draw.line((*self.last, x, y), fill=255, width=19)
        self.pad.create_oval(x-9, y-9, x+9, y+9, fill=WHITE, outline="")
        draw.ellipse((x-9, y-9, x+9, y+9), fill=255)
        self.last = (x, y)

    def end_stroke(self, _event):
        self.last = None

    def reset_prediction(self):
        self.probabilities = None
        self.answer.configure(text="—")
        self.confidence.configure(text="Нажмите «Распознать».")
        self.input_preview.configure(image="", text="28 × 28")
        self.draw_scores()

    def clear(self):
        self.pad.delete("all")
        self.drawing = Image.new("L", (SIDE, SIDE))
        self.last = None
        self.reset_prediction()
        self.status.set("Нарисуйте одну цифру от 0 до 9.")

    def test_data(self):
        if self.dataset is None:
            self.dataset = cnn.mnist("t10k")
        return self.dataset

    def sample(self):
        try:
            images, _ = self.test_data()
            index = torch.randint(len(images), (1,)).item()
            self.clear()
            self.drawing = Image.fromarray(images[index].numpy()).resize((SIDE, SIDE))
            self.sample_photo = ImageTk.PhotoImage(self.drawing)
            self.pad.create_image(0, 0, image=self.sample_photo, anchor="nw")
            self.status.set(f"Загружен тестовый пример MNIST №{index}.")
        except (OSError, ValueError) as error:
            self.status.set(str(error))

    def recognize(self):
        if self.model is None:
            self.status.set("Сначала обучите модель на вкладке «Обучение».")
            return
        try:
            prepared = cnn.prepare_drawing(self.drawing)
        except ValueError as error:
            self.status.set(str(error))
            return
        self.probabilities = cnn.predict(self.model, prepared)
        digit = max(range(10), key=self.probabilities.__getitem__)
        self.answer.configure(text=str(digit))
        self.confidence.configure(text=f"{self.probabilities[digit]:.1%} по Softmax")
        self.input_photo = ImageTk.PhotoImage(prepared.resize((56, 56), Image.Resampling.NEAREST))
        self.input_preview.configure(image=self.input_photo, text="")
        self.draw_scores()
        self.status.set(f"Распознана цифра {digit}. Справа показан вход модели 28 × 28.")

    def draw_scores(self):
        self.bars.delete("all")
        width = self.bars.winfo_width()
        for digit, probability in enumerate(self.probabilities or [0] * 10):
            y = 12 + digit * 22
            self.bars.create_text(12, y, text=str(digit), fill=INK, font=("Segoe UI", 10))
            self.bars.create_rectangle(30, y-5, width-67, y+5, fill="#e1e9ee", outline="")
            if probability:
                self.bars.create_rectangle(30, y-5, 30+(width-97)*probability, y+5,
                                           fill=GREEN, outline="")
            self.bars.create_text(width-6, y, anchor="e", text=f"{probability:.1%}" if
                                  self.probabilities else "—", fill=MUTED, font=("Segoe UI", 9))

    def draw_charts(self):
        c = self.charts
        c.delete("all")
        width, height = c.winfo_width(), c.winfo_height()
        if width < 100 or height < 100:
            return
        for part, (title, first, second, percent) in enumerate((
                ("Потери CrossEntropy", "loss", "val_loss", False),
                ("Точность", "accuracy", "val_accuracy", True))):
            x0, x1 = part*width/2+57, (part+1)*width/2-26
            y0, y1 = 52, height-56
            values = [row[key] for row in self.history for key in (first, second)]
            low = max(0, min(values, default=0)-0.02) if percent else 0
            high = 1 if percent else max(values, default=0.1)*1.12
            c.create_text(x0, 19, text=title, anchor="w", fill=INK, font=("Segoe UI", 13, "bold"))
            for step in range(5):
                fraction = step/4
                y = y1-(y1-y0)*fraction
                value = low+(high-low)*fraction
                c.create_line(x0, y, x1, y, fill="#dbe5eb")
                c.create_text(x0-8, y, text=f"{value:.0%}" if percent else f"{value:.3f}",
                              anchor="e", fill=MUTED, font=("Segoe UI", 9))
            last = max(2, len(self.history))
            for i, row in enumerate(self.history):
                if last <= 10 or i in (0, last-1) or i % max(1, last//5) == 0:
                    c.create_text(x0+(x1-x0)*i/(last-1), y1+14, text=row["epoch"], fill=MUTED)
            for key, color, name, offset in ((first, BLUE, "Обучение", 0),
                                              (second, GREEN, "Валидация", 108)):
                points = [(x0+(x1-x0)*i/(last-1), y1-(y1-y0)*(row[key]-low)/(high-low))
                          for i, row in enumerate(self.history)]
                if len(points) > 1:
                    c.create_line(*points, fill=color, width=2)
                for x, y in points:
                    c.create_oval(x-4, y-4, x+4, y+4, fill=color, outline=WHITE)
                c.create_text(x0+offset, y1+36, text=name, anchor="w", fill=color)

    def draw_matrix(self):
        self.matrix.delete("all")
        grid = self.report["matrix"].tolist()
        maximum = max((value for y, row in enumerate(grid) for x, value in enumerate(row)
                       if x != y), default=1) or 1
        for y, row in enumerate(grid):
            self.matrix.create_text(17, 36+y*30, text=y, fill=INK)
            self.matrix.create_text(48+y*39, 12, text=y, fill=INK)
            for x, value in enumerate(row):
                u, v = 29+x*39, 22+y*30
                fraction = value/maximum if x != y else 0
                color = "#c5e8e0" if x == y else f"#ff{int(248-120*fraction):02x}{int(245-127*fraction):02x}"
                self.matrix.create_rectangle(u, v, u+38, v+29, fill=color, outline=WHITE)
                self.matrix.create_text(u+19, v+14, text=value, fill=INK, font=("Segoe UI", 9))
        pairs = sorted((value, y, x) for y, row in enumerate(grid)
                       for x, value in enumerate(row) if y != x and value)[-3:][::-1]
        self.matrix.create_text(29, 338, anchor="w", fill=MUTED, font=("Segoe UI", 9),
                                text="Частые ошибки: " + ", ".join(f"{y} → {x} ({v})" for v, y, x in pairs))

    def show_error(self):
        if self.report is None:
            self.error_summary.configure(text="Сначала обучите модель.")
            return
        wrong = self.report["wrong"]
        self.error_summary.configure(text=f"{len(wrong)} ошибок · точность {self.report['accuracy']:.2%}")
        if not len(wrong):
            self.error_details.configure(text="Ошибок нет.")
            return
        try:
            images, labels = self.test_data()
        except (OSError, ValueError) as error:
            self.error_details.configure(text=str(error))
            return
        index = int(wrong[self.error_index])
        image = Image.fromarray(images[index].numpy()).resize((112, 112), Image.Resampling.NEAREST)
        self.error_photo = ImageTk.PhotoImage(image)
        self.error_image.configure(image=self.error_photo, text="")
        self.error_details.configure(text=f"Пример {self.error_index+1} из {len(wrong)} · MNIST №{index}\n"
                                     f"Верная цифра: {int(labels[index])}\n"
                                     f"Предсказание: {int(self.report['predicted'][index])}\n"
                                     f"Оценка Softmax: {float(self.report['scores'][index]):.1%}")

    def move_error(self, step):
        if self.report is not None and len(self.report["wrong"]):
            self.error_index = (self.error_index + step) % len(self.report["wrong"])
            self.show_error()

    def start_training(self):
        if self.running:
            self.cancel.set()
            self.train_button.configure(state="disabled")
            return
        try:
            epochs = int(self.epochs.get())
            if not 1 <= epochs <= 50:
                raise ValueError
        except ValueError:
            self.training_status.set("Укажите целое число эпох от 1 до 50.")
            return
        self.running = True
        self.cancel.clear()
        self.history = []
        self.draw_charts()
        self.training_status.set("Подготовка выборок MNIST…")
        self.train_button.configure(text="Отменить")
        threading.Thread(target=self.worker, args=(epochs,), daemon=True).start()
        self.root.after(100, self.poll)

    def worker(self, epochs):
        try:
            cnn.train(epochs, progress=lambda row: self.events.put(("epoch", row)),
                      cancelled=self.cancel.is_set)
            self.events.put(("done", ""))
        except Exception as error:
            self.events.put(("done", str(error)))

    def poll(self):
        while not self.events.empty():
            action, payload = self.events.get()
            if action == "epoch":
                self.history.append(payload)
                self.draw_charts()
                self.training_status.set(f"Эпоха {payload['epoch']} · "
                                         f"Точность на валидации {payload['val_accuracy']:.2%}")
            else:
                self.running = False
                self.train_button.configure(text="Обучить заново", state="normal")
                self.reload()
                if payload:
                    self.training_status.set(payload)
        if self.running:
            self.root.after(100, self.poll)

    def close(self):
        if self.running:
            self.cancel.set()
            self.training_status.set("Отмена обучения… Закройте окно после остановки.")
        else:
            self.root.destroy()


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = tk.Tk()
    DigitApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
