import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.dates as mdates

# _____________________Настройка шрифтов и стилей_____________________
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

# _____________________Глобальные переменные_____________________
df_raw = None          # исходные данные (неизменяемые)
df_work = None         # рабочая копия после фильтрации
fig = None             # объект Figure Matplotlib
canvas = None          # холст Tkinter для встраивания графиков
current_chart = "line" # текущий отображаемый тип графика

# Элементы управления фильтрацией
cat_filter_combobox = None
start_date_entry = None
end_date_entry = None

# Переменные для настроек графиков
line_period_var = None      # период агрегации (D, W, M)
line_smooth_var = None      # флаг скользящего среднего
line_volatility_var = None  # чекбокс для волатильности
bar_agg_var = None          # агрегация для столбчатой диаграммы (sum/mean/median)

# _____________________1. ЗАГРУЗКА И ПРЕДОБРАБОТКА ДАННЫХ_____________________
def load_and_preprocess_data(filepath='data_final_view.csv'):
    """
    Читает CSV, очищает данные по правилам варианта, создаёт новые признаки,
    оптимизирует типы. Возвращает очищенный DataFrame.
    """
    global df_raw
    try:
        df = pd.read_csv(filepath)
        print("Имена колонок:", list(df.columns))

        # Проверка наличия обязательных колонок
        required = ['ts', 'cat_code', 'price', 'qty', 'discount']
        missing = [col for col in required if col not in df.columns]
        if missing:
            messagebox.showerror("Ошибка", f"Отсутствуют колонки: {missing}")
            return None

        # _____________________Обработка пропусков_____________________
        df['price'] = df.groupby('cat_code')['price'].transform(lambda x: x.fillna(x.median()))
        df['price'] = df['price'].fillna(df['price'].median())
        df['discount'] = df['discount'].fillna(0.0)
        df.dropna(subset=['cat_code'], inplace=True)

        # _____________________Удаление аномалий по правилам варианта_____________________
        df = df[df['qty'] > 0]                     # удалить нулевые количества
        df['discount'] = df['discount'].clip(lower=0)  # отрицательные скидки -> 0
        df = df[df['discount'] <= 0.9]             # скидка не более 90%

        if 'price' in df.columns:
            q05 = df['price'].quantile(0.05)       # 5-й процентиль
            q95 = df['price'].quantile(0.95)       # 95-й процентиль
            df = df[(df['price'] >= q05) & (df['price'] <= q95)]

        # _____________________Feature Engineering (создание новых признаков)_____________________
        df['datetime'] = pd.to_datetime(df['ts'], unit='s')
        df['date'] = df['datetime'].dt.date
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month'] = df['datetime'].dt.month

        # Выручка без скидки 
        df['revenue'] = df['price'] * df['qty']
        # Выручка с учётом скидки (для линейного графика)
        df['total'] = df['revenue'] * (1 - df['discount'])

        # Признак "высокая цена" (выше медианы по категории)
        median_price_by_cat = df.groupby('cat_code')['price'].transform('median')
        df['is_high_price'] = (df['price'] > median_price_by_cat).astype(int)

        # _____________________Оптимизация типов данных (экономия памяти)_____________________
        for col in df.select_dtypes(include=['int64']).columns:
            df[col] = df[col].astype('int32')
        for col in df.select_dtypes(include=['float64']).columns:
            df[col] = df[col].astype('float32')
        df['cat_code'] = df['cat_code'].astype('int8')
        df['hour'] = df['hour'].astype('int8')

        df = df.sort_values('ts').reset_index(drop=True)

        print(f"После очистки: {len(df)} строк")
        df_raw = df.copy()
        return df

    except Exception as e:
        messagebox.showerror("Ошибка", f"Не удалось загрузить данные:\n{str(e)}")
        return None

# _____________________2. ФУНКЦИЯ ФИЛЬТРАЦИИ_____________________
def apply_filters():
    global df_work, df_raw
    if df_raw is None:
        return
    filtered = df_raw.copy()

    # Фильтр по категории товара (мгновенный)
    if cat_filter_combobox is not None:
        selected_cat = cat_filter_combobox.get()
        if selected_cat != "Все категории":
            try:
                cat_val = int(selected_cat)
                filtered = filtered[filtered['cat_code'] == cat_val]
            except ValueError:
                pass

    # Фильтр по диапазону дат (применяется только при вызове apply_filters, т.е. по кнопке)
    if start_date_entry is not None and end_date_entry is not None:
        start_str = start_date_entry.get().strip()
        end_str = end_date_entry.get().strip()
        if start_str and end_str:
            try:
                start_date = pd.to_datetime(start_str, dayfirst=True)
                end_date = pd.to_datetime(end_str, dayfirst=True)
                
                # Проверка: дата начала не должна быть больше даты окончания
                if start_date > end_date:
                    messagebox.showerror(
                        "Ошибка диапазона дат",
                        "Дата начала не может быть позже даты окончания.\n"
                        "Пожалуйста, введите корректный диапазон."
                    )
                    return
                
                filtered = filtered[(filtered['datetime'] >= start_date) &
                                    (filtered['datetime'] <= end_date)]
            except Exception as error:
                messagebox.showerror(
                    "Ошибка ввода даты",
                    f"Не удалось распознать дату.\n"
                    f"Ожидается формат: ДД.ММ.ГГГГ (например, 31.12.2025)\n"
                    f"Причина: {str(error)}"
                )
                return   

    df_work = filtered

    # Перерисовка текущего графика
    if current_chart == "line":
        plot_line_chart()
    elif current_chart == "bar":
        plot_bar_chart()
    elif current_chart == "scatter":
        plot_scatter_chart()
    elif current_chart == "heatmap":
        plot_heatmap()
    else:
        plot_line_chart()

# _____________________3. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ_____________________
def clear_figure():
    """Полностью очищает текущую фигуру Matplotlib."""
    global fig
    if fig is not None:
        fig.clear()

# _____________________4. ФУНКЦИИ ПОСТРОЕНИЯ ГРАФИКОВ_____________________
def plot_line_chart():
    """
    Линейный график: динамика выручки (total) или волатильность цен (std price).
    Поддерживает агрегацию по дню/неделе/месяцу и скользящее среднее.
    """
    global df_work, fig, canvas, current_chart
    current_chart = "line"
    clear_figure()

    if df_work is None or len(df_work) == 0:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Нет данных", ha='center', va='center')
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout(); canvas.draw_idle()
        return

    period = line_period_var.get()
    if period == 'D':
        rule = 'D'
        freq_label = 'день'
    elif period == 'W':
        rule = 'W'
        freq_label = 'неделя'
    else:
        rule = 'ME'          
        freq_label = 'месяц'

    volatility_mode = line_volatility_var.get()

    if not volatility_mode:
        # Режим выручки
        df_agg = df_work.set_index('datetime').resample(rule)['total'].sum().reset_index()
        ylabel = 'Выручка (руб.)'
        title = f'Динамика выручки (агрегация по {freq_label})'
    else:
        # Режим волатильности: стандартное отклонение цены внутри периода
        df_agg = df_work.set_index('datetime').resample(rule)['price'].std().reset_index()
        ylabel = 'Стандартное отклонение цены (руб.)'
        title = f'Волатильность цен (агрегация по {freq_label})'

    df_agg['period'] = df_agg['datetime']

    ax = fig.add_subplot(111)
    sns.lineplot(data=df_agg, x='period', y=df_agg.columns[1], marker='o', markersize=8,
                 ax=ax, color='steelblue', label='Факт')

    # Скользящее среднее (если включено и точек достаточно)
    if line_smooth_var.get() and len(df_agg) >= 2:
        window = min(7, len(df_agg))
        df_agg['rolling'] = df_agg[df_agg.columns[1]].rolling(window=window, min_periods=1).mean()
        sns.lineplot(data=df_agg, x='period', y='rolling', ax=ax,
                     color='red', linestyle='--', label=f'Скользящее среднее ({window})')

    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Дата')
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend()

    # Форматирование оси X для месяцев
    if period == 'M':
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    else:
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    fig.tight_layout()
    canvas.draw_idle()

def plot_bar_chart():
    """
    Столбчатая диаграмма: выручка без скидки (revenue) по категориям.
    Позволяет выбрать агрегирующую функцию: сумма, среднее, медиана.
    """
    global df_work, fig, canvas, current_chart
    current_chart = "bar"
    clear_figure()

    if df_work is None or len(df_work) == 0:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Нет данных", ha='center', va='center')
        fig.tight_layout(); canvas.draw_idle()
        return

    agg_func = bar_agg_var.get()
    if agg_func == 'sum':
        by_cat = df_work.groupby('cat_code')['revenue'].sum().reset_index()
        ylabel = 'Суммарная выручка (руб.)'
        title = 'Выручка по категориям (сумма, без скидки)'
    elif agg_func == 'mean':
        by_cat = df_work.groupby('cat_code')['revenue'].mean().reset_index()
        ylabel = 'Средняя выручка на чек (руб.)'
        title = 'Средний чек по категориям (без скидки)'
    else:  # median
        by_cat = df_work.groupby('cat_code')['revenue'].median().reset_index()
        ylabel = 'Медианная выручка на чек (руб.)'
        title = 'Медианный чек по категориям (без скидки)'

    by_cat = by_cat.sort_values('revenue', ascending=False)
    ax = fig.add_subplot(111)
    sns.barplot(data=by_cat, x='cat_code', y='revenue', hue='cat_code', palette='viridis', legend=False, ax=ax)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Код категории')
    ax.set_ylabel(ylabel)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=90)
    fig.tight_layout()
    canvas.draw_idle()

def plot_scatter_chart():
    """
    Точечная диаграмма: зависимость цены от скидки.
    Цвет точки кодирует количество товара в чеке (qty).
    """
    global df_work, fig, canvas, current_chart
    current_chart = "scatter"
    clear_figure()

    if df_work is None or len(df_work) == 0:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Нет данных", ha='center', va='center')
        fig.tight_layout(); canvas.draw_idle()
        return

    ax = fig.add_subplot(111)
    sc = ax.scatter(df_work['price'], df_work['discount'],
                    c=df_work['qty'], cmap='plasma', alpha=0.6, s=15, rasterized=True)
    ax.set_title('Зависимость цены от скидки (цвет = количество)', fontsize=14)
    ax.set_xlabel('Цена (руб.)')
    ax.set_ylabel('Скидка (доля)')
    fig.colorbar(sc, ax=ax, label='Количество')
    ax.grid(True, linestyle='--', alpha=0.5)
    fig.tight_layout()
    canvas.draw_idle()

def plot_heatmap():
    """
    Тепловая карта корреляции числовых признаков.
    Исключаются номинальные колонки (ts, user_id, cat_code).
    """
    global df_work, fig, canvas, current_chart
    current_chart = "heatmap"
    clear_figure()

    if df_work is None or len(df_work) < 2:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Недостаточно данных", ha='center', va='center')
        fig.tight_layout(); canvas.draw_idle()
        return

    # Выбираем только числовые колонки, исключая номинальные
    numeric = df_work.select_dtypes(include=[np.number]).columns.tolist()
    exclude = ['ts', 'user_id', 'cat_code']
    numeric = [col for col in numeric if col not in exclude]
    # Оставляем только колонки с вариацией (nunique > 1)
    valid_cols = [col for col in numeric if df_work[col].nunique() > 1]
    if len(valid_cols) < 2:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Нет вариации данных", ha='center', va='center')
        fig.tight_layout(); canvas.draw_idle()
        return

    corr = df_work[valid_cols].corr()
    ax = fig.add_subplot(111)
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt='.2f', linewidths=0.5, ax=ax)
    ax.set_title('Корреляционная матрица', fontsize=14)
    fig.tight_layout()
    canvas.draw_idle()

# _____________________5. ЭКСПОРТ ГРАФИКА_____________________
def export_plot():
    """Сохраняет текущий график в файл PNG или PDF через диалоговое окно."""
    if fig is None:
        return
    filename = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")]
    )
    if filename:
        try:
            fig.savefig(filename, dpi=300, bbox_inches='tight')
            messagebox.showinfo("Успех", f"Сохранено: {filename}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить: {e}")

# _____________________6. ПОСТРОЕНИЕ ГРАФИЧЕСКОГО ИНТЕРФЕЙСА (GUI)_____________________
def create_gui():
    """Создаёт главное окно Tkinter, размещает все виджеты и холст Matplotlib."""
    global fig, canvas, df_work, cat_filter_combobox, start_date_entry, end_date_entry
    global line_period_var, line_smooth_var, line_volatility_var, bar_agg_var

    # Загрузка и предобработка данных
    df_work = load_and_preprocess_data()
    if df_work is None:
        return

    # _____________________Главное окно_____________________
    root = tk.Tk()
    root.title("Электронная коммерция - Дашборд (Вариант 2)")
    root.geometry("1500x900")
    root.configure(bg="#f0f2f5")

    # _____________________Панель фильтров_____________________
    filter_frame = tk.LabelFrame(root, text="Фильтры", bg="#f0f2f5", font=("Arial", 10, "bold"))
    filter_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

    # Выбор категории (мгновенное обновление)
    tk.Label(filter_frame, text="Категория:", bg="#f0f2f5").grid(row=0, column=0, padx=5, pady=5, sticky="e")
    categories = ["Все категории"] + sorted(df_work['cat_code'].unique().tolist())
    cat_filter_combobox = ttk.Combobox(filter_frame, values=categories, state="readonly", width=15)
    cat_filter_combobox.set("Все категории")
    cat_filter_combobox.grid(row=0, column=1, padx=5, pady=5)
    cat_filter_combobox.bind('<<ComboboxSelected>>', lambda e: apply_filters())

    # Диапазон дат (обновление только по кнопке)
    tk.Label(filter_frame, text="Дата от (ДД.ММ.ГГГГ):", bg="#f0f2f5").grid(row=0, column=2, padx=5, pady=5, sticky="e")
    start_date_entry = tk.Entry(filter_frame, width=12)
    start_date_entry.grid(row=0, column=3, padx=5, pady=5)

    tk.Label(filter_frame, text="до:", bg="#f0f2f5").grid(row=0, column=4, padx=5, pady=5)
    end_date_entry = tk.Entry(filter_frame, width=12)
    end_date_entry.grid(row=0, column=5, padx=5, pady=5)

    # Кнопка "Обновить" для применения дат
    btn_apply_date = tk.Button(filter_frame, text="Обновить", command=apply_filters,
                               bg="#607D8B", fg="white", font=("Arial", 9, "bold"))
    btn_apply_date.grid(row=0, column=6, padx=10, pady=5)

    # _____________________Панель настроек графиков_____________________
    settings_frame = tk.LabelFrame(root, text="Настройки графика", bg="#f0f2f5", font=("Arial", 10, "bold"))
    settings_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

    # Период для линейного графика
    tk.Label(settings_frame, text="Линейный: период", bg="#f0f2f5").grid(row=0, column=0, padx=5, pady=5, sticky="e")
    line_period_var = tk.StringVar(value="D")
    period_menu = ttk.Combobox(settings_frame, textvariable=line_period_var, values=["D", "W", "M"], state="readonly", width=5)
    period_menu.grid(row=0, column=1, padx=5, pady=5)
    period_menu.bind('<<ComboboxSelected>>', lambda e: apply_filters() if current_chart == "line" else None)

    # Скользящее среднее
    line_smooth_var = tk.BooleanVar(value=False)
    chk_smooth = tk.Checkbutton(settings_frame, text="Скользящее среднее (7)", variable=line_smooth_var,
                                 bg="#f0f2f5", command=lambda: apply_filters() if current_chart == "line" else None)
    chk_smooth.grid(row=0, column=2, padx=5, pady=5)

    # Волатильность цен
    line_volatility_var = tk.BooleanVar(value=False)
    chk_volatility = tk.Checkbutton(settings_frame, text="Волатильность цен (std price)", variable=line_volatility_var,
                                    bg="#f0f2f5", command=lambda: apply_filters() if current_chart == "line" else None)
    chk_volatility.grid(row=0, column=3, padx=5, pady=5)

    # Агрегация для столбчатой диаграммы
    tk.Label(settings_frame, text="Столбчатая: агрегация", bg="#f0f2f5").grid(row=0, column=4, padx=5, pady=5, sticky="e")
    bar_agg_var = tk.StringVar(value="sum")
    agg_menu = ttk.Combobox(settings_frame, textvariable=bar_agg_var, values=["sum", "mean", "median"], state="readonly", width=8)
    agg_menu.grid(row=0, column=5, padx=5, pady=5)
    agg_menu.bind('<<ComboboxSelected>>', lambda e: apply_filters() if current_chart == "bar" else None)

    # _____________________Панель кнопок выбора типа графика и экспорта_____________________
    button_frame = tk.Frame(root, bg="#f0f2f5")
    button_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

    btn_line = tk.Button(button_frame, text="Линейный график", command=plot_line_chart, bg="#4CAF50", fg="white", width=14)
    btn_line.pack(side=tk.LEFT, padx=2)
    btn_bar = tk.Button(button_frame, text="Столбчатая диаграмма", command=plot_bar_chart, bg="#2196F3", fg="white", width=16)
    btn_bar.pack(side=tk.LEFT, padx=2)
    btn_scatter = tk.Button(button_frame, text="Точечная диаграмма", command=plot_scatter_chart, bg="#FF9800", fg="white", width=16)
    btn_scatter.pack(side=tk.LEFT, padx=2)
    btn_heat = tk.Button(button_frame, text="Тепловая карта", command=plot_heatmap, bg="#9C27B0", fg="white", width=14)
    btn_heat.pack(side=tk.LEFT, padx=2)
    btn_export = tk.Button(button_frame, text="Экспорт графика", command=export_plot, bg="#F44336", fg="white", width=14)
    btn_export.pack(side=tk.RIGHT, padx=2)

    # _____________________Контейнер для графика и панель навигации_____________________
    plot_container = tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=1)
    plot_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    fig = Figure(figsize=(12, 6), dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=plot_container)   # адаптер для встраивания
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # Панель инструментов Matplotlib (лупа, домой, сохранение)
    toolbar = NavigationToolbar2Tk(canvas, plot_container)
    toolbar.update()
    toolbar.pack(side=tk.TOP, fill=tk.X)

    # _____________________Масштабирование колёсиком мыши (центр в точке курсора)_____________________
    def on_scroll(event):
        if event.inaxes is None:
            return
        ax = event.inaxes
        scale_factor = 0.9 if event.button == 'up' else 1.1
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        ax.set_xlim(x - (x - xlim[0]) * scale_factor, x + (xlim[1] - x) * scale_factor)
        ax.set_ylim(y - (y - ylim[0]) * scale_factor, y + (ylim[1] - y) * scale_factor)
        canvas.draw_idle()

    fig.canvas.mpl_connect('scroll_event', on_scroll)

    # _____________________Запуск с линейного графика по умолчанию_____________________
    plot_line_chart()
    root.mainloop()

# _____________________7. ТОЧКА ВХОДА_____________________
if __name__ == "__main__":
    create_gui()
