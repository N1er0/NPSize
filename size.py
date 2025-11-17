# v6.2
from io import BytesIO
from PIL import Image, ImageTk
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from scipy.stats import lognorm
from itertools import product
import concurrent.futures
import multiprocessing
import threading
import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy.optimize import minimize


class ParticleAnalyzer:
    """
    Класс для анализа наночастиц на ПЭМ-изображениях.
    Обеспечивает загрузку изображения, обработку, анализ размеров частиц
    и визуализацию результатов с использованием Tkinter.
    """
    
    @staticmethod
    def analyze_particle_independent(image_array, start_x, start_y):
        """Статический метод для анализа частицы."""
        area = 0
        height, width = image_array.shape
        x, y = start_x, start_y
        
        # Создаем копию массива для работы
        working_array = image_array.copy()
        
        # Используем очередь для обхода пикселей
        queue = [(x, y)]
        while queue:
            x, y = queue.pop(0)
            
            # Проверяем, находится ли пиксель в пределах массива и является ли частью частицы
            if 0 <= x < width and 0 <= y < height and working_array[y, x] != 0:
                area += 1
                working_array[y, x] = 0  # Помечаем пиксель как обработанный
                
                # Добавляем соседние пиксели в очередь
                for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                    queue.append((x + dx, y + dy))
        
        # Возвращаем размер частицы (диагональ) и обновленный массив
        return np.sqrt(area*4/3.14), working_array

    @staticmethod
    def process_region_independent(image_array, region_coords, pixel_to_nm_ratio):
        """Статический метод для обработки региона."""
        x1, y1, x2, y2 = region_coords
        
        # Создаем локальную копию данных для обработки
        region_data = image_array[y1:y2, x1:x2].copy()
        local_particles = []
        
        # Обрабатываем регион
        height, width = region_data.shape
        for y in range(height):
            for x in range(width):
                if region_data[y, x] != 0:
                    size, region_data = ParticleAnalyzer.analyze_particle_independent(region_data, x, y)
                    size = size * pixel_to_nm_ratio
                    local_particles.append(size)
        
        return local_particles
    
    def __init__(self, root):
        """Инициализация анализатора частиц с параметрами по умолчанию."""
        self.root = root
        self.root.title("Анализатор наночастиц")
        self.root.geometry("1400x900")
        
        # Инициализация системы перевода
        self.current_language = "ru"  # По умолчанию русский
        self.translations = {
            "ru": {
                "title": "Анализатор наночастиц",
                "control_management": "Управление анализом",
                "analysis_params": "Параметры анализа",
                "threshold": "Порог",
                "nm_per_pixel": "нм/пиксель",
                "min_size": "Мин.размер",
                "image_management": "Управление изображением",
                "select_image": "Выбрать изображение",
                "update_images": "Обновить изображения",
                "processing": "Обработка",
                "process": "Обработать",
                "heavy_processing": "Тяжёлая обработка",
                "save_txt": "Сохранить в txt",
                "graph_settings": "Настройка графика",
                "max_size": "Макс.размер",
                "bins": "Бины",
                "apply_to_graph": "Применить к графику",
                "exit": "Выход",
                "original_image": "Исходное изображение",
                "binary_image": "Бинаризованное изображение",
                "brightness_histogram": "Гистограмма яркости",
                "no_image": "Изображение: не выбрано",
                "processing_progress": "Выполняется обработка...",
                "parallel_processing": "Выполняется параллельная обработка...",
                "preparing": "Подготовка к обработке...",
                "progress": "Прогресс: {}%",
                "no_data": "Нет данных для отображения",
                "results": "Результаты анализа",
                "lognormal": "Лог-нормальное распределение",
                "histogram": "Гистограмма",
                "avg_size": "Средний размер = {:.2f} нм",
                "confidence": "95% ДИ: {:.2f}-{:.2f} нм",
                "particles_count": "Количество частиц = {}",
                "r_squared": "R² = {:.3f}",
                "warning": "Предупреждение",
                "error": "Ошибка",
                "success": "Успех",
                "no_image_warning": "Сначала выберите изображение!",
                "no_data_warning": "Нет данных для сохранения!",
                "save_success": "Данные сохранены в {}",
                "invalid_threshold": "Некорректное значение порога!",
                "invalid_params": "Проверьте правильность введенных параметров!",
                "brightness_hist": "Гистограмма яркости",
                "brightness_level": "Уровень яркости",
                "frequency": "Частота",
                "threshold_line": "Порог: {}"
            },
            "en": {
                "title": "Nanoparticle Analyzer",
                "control_management": "Analysis Control",
                "analysis_params": "Analysis Parameters",
                "threshold": "Threshold",
                "nm_per_pixel": "nm/pixel",
                "min_size": "Min.Size",
                "image_management": "Image Management",
                "select_image": "Select Image",
                "update_images": "Update Images",
                "processing": "Processing",
                "process": "Process",
                "heavy_processing": "Heavy Processing",
                "save_txt": "Save to txt",
                "graph_settings": "Graph Settings",
                "max_size": "Max.Size",
                "bins": "Bins",
                "apply_to_graph": "Apply to Graph",
                "exit": "Exit",
                "original_image": "Original Image",
                "binary_image": "Binary Image",
                "brightness_histogram": "Brightness Histogram",
                "no_image": "Image: not selected",
                "processing_progress": "Processing in progress...",
                "parallel_processing": "Parallel processing in progress...",
                "preparing": "Preparing for processing...",
                "progress": "Progress: {}%",
                "no_data": "No data to display",
                "results": "Analysis Results",
                "lognormal": "Log-normal distribution",
                "histogram": "Histogram",
                "avg_size": "Average size = {:.2f} nm",
                "confidence": "95% CI: {:.2f}-{:.2f} nm",
                "particles_count": "Particle count = {}",
                "r_squared": "R² = {:.3f}",
                "warning": "Warning",
                "error": "Error",
                "success": "Success",
                "no_image_warning": "Select an image first!",
                "no_data_warning": "No data to save!",
                "save_success": "Data saved to {}",
                "invalid_threshold": "Invalid threshold value!",
                "invalid_params": "Check the correctness of the entered parameters!",
                "brightness_hist": "Brightness Histogram",
                "brightness_level": "Brightness Level",
                "frequency": "Frequency",
                "threshold_line": "Threshold: {}"
            }
        }
        
        self.pixel_to_nm_ratio = 1
        self.threshold = 63
        self.size_limit = 5
        self.processed_image_data = []
        self.filename = None
        self.stop_requested = False
        self.executor = None
        self.futures = []
        
        # Новые параметры для управления графиком
        self.hist_max_x = None
        self.hist_bins = None
        
        # Создаем основной фрейм с разделением на три колонки
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Первая колонка - кнопки управления
        self.left_panel = ttk.Frame(self.main_frame, width=300)
        self.left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        self.left_panel.pack_propagate(False)  # Фиксируем ширину
        
        # Вторая колонка - изображения
        self.middle_panel = ttk.Frame(self.main_frame, width=400)
        self.middle_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        self.middle_panel.pack_propagate(False)  # Фиксируем ширину
        
        # Третья колонка - график результатов
        self.right_panel = ttk.Frame(self.main_frame)
        self.right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Создаем matplotlib figure для графика
        self.fig = Figure(figsize=(10, 6), dpi=100)
        self.graph_axes = self.fig.add_subplot(111)
        
        # Создаем canvas для matplotlib
        self.canvas = FigureCanvasTkAgg(self.fig, self.right_panel)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)
        
        # Создаем область для отображения изображений в средней колонке
        self.original_image_label = ttk.Label(self.middle_panel)
        self.original_image_label.pack(pady=5)
        
        self.binary_image_label = ttk.Label(self.middle_panel)
        self.binary_image_label.pack(pady=5)
        
        self.histogram_image_label = ttk.Label(self.middle_panel)
        self.histogram_image_label.pack(pady=5)
        
        # Начальный текст на графике
        self.progress_text = self.graph_axes.text(
            0.5, 0.5, 
            self._('no_image'), 
            fontsize=12, 
            horizontalalignment='center'
        )
        self.canvas.draw()

        # Создаем элементы управления в левой панели
        self.create_widgets()
        
        # Применяем перевод по умолчанию
        self.update_language()

    def _(self, key):
        """Вспомогательный метод для получения перевода по ключу"""
        return self.translations[self.current_language].get(key, key)

    def update_language(self):
        """Обновляет все текстовые элементы интерфейса в соответствии с текущим языком"""
        # Обновляем заголовок окна
        self.root.title(self._('title'))
        
        # Обновляем тексты вкладок и меток
        self.control_management_label.config(text=self._('control_management'))
        self.analysis_params_frame.config(text=self._('analysis_params'))
        self.threshold_label.config(text=self._('threshold'))
        self.nm_per_pixel_label.config(text=self._('nm_per_pixel'))
        self.min_size_label.config(text=self._('min_size'))
        self.image_management_frame.config(text=self._('image_management'))
        self.select_image_btn.config(text=self._('select_image'))
        self.view_image_btn.config(text=self._('update_images'))
        self.processing_frame.config(text=self._('processing'))
        self.start_processing_btn.config(text=self._('process'))
        self.parallel_processing_btn.config(text=self._('heavy_processing'))
        self.save_txt_btn.config(text=self._('save_txt'))
        self.graph_frame.config(text=self._('graph_settings'))
        self.max_x_label.config(text=self._('max_size'))
        self.bins_label.config(text=self._('bins'))
        self.apply_hist_btn.config(text=self._('apply_to_graph'))
        self.exit_btn.config(text=self._('exit'))
        self.language_btn.config(text="EN" if self.current_language == "ru" else "RU")
        
        # Обновляем метки изображений
        self.original_image_label.config(text=self._('original_image'))
        self.binary_image_label.config(text=self._('binary_image'))
        self.histogram_image_label.config(text=self._('brightness_histogram'))
        
        # Обновляем текст на графике, если он есть
        if hasattr(self, 'progress_text') and self.progress_text:
            current_text = self.progress_text.get_text()
            if current_text == self.translations["ru" if self.current_language == "en" else "en"]["no_image"]:
                self.progress_text.set_text(self._('no_image'))
            elif "Прогресс:" in current_text or "Progress:" in current_text:
                progress_value = current_text.split(":")[1].replace("%", "").strip()
                self.progress_text.set_text(self._('progress').format(progress_value))

    def toggle_language(self):
        """Переключает язык интерфейса"""
        self.current_language = "en" if self.current_language == "ru" else "ru"
        self.update_language()

    def create_widgets(self):
        """Создает элементы управления интерфейсом."""
        # Заголовок
        self.control_management_label = ttk.Label(self.left_panel, font=("Arial", 12, "bold"))
        self.control_management_label.pack(pady=(0, 15))
        
        # Фрейм для параметров
        self.analysis_params_frame = ttk.LabelFrame(self.left_panel, padding="10")
        self.analysis_params_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Поле для порога бинаризации
        threshold_frame = ttk.Frame(self.analysis_params_frame)
        threshold_frame.pack(fill=tk.X, pady=5)
        self.threshold_label = ttk.Label(threshold_frame)
        self.threshold_label.pack(side=tk.LEFT)
        self.threshold_var = tk.StringVar(value=str(self.threshold))
        self.threshold_entry = ttk.Entry(threshold_frame, textvariable=self.threshold_var, width=10)
        self.threshold_entry.pack(side=tk.RIGHT)
        
        # Поле для коэффициента преобразования
        ratio_frame = ttk.Frame(self.analysis_params_frame)
        ratio_frame.pack(fill=tk.X, pady=5)
        self.nm_per_pixel_label = ttk.Label(ratio_frame)
        self.nm_per_pixel_label.pack(side=tk.LEFT)
        self.pixel_to_nm_ratio_var = tk.StringVar(value=str(round(self.pixel_to_nm_ratio, 2)))
        self.pixel_to_nm_ratio_entry = ttk.Entry(ratio_frame, textvariable=self.pixel_to_nm_ratio_var, width=10)
        self.pixel_to_nm_ratio_entry.pack(side=tk.RIGHT)
        
        # Поле для минимального размера
        size_frame = ttk.Frame(self.analysis_params_frame)
        size_frame.pack(fill=tk.X, pady=5)
        self.min_size_label = ttk.Label(size_frame)
        self.min_size_label.pack(side=tk.LEFT)
        self.size_limit_var = tk.StringVar(value=str(self.size_limit))
        self.size_limit_entry = ttk.Entry(size_frame, textvariable=self.size_limit_var, width=10)
        self.size_limit_entry.pack(side=tk.RIGHT)
        
        # Фрейм для управления изображением
        self.image_management_frame = ttk.LabelFrame(self.left_panel, padding="10")
        self.image_management_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Кнопка выбора изображения
        self.select_image_btn = ttk.Button(self.image_management_frame, command=self.select_image)
        self.select_image_btn.pack(fill=tk.X, pady=5)
        
        # Кнопка просмотра изображения
        self.view_image_btn = ttk.Button(self.image_management_frame, command=self.view_image)
        self.view_image_btn.pack(fill=tk.X, pady=5)
        self.view_image_btn.state(['disabled'])
        
        # Фрейм для обработки
        self.processing_frame = ttk.LabelFrame(self.left_panel, padding="10")
        self.processing_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Кнопка начала обработки
        self.start_processing_btn = ttk.Button(self.processing_frame, command=self.start_processing)
        self.start_processing_btn.pack(fill=tk.X, pady=5)
        
        # Кнопка параллельной обработки
        self.parallel_processing_btn = ttk.Button(self.processing_frame, command=self.start_processing_parallel)
        self.parallel_processing_btn.pack(fill=tk.X, pady=5)
        
        # Кнопка сохранения результатов
        self.save_txt_btn = ttk.Button(self.processing_frame, command=self.save_to_txt)
        self.save_txt_btn.pack(fill=tk.X, pady=5)
        
        # Фрейм для настройки графика
        self.graph_frame = ttk.LabelFrame(self.left_panel, padding="10")
        self.graph_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Поле для максимального значения оси X
        max_x_frame = ttk.Frame(self.graph_frame)
        max_x_frame.pack(fill=tk.X, pady=5)
        self.max_x_label = ttk.Label(max_x_frame)
        self.max_x_label.pack(side=tk.LEFT)
        self.max_x_var = tk.StringVar()
        self.max_x_entry = ttk.Entry(max_x_frame, textvariable=self.max_x_var, width=10)
        self.max_x_entry.pack(side=tk.RIGHT)
        
        # Поле для количество бинов
        bins_frame = ttk.Frame(self.graph_frame)
        bins_frame.pack(fill=tk.X, pady=5)
        self.bins_label = ttk.Label(bins_frame)
        self.bins_label.pack(side=tk.LEFT)
        self.bins_var = tk.StringVar()
        self.bins_entry = ttk.Entry(bins_frame, textvariable=self.bins_var, width=10)
        self.bins_entry.pack(side=tk.RIGHT)
        
        # Кнопка применения настроек гистограммы
        self.apply_hist_btn = ttk.Button(self.graph_frame, command=self.apply_histogram_settings)
        self.apply_hist_btn.pack(fill=tk.X, pady=5)
        
        # Фрейм для системных кнопок
        system_frame = ttk.Frame(self.left_panel)
        system_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Кнопка переключения языка
        self.language_btn = ttk.Button(system_frame, command=self.toggle_language)
        self.language_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        
        # Кнопка выхода
        self.exit_btn = ttk.Button(system_frame, command=self.exit)
        self.exit_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(5, 0))

    def reset_parameters(self):
        """Сбрасывает все параметры к значениям по умолчанию."""
        self.pixel_to_nm_ratio = 500/306
        self.threshold = 60
        self.size_limit = 3
        self.processed_image_data = []
        self.filename = None
        self.stop_requested = False
        self.hist_max_x = None
        self.hist_bins = None
        
        # Сбрасываем значения в полях ввода
        self.threshold_var.set(str(self.threshold))
        self.pixel_to_nm_ratio_var.set(str(round(self.pixel_to_nm_ratio, 2)))
        self.size_limit_var.set(str(self.size_limit))
        self.max_x_var.set('')
        self.bins_var.set('')
        
        # Очищаем график
        self.graph_axes.clear()
        self.progress_text = self.graph_axes.text(
            0.5, 0.5, 
            self._('no_image'), 
            fontsize=12, 
            horizontalalignment='center'
        )
        self.canvas.draw()
        
        # Очищаем изображения
        self.original_image_label.config(image='')
        self.binary_image_label.config(image='')
        self.histogram_image_label.config(image='')
        
        # Деактивируем кнопку просмотра изображения
        self.view_image_btn.state(['disabled'])

    def stop_processing(self):
        """Останавливает все процессы и сбрасывает параметры."""
        self.stop_requested = True
        
        # Останавливаем пул процессов, если он существует
        if self.executor:
            print("Останавливаем процессы...")
            for future in self.futures:
                future.cancel()
            self.executor.shutdown(wait=False)
            self.executor = None
            self.futures = []
        
        # Сбрасываем параметры
        self.reset_parameters()
        print("Обработка остановлена, параметры сброшены")

    def analyze_particle(self, image_array, start_x, start_y):
        """
        Анализирует частицу на изображении, начиная с координат (start_x, start_y).
        Использует BFS (поиск в ширину) для обхода всех связанных пикселей частицы.
        
        Args:
            image_array: Массив изображения для анализа
            start_x: Начальная координата X частицы
            start_y: Начальная координата Y частицы
            
        Returns:
            tuple: (размер частицы, обновленный массив изображения)
        """
        # Проверяем, не запрошена ли остановка
        if self.stop_requested:
            return 0, image_array
            
        area = 0
        height, width = image_array.shape
        
        # Проверяем, что начальные координаты находятся в пределах массива
        if not (0 <= start_x < width and 0 <= start_y < height):
            return 0, image_array
            
        # Проверяем, что начальный пиксель является частью частицы
        if image_array[start_y, start_x] == 0:
            return 0, image_array
        
        # Используем очередь для обхода пикселей
        queue = [(start_x, start_y)]
        
        while queue:
            # Проверяем, не запрошена ли остановка
            if self.stop_requested:
                return 0, image_array
                
            x, y = queue.pop(0)
            
            # Проверяем, находится ли пиксель в пределах массива и является ли частью частицы
            if 0 <= x < width and 0 <= y < height and image_array[y, x] != 0:
                area += 1
                image_array[y, x] = 0  # Помечаем пиксель как обработанный
                
                # Добавляем соседние пиксели в очередь (8-связность для лучшего покрытия)
                for dx, dy in [(-1, -1), (0, -1), (1, -1), 
                               (-1, 0),           (1, 0),
                               (-1, 1),  (0, 1),  (1, 1)]:
                    nx, ny = x + dx, y + dy
                    # Проверяем, что новые координаты находятся в пределах массива
                    if 0 <= nx < width and 0 <= ny < height:
                        queue.append((nx, ny))
        
        # Возвращаем размер частицы (диагональ) и обновленный массив
        return np.sqrt(area*4/3.14), image_array

    def process_image(self):
        """Обрабатывает изображение и анализирует все частицы."""
        if not self.filename:
            print("Изображение не выбрано!")
            return
        
        # Сбрасываем флаг остановки
        self.stop_requested = False
        
        # Загрузка и подготовка изображения
        img = Image.open(self.filename).convert("L")  # Конвертируем в grayscale
        img = img.point(lambda x: 0 if x < self.threshold else 255)  # Бинаризация
        image_array = np.array(img)
        
        # Подготовка массива для анализа (1 - частица, 0 - фон)
        image_array[image_array == 0] = 1
        image_array[image_array == 255] = 0
        
        self.processed_image_data = []  # Сброс предыдущих данных
        
        # Расчет общего количества пикселей для отслеживания прогресса
        total_pixels = len(image_array) * len(image_array[0])
        prev_progress = 0
        
        # Обработка каждого пикселя изображения
        for i, j in product(range(len(image_array)), range(len(image_array[0]))):
            # Проверяем, не запрошена ли остановка
            if self.stop_requested:
                print("Обработка прервана пользователем")
                return
                
            if image_array[i][j] != 0:
                size, image_array = self.analyze_particle(image_array, j, i)
                size = size * self.pixel_to_nm_ratio  # Конвертация в нанометры
                self.processed_image_data.append(size)
            
            # Обновление прогресса обработки
            progress = int((len(image_array) * i + j) / total_pixels * 100)
            if prev_progress < progress:
                prev_progress = progress
                self.progress_text.set_text(self._('progress').format(progress))
                self.canvas.draw()
                self.root.update_idletasks()

        # Если обработка не была прервана, строим гистограмму
        if not self.stop_requested:
            self.plot_histogram()

    def process_image_parallel(self, num_processes=None):
        """Обрабатывает изображение параллельно, разбивая на регионы."""
        if not self.filename:
            print("Изображение не выбрано!")
            return
        
        # Определяем количество процессов (по умолчанию - количество ядер)
        if num_processes is None:
            num_processes = multiprocessing.cpu_count()
        
        # Сбрасываем флаг остановки
        self.stop_requested = False
        
        # Загрузка и подготовка изображения
        img = Image.open(self.filename).convert("L")
        img = img.point(lambda x: 0 if x < self.threshold else 255)
        image_array = np.array(img)
        
        # Подготовка массива для анализа
        image_array[image_array == 0] = 1
        image_array[image_array == 255] = 0
        
        # Разбиваем изображение на регионы БЕЗ ПЕРЕКРЫТИЯ
        height, width = image_array.shape
        region_size = max(height // num_processes, width // num_processes, 100)
        
        regions = []
        for y in range(0, height, region_size):
            for x in range(0, width, region_size):
                # БЕЗ перекрытия - просто обрезаем по границам
                x1 = x
                y1 = y
                x2 = min(width, x + region_size)
                y2 = min(height, y + region_size)
                # Добавляем только если регион не пустой
                if x2 > x1 and y2 > y1:
                    regions.append((x1, y1, x2, y2))
        
        # Используем контекстный менеджер для пула процессов
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
            # Подготавливаем задачи для выполнения
            self.processed_image_data = []
            futures = []
            
            # Создаем задачи для каждого региона
            for region in regions:
                # Передаем только необходимые данные, а не ссылки на объекты
                future = executor.submit(
                    ParticleAnalyzer.process_region_independent, 
                    image_array, 
                    region,
                    self.pixel_to_nm_ratio
                )
                futures.append(future)
            
            # Собираем результаты по мере готовности
            total_regions = len(regions)
            processed_regions = 0
            
            for future in concurrent.futures.as_completed(futures):
                if self.stop_requested:
                    # Отменяем все pending задачи при запросе остановки
                    for f in futures:
                        f.cancel()
                    break
                    
                try:
                    result = future.result()
                    self.processed_image_data.extend(result)
                    processed_regions += 1
                    
                    # Обновление прогресса (на основе количества обработанных регионов)
                    progress = int(processed_regions / total_regions * 100)
                    self.progress_text.set_text(self._('progress').format(progress))
                    self.canvas.draw()
                    self.root.update_idletasks()
                        
                except Exception as e:
                    print(f"Ошибка при обработке региона: {e}")
        
        # Если обработка не была прервана, строим гистограмму
        if not self.stop_requested:
            self.plot_histogram()
    
    def truncated_lognorm_fit(self, data, truncation_point):
        """
        Подгонка параметров логнормального распределения с учетом усечения данных.
        
        Args:
            data: Усеченные данные (только значения выше точки усечения)
            truncation_point: Точка усечения (минимальный размер частицы)
            
        Returns:
            tuple: Параметры распределения (shape, loc, scale)
        """
        if not data or len(data) == 0:
            return 0, 0, 1
        
        # Функция отрицательного лог-правдоподобия для усеченного распределения
        def neg_log_likelihood(params):
            s, scale = params
            # Плотность вероятности для наблюдаемых данных
            pdf_values = lognorm.pdf(data, s, loc=0, scale=scale)
            # Вероятность того, что наблюдение превышает точку усечения
            survival_prob = 1 - lognorm.cdf(truncation_point, s, loc=0, scale=scale)
            # Логарифмическое правдоподобие
            loglikelihood = np.sum(np.log(pdf_values)) - len(data) * np.log(survival_prob)
            return -loglikelihood
        
        # Начальные приближения из обычной подгонки
        initial_s, initial_loc, initial_scale = lognorm.fit(data, floc=0)
        initial_params = [initial_s, initial_scale]
        
        # Минимизация отрицательного лог-правдоподобия
        result = minimize(neg_log_likelihood, initial_params, 
                          bounds=[(0.001, 10), (0.001, None)])
        
        if result.success:
            s_opt, scale_opt = result.x
            return s_opt, 0, scale_opt
        else:
            # Если оптимизация не удалась, вернуть обычную подгонку
            return initial_s, initial_loc, initial_scale

    def plot_histogram(self):
        """Строит гистограмму и график лог-нормального распределения."""
        self.graph_axes.clear()
        self.graph_axes.set_title(self._('results'))
        
        # Фильтрация данных по минимальному размеру
        min_size_nm = self.size_limit
        filtered_data = [x for x in self.processed_image_data if x > min_size_nm]
        
        if not filtered_data:
            self.graph_axes.text(0.5, 0.5, self._('no_data'), 
                                fontsize=12, ha='center')
            self.canvas.draw()
            return
            
        # Подгонка лог-нормального распределения к данным
        try:
            # Оцениваем параметры логнормального распределения
            shape, loc, scale = lognorm.fit(filtered_data, floc=0)
            mu = np.log(scale)
            sigma = shape
            
        except Exception as e:
            print(f"Ошибка при подгонке распределения: {e}")
            return
        
        data_count = len(filtered_data)

        # Используем заданные пользователем параметры или автоматические значения
        if self.hist_max_x is not None:
            max_data_value = self.hist_max_x
        else:
            max_data_value = max(filtered_data) if filtered_data else 1
        
        if self.hist_bins is not None:
            bin_count = self.hist_bins
        else:
            bin_count = int(1 + np.log2(data_count)) if data_count > 0 else 1
        
        # Проверка сходимости (R²)
        hist, bin_edges = np.histogram(filtered_data, bins=bin_count, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        theoretical_pdf = lognorm.pdf(bin_centers, shape, loc, scale)
        
        # Вычисление R²
        ss_res = np.sum((hist - theoretical_pdf) ** 2)
        ss_tot = np.sum((hist - np.mean(hist)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Построение графика распределения
        x_values = np.linspace(0.0001, max_data_value, 1000)
        y_values = lognorm.pdf(x_values, shape, loc, scale)
        
        self.graph_axes.plot(x_values, y_values, 'r-', label=self._('lognormal'))
        
        # Построение гистограммы
        self.graph_axes.hist(
            filtered_data, 
            bins=bin_count, 
            range=(0, max_data_value), 
            density=True, 
            alpha=0.5, 
            label=self._('histogram'),
            rwidth=1
        )
        
        self.graph_axes.legend(loc='upper right')
        # Добавление текста с результатами
        ci_lower = np.exp(mu - 1.96 * sigma / np.sqrt(data_count))
        ci_upper = np.exp(mu + 1.96 * sigma / np.sqrt(data_count))
        result_text = (self._('avg_size').format(np.exp(mu)) + '\n' +
               self._('confidence').format(ci_lower, ci_upper) + '\n' +
               self._('particles_count').format(data_count) + '\n' +
               self._('r_squared').format(r_squared) + '\n')
        
        self.graph_axes.text(
            0.98, 0.7, 
            result_text, 
            fontsize=12, 
            transform=self.graph_axes.transAxes, 
            ha='right', 
            va='top', 
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')
        )
        
        self.canvas.draw()

    def apply_histogram_settings(self):
        """Применяет новые настройки гистограммы и перерисовывает график."""
        try:
            # Получаем значения из полей ввода
            if self.max_x_var.get().strip():
                self.hist_max_x = float(self.max_x_var.get())
            else:
                self.hist_max_x = None
                
            if self.bins_var.get().strip():
                self.hist_bins = int(self.bins_var.get())
            else:
                self.hist_bins = None    
                
            if self.pixel_to_nm_ratio_var.get().strip():
                self.pixel_to_nm_ratio = float(self.pixel_to_nm_ratio_var.get())
            else:
                self.pixel_to_nm_ratio = None      
                
            if self.size_limit_var.get().strip():
                self.size_limit = float(self.size_limit_var.get())
            else:
                self.size_limit = None

            
            # Перерисовываем гистограмму
            self.plot_histogram()
        except ValueError:
            messagebox.showerror(self._('error'), self._('invalid_params'))

    def save_to_txt(self):
        """Сохраняет размеры наночастиц в TXT-файл."""
        if not self.processed_image_data:
            messagebox.showwarning(self._('warning'), self._('no_data_warning'))
            return
            
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")]
        )
        
        if file_path:
            with open(file_path, 'w') as file:
                for size in self.processed_image_data:
                    file.write(f"{size}\n")
            messagebox.showinfo(self._('success'), self._('save_success').format(file_path))

    def select_image(self):
        """Обработчик выбора изображения."""
        self.filename = filedialog.askopenfilename(
            title=self._('select_image'), 
            filetypes=[("Image files", "*.tif *.png *.jpg *.jpeg")]
        )
        
        self.graph_axes.clear()
        
        if self.filename:
            display_text = f'{self._("no_image").split(":")[0]}: {self.filename}'
            self.progress_text = self.graph_axes.text(
                0.5, 0.5, 
                display_text, 
                fontsize=12, 
                horizontalalignment='center'
            )
            # Активируем кнопку просмотра изображения
            self.view_image_btn.state(['!disabled'])
            
            # Показываем изображения
            self.view_image()
        else:
            self.progress_text = self.graph_axes.text(
                0.5, 0.5, 
                self._('no_image'), 
                fontsize=12, 
                horizontalalignment='center'
            )
            # Деактивируем кнопку просмотра изображения
            self.view_image_btn.state(['disabled'])
            
        self.canvas.draw()

    def view_image(self):
        """Показывает загруженное изображение с гистограммой и бинаризацией."""
        if not self.filename:
            messagebox.showwarning(self._('warning'), self._('no_image_warning'))
            return
            
        # Загрузка и преобразование в grayscale
        img = Image.open(self.filename).convert("L")
        img_array = np.array(img)
        
        # Получение текущего порога из поля ввода
        try:
            threshold = int(self.threshold_var.get())
        except ValueError:
            messagebox.showerror(self._('error'), self._('invalid_threshold'))
            return
        
        # Бинаризация с текущим порогом
        binary_array = (img_array > threshold).astype(np.uint8) * 255
        
        # Построение гистограммы
        hist, bins = np.histogram(img_array.flatten(), bins=256, range=[0,256])
        
        # Отображаем исходное изображение
        img_pil = Image.fromarray(img_array).resize((300, 250))
        img_tk = ImageTk.PhotoImage(img_pil)
        self.original_image_label.config(image=img_tk)
        self.original_image_label.image = img_tk
        
        # Отображаем бинаризованное изображение
        binary_pil = Image.fromarray(binary_array).resize((300, 250))
        binary_tk = ImageTk.PhotoImage(binary_pil)
        self.binary_image_label.config(image=binary_tk)
        self.binary_image_label.image = binary_tk
        
        # Создаем и отображаем гистограмму
        fig_hist = Figure(figsize=(4, 3))
        ax_hist = fig_hist.add_subplot(111)
        ax_hist.bar(range(256), hist, color='gray', alpha=0.7)
        ax_hist.axvline(threshold, color='red', linestyle='--', 
                    label=self._('threshold_line').format(threshold))
        ax_hist.set_title(self._('brightness_hist'))
        ax_hist.set_xlabel(self._('brightness_level'))
        ax_hist.set_ylabel(self._('frequency'))
        ax_hist.legend()
            
        # Преобразуем гистограмму в изображение для Tkinter без сохранения на диск
        buf = BytesIO()
        fig_hist.savefig(buf, format='png', bbox_inches='tight', dpi=80)
        buf.seek(0)
        hist_img = Image.open(buf).resize((300, 250))
        hist_tk = ImageTk.PhotoImage(hist_img)
        self.histogram_image_label.config(image=hist_tk)
        self.histogram_image_label.image = hist_tk
        buf.close()

    def start_processing(self):
        """Запускает обработку изображения в отдельном потоке."""
        if not self.filename:
            messagebox.showwarning(self._('warning'), self._('no_image_warning'))
            return
        
        # Обновление параметров из полей ввода
        try:
            self.size_limit = float(self.size_limit_var.get())
            self.threshold = int(self.threshold_var.get())
            self.pixel_to_nm_ratio = float(self.pixel_to_nm_ratio_var.get())
        except ValueError:
            messagebox.showerror(self._('error'), self._('invalid_params'))
            return
        
        # Сброс графика и отображение прогресса
        self.graph_axes.clear()
        self.graph_axes.set_title(self._('processing_progress'))
        self.progress_text = self.graph_axes.text(
            0.5, 0.5, 
            self._('progress').format(0), 
            fontsize=12, 
            horizontalalignment='center'
        )
        self.canvas.draw()
        
        # Запускаем обработку в отдельном потоке
        thread = threading.Thread(target=self.process_image)
        thread.daemon = True
        thread.start()

    def start_processing_parallel(self):
        """Запускает параллельную обработку изображения в отдельном потоке."""
        if not self.filename:
            messagebox.showwarning(self._('warning'), self._('no_image_warning'))
            return
        
        # Обновление параметров из полей ввода
        try:
            self.size_limit = int(self.size_limit_var.get())
            self.threshold = int(self.threshold_var.get())
            self.pixel_to_nm_ratio = float(self.pixel_to_nm_ratio_var.get())
        except ValueError:
            messagebox.showerror(self._('error'), self._('invalid_params'))
            return
        
        # Сброс графика и отображение прогресса
        self.graph_axes.clear()
        self.graph_axes.set_title(self._('parallel_processing'))
        self.progress_text = self.graph_axes.text(
            0.5, 0.5, 
            self._('preparing'), 
            fontsize=12, 
            horizontalalignment='center'
        )
        self.canvas.draw()
        
        # Запускаем обработку в отдельном потоке
        thread = threading.Thread(target=self.process_image_parallel)
        thread.daemon = True
        thread.start()

    def exit(self):
        """Завершает работу приложения."""
        # Останавливаем все процессы перед выходом
        self.stop_processing()
        self.root.quit()
        self.root.destroy()

if __name__ == "__main__":
    # На Windows необходимо вызывать multiprocessing.freeze_support()
    multiprocessing.freeze_support()
    root = tk.Tk()
    app = ParticleAnalyzer(root)
    root.protocol("WM_DELETE_WINDOW", app.exit)
    root.mainloop()