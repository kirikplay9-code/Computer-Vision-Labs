from tkinter import Tk, Frame, Button, Label, Scale, HORIZONTAL, filedialog, messagebox
from PIL import Image, ImageTk
import image_processor as ip

orig_img = None
curr_img = None


def update_views():
    if orig_img is not None:
        orig_copy = orig_img.copy()
        orig_copy.thumbnail((430, 430))
        tk_orig = ImageTk.PhotoImage(orig_copy)
        lbl_orig.config(image=tk_orig)
        lbl_orig.image = tk_orig

    if curr_img is not None:
        curr_copy = curr_img.copy()
        curr_copy.thumbnail((430, 430))
        tk_curr = ImageTk.PhotoImage(curr_copy)
        lbl_res.config(image=tk_curr)
        lbl_res.image = tk_curr


def open_file():
    global orig_img, curr_img
    path = filedialog.askopenfilename(
        filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.tiff")]
    )
    if path:
        orig_img = Image.open(path).convert("RGB")
        orig_img.thumbnail((900, 900))
        curr_img = orig_img.copy()
        update_views()


def save_file():
    if curr_img is None:
        return
    path = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")]
    )
    if path:
        save_copy = curr_img
        if path.lower().endswith((".jpg", ".jpeg")) and save_copy.mode == "RGBA":
            save_copy = save_copy.convert("RGB")
        save_copy.save(path)


def run_canny():
    global curr_img
    if orig_img is None:
        return
    curr_img = ip.canny_edges(orig_img)
    update_views()


def run_roberts():
    global curr_img
    if orig_img is None:
        return
    curr_img = ip.roberts_edges(orig_img)
    update_views()


def run_kmeans():
    global curr_img
    if orig_img is None:
        return
    k = int(scl_clusters.get())
    curr_img = ip.kmeans_segmentation(orig_img, k=k)
    update_views()


def run_keypoints(method):
    global curr_img
    if orig_img is None:
        return
    curr_img = ip.detect_keypoints(orig_img, method=method)
    update_views()


def run_plate(crop_mode):
    global curr_img
    if orig_img is None:
        return
    res = ip.detect_license_plate(orig_img, crop_mode=crop_mode)
    if res is None:
        messagebox.showwarning("Результат", "Автомобильный номер не обнаружен на снимке.")
    else:
        curr_img = res
        update_views()


def reset_all():
    global curr_img
    if orig_img is not None:
        curr_img = orig_img.copy()
        update_views()


root = Tk()
root.title("Лабораторная работа №3 — Работа с контурами и с ключевыми точками")
root.geometry("1180x680")

left = Frame(root, padx=10, pady=10)
left.pack(side="left", fill="y")

right = Frame(root, padx=10, pady=10)
right.pack(side="right", expand=True, fill="both")

f_files = Frame(left)
f_files.pack(pady=4)
Button(f_files, text="Открыть", width=12, command=open_file).grid(row=0, column=0, padx=2)
Button(f_files, text="Сохранить", width=12, command=save_file).grid(row=0, column=1, padx=2)

Label(left, text="Выделение границ (контуров):").pack(pady=(12, 2))
Button(left, text="Детектор Canny", width=26, command=run_canny).pack(pady=2)
Button(left, text="Оператор Робертса", width=26, command=run_roberts).pack(pady=2)

Label(left, text="Сегментация (кластеризация):").pack(pady=(12, 0))
scl_clusters = Scale(
    left, from_=2, to=20, orient=HORIZONTAL, length=220,
    label="Число кластеров N (от 2 до 20):"
)
scl_clusters.set(4)
scl_clusters.pack(pady=2)
Button(left, text="Выполнить сегментацию", width=26, command=run_kmeans).pack(pady=2)

Label(left, text="Ключевые точки:").pack(pady=(12, 2))
Button(left, text="Ключевые точки (FAST)", width=26, command=lambda: run_keypoints("FAST")).pack(pady=2)
Button(left, text="Ключевые точки (SIFT)", width=26, command=lambda: run_keypoints("SIFT")).pack(pady=2)

Label(left, text="Поиск автомобильного номера:").pack(pady=(12, 2))
Button(left, text="Выделить номер рамкой", width=26, command=lambda: run_plate(False)).pack(pady=2)
Button(left, text="Обрезать всё кроме номера", width=26, command=lambda: run_plate(True)).pack(pady=2)

Button(left, text="Сбросить все", width=26, command=reset_all).pack(pady=(16, 2))

f_orig = Frame(right)
f_orig.pack(side="left", expand=True, fill="both", padx=5)
Label(f_orig, text="Исходное изображение:").pack(pady=4)
lbl_orig = Label(f_orig)
lbl_orig.pack(expand=True)

f_res = Frame(right)
f_res.pack(side="right", expand=True, fill="both", padx=5)
Label(f_res, text="Результат обработки:").pack(pady=4)
lbl_res = Label(f_res)
lbl_res.pack(expand=True)

root.mainloop()
