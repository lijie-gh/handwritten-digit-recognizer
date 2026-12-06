"""手写数字识别 · 单窗口版

32×32 手写板 → 预处理（裁剪 / 按重心居中 / BOX 缩放）→ CNN 集成 → 预测。
支持中英双语、笔迹粗细、抬笔自动识别、历史记录、Ctrl+Z 撤销。

运行：python app.py [--model model.onnx]
"""
import ctypes
import json
import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageGrab, ImageTk

if getattr(sys, "frozen", False):          # 打包成 exe 后，资源和模型放在 exe 旁边
    BASE = os.path.dirname(sys.executable)
else:
    BASE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(BASE, "settings.json")
MODEL_DIR = BASE          # 模型与设置所在目录（打包启动器会通过 --model 指向 exe 旁边）
START_MODEL = None
S = 280                               # 画板边长（28 的 10 倍）

BG = "#F3F3F3"
CARD = "#FFFFFF"
BORDER = "#E5E5E5"
TEXT = "#1B1B1B"
SUB = "#5D5D5D"
ACCENT = "#0067C0"
ACCENT_HOVER = "#1975C5"
BTN_BG = "#FBFBFB"
BTN_HOVER = "#F3F3F3"
BTN_BORDER = "#D6D6D6"
FONT = "Microsoft YaHei UI"
MONO = "Consolas"

T = {
    "zh": {
        "title": "手写数字识别", "subtitle": "CNN · 32×32 · MNIST", "settings": "设置",
        "chip_loading": "模型加载中…", "chip_loaded": "● 模型已加载 · {n} 集成 · CPU",
        "chip_none": "模型未加载",
        "draw": "手写板", "draw_sub": "280 → 32 px", "clear": "清空", "predict": "识别",
        "hint": "鼠标书写，抬笔自动识别 · Esc 清空 · Ctrl+Z 撤销",
        "result": "识别结果", "prefix": "预测数字是：", "waiting": "等待书写",
        "conf": "置信度 {v:.1f}%", "unsure": " · 不太确定，建议重写",
        "preview": "模型实际输入 32×32", "bars_tip": "识别后在此显示 0–9 概率",
        "params": "参数", "recog": "识别", "stroke": "笔迹粗细",
        "auto": "抬笔自动识别", "center": "按重心居中（推荐）",
        "model": "模型", "file": "文件", "browse": "浏览", "reload": "重新加载",
        "load_fail": "加载失败，请查看日志",
        "history": "历史", "copy": "复制结果", "clear_hist": "清空历史",
        "hist_tip": "最近 8 次",
        "log": "日志",
        "model_info": "{n} × {p:.2f}M · 单模最高 {a:.2f}%",
        "log_loaded": "已加载模型 {name}（{n} 个集成）· 单模最高 {a:.2f}%",
        "log_loaded_noacc": "已加载模型 {name}（{n} 个集成）",
        "log_load_fail": "模型加载失败：{e}",
        "log_no_model": "还没有可用的模型，请先加载模型",
        "log_pred": "预测数字是：{d}   置信度 {c:.1f}%",
        "log_second": "备选：{d}（{c:.1f}%）",
        "log_copied": "已复制：{text}",
        "set_title": "设置", "set_lang": "语言 / Language", "set_lang_tip": "保存后界面立即切换",
        "set_defaults": "启动默认值", "set_width": "默认笔迹粗细", "set_auto": "抬笔自动识别",
        "save": "保存", "cancel": "取消",
    },
    "en": {
        "title": "Digit Recognizer", "subtitle": "CNN · 32×32 · MNIST", "settings": "Settings",
        "chip_loading": "Loading model…", "chip_loaded": "● Model loaded · {n} models · CPU",
        "chip_none": "No model",
        "draw": "Drawing board", "draw_sub": "280 → 32 px", "clear": "Clear", "predict": "Predict",
        "hint": "Draw with mouse, auto-predict on release · Esc to clear · Ctrl+Z to undo",
        "result": "Result", "prefix": "Prediction:", "waiting": "Waiting for input",
        "conf": "Confidence {v:.1f}%", "unsure": " · not sure, try again",
        "preview": "Model input 32×32", "bars_tip": "Probabilities appear here",
        "params": "Parameters", "recog": "Recognition", "stroke": "Stroke width",
        "auto": "Auto predict on release", "center": "Center by center of mass",
        "model": "Model", "file": "File", "browse": "Browse", "reload": "Reload",
        "load_fail": "Load failed, check the log",
        "history": "History", "copy": "Copy result", "clear_hist": "Clear",
        "hist_tip": "Last 8",
        "log": "Log",
        "model_info": "{n} × {p:.2f}M · best single {a:.2f}%",
        "log_loaded": "Loaded {name} ({n} models) · best single {a:.2f}%",
        "log_loaded_noacc": "Loaded {name} ({n} models)",
        "log_load_fail": "Failed to load model: {e}",
        "log_no_model": "No model yet — load one first",
        "log_pred": "Prediction: {d}   confidence {c:.1f}%",
        "log_second": "2nd guess: {d} ({c:.1f}%)",
        "log_copied": "Copied: {text}",
        "set_title": "Settings", "set_lang": "Language / 语言", "set_lang_tip": "Applies right after saving",
        "set_defaults": "Startup defaults", "set_width": "Default stroke width", "set_auto": "Auto predict",
        "save": "Save", "cancel": "Cancel",
    },
}


def load_settings():
    d = {}
    try:
        with open(SETTINGS, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        pass
    return {"lang": d.get("lang", "zh") if d.get("lang") in ("zh", "en") else "zh",
            "width": int(d.get("width", 20)), "auto": bool(d.get("auto", True))}


def save_settings(d):
    try:
        with open(SETTINGS, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def emit(msg):
    try:
        if sys.stdout:
            print(msg)
    except Exception:
        pass


class Button(tk.Button):
    """扁平按钮：白底浅描边 / 蓝底主按钮"""

    def __init__(self, master, text, command, primary=False, **kw):
        self.primary = primary
        bg, fg = (ACCENT, "white") if primary else (BTN_BG, TEXT)
        super().__init__(master, text=text, command=command, bg=bg, fg=fg,
                         activebackground=ACCENT_HOVER if primary else BTN_HOVER,
                         activeforeground=fg, relief="flat", bd=0, cursor="hand2",
                         font=(FONT, 9), padx=12, pady=5, highlightthickness=0 if primary else 1,
                         highlightbackground=BTN_BORDER, highlightcolor=BTN_BORDER, **kw)
        self.bind("<Enter>", lambda e: self.config(bg=ACCENT_HOVER if primary else BTN_HOVER))
        self.bind("<Leave>", lambda e: self.config(bg=ACCENT if primary else BTN_BG))


class App:
    def __init__(self, root):
        self.root = root
        self.prefs = load_settings()
        self.lang = self.prefs["lang"]
        self.sess = None
        self.acc = None
        self.strokes = []
        self.mw = self.prefs["width"]
        self.probs = None
        self.history = []
        self._pending = None
        self._style()
        self._build()
        self.load(START_MODEL or "model.onnx")

    # ---------- 语言 ----------
    def t(self, key, **kw):
        s = T[self.lang].get(key) or T["zh"].get(key, key)
        try:
            return s.format(**kw) if kw else s
        except Exception:
            return s

    # ---------- 外观 ----------
    def _style(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("Win.Horizontal.TScale", background=ACCENT, troughcolor="#E8E8E8",
                     bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT, gripcount=0)
        st.map("Win.Horizontal.TScale", background=[("active", ACCENT_HOVER)])
        st.configure("Win.TCombobox", fieldbackground="white", background="white",
                     bordercolor=BTN_BORDER, arrowcolor="#444444", padding=2)
        st.map("Win.TCombobox", fieldbackground=[("readonly", "white")],
               selectbackground=[("readonly", "white")], selectforeground=[("readonly", TEXT)])

    def card(self, parent, title, sub=None, **kw):
        f = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1, **kw)
        hd = tk.Frame(f, bg=CARD)
        hd.pack(fill="x", padx=18, pady=(12, 0))
        tk.Label(hd, text=title, font=(FONT, 10, "bold"), bg=CARD, fg=TEXT).pack(side="left")
        if sub:
            tk.Label(hd, text=sub, font=(FONT, 8), bg=CARD, fg=SUB).pack(side="right", pady=(3, 0))
        return f

    def label(self, parent, text, size=9, color=SUB, **kw):
        return tk.Label(parent, text=text, font=(FONT, size), bg=CARD, fg=color, **kw)

    def check(self, parent, text, var):
        return tk.Checkbutton(parent, text=text, variable=var, font=(FONT, 9), bg=CARD,
                              fg=TEXT, activebackground=CARD, activeforeground=TEXT,
                              selectcolor="white", bd=0, highlightthickness=0, anchor="w",
                              cursor="hand2")

    # ---------- 布局 ----------
    def _build(self):
        r = self.root
        r.title(self.t("title"))
        r.configure(bg=BG)
        r.geometry("1040x868")
        r.minsize(960, 780)

        head = tk.Frame(r, bg=BG)
        head.pack(fill="x", padx=18, pady=(14, 8))
        tk.Label(head, text=self.t("title"), font=(FONT, 16, "bold"), bg=BG, fg=TEXT).pack(side="left")
        tk.Label(head, text=self.t("subtitle"), font=(FONT, 9), bg=BG, fg=SUB).pack(
            side="left", padx=(10, 0), pady=(6, 0))
        self.chip = tk.Label(head, text=self.t("chip_loading"), font=(FONT, 9), bg="#F0F0F0",
                             fg=SUB, padx=10, pady=3)
        self.chip.pack(side="right")
        Button(head, self.t("settings"), self.open_settings).pack(side="right", padx=(0, 8))

        body = tk.Frame(r, bg=BG)
        body.pack(fill="both", expand=True, padx=18)
        body.columnconfigure(0, minsize=336)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        self._panel_draw(body)
        self._panel_result(body)
        self._panel_params(r)

        r.bind("<Escape>", lambda e: self.clear())
        r.bind("<Return>", lambda e: self.predict())
        r.bind("<Control-z>", self.undo)
        r.bind("<Control-Z>", self.undo)
        try:
            r.iconbitmap(os.path.join(BASE, "app.ico"))
        except Exception:
            pass

    def _panel_draw(self, body):
        dc = self.card(body, self.t("draw"), self.t("draw_sub"))
        dc.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        self.canvas = tk.Canvas(dc, width=S, height=S, bg="#1A1A1A", highlightthickness=0,
                                cursor="pencil")
        self.canvas.pack(padx=18, pady=(10, 0))
        self.canvas.bind("<Button-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.end)

        bar = tk.Frame(dc, bg=CARD)
        bar.pack(fill="x", padx=18, pady=(12, 6))
        Button(bar, self.t("clear"), self.clear).pack(side="left")
        Button(bar, self.t("predict"), self.predict, primary=True).pack(side="right")
        self.hint = self.label(dc, self.t("hint"), 8)
        self.hint.pack(pady=(0, 12))

    def _panel_result(self, body):
        rc = self.card(body, self.t("result"))
        rc.grid(row=0, column=1, sticky="nsew")
        inner = tk.Frame(rc, bg=CARD)
        inner.pack(fill="both", expand=True, padx=18, pady=(10, 14))

        left = tk.Frame(inner, bg=CARD)
        left.pack(side="left", anchor="n", padx=(0, 12))
        row = tk.Frame(left, bg=CARD)
        row.pack(anchor="w")
        self.label(row, self.t("prefix"), 13).pack(side="left", anchor="s", pady=(0, 10))
        self.digit = tk.Label(row, text="?", font=("Segoe UI", 50, "bold"), bg=CARD, fg=ACCENT)
        self.digit.pack(side="left")
        self.conf = self.label(left, self.t("waiting"), 9)
        self.conf.pack(anchor="w", pady=(4, 10))

        pv = tk.Frame(left, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        pv.pack(anchor="w")
        self.blank = ImageTk.PhotoImage(Image.new("L", (128, 128), 0))
        self.prev_img = self.blank
        self.prev_lbl = tk.Label(pv, image=self.blank, bg="#1A1A1A", bd=0)
        self.prev_lbl.pack()
        self.label(left, self.t("preview"), 8).pack(anchor="w", pady=(4, 0))

        self.bars = tk.Canvas(inner, width=330, height=236, bg=CARD, highlightthickness=0)
        self.bars.pack(side="left", fill="both", expand=True)
        self.bars.bind("<Configure>", lambda e: self.draw_bars())

    def _panel_params(self, r):
        sc = self.card(r, self.t("params"))
        sc.pack(fill="x", padx=18, pady=(12, 14))
        grid = tk.Frame(sc, bg=CARD)
        grid.pack(fill="x", padx=18, pady=(6, 0))
        for c, w in ((0, 1), (2, 1), (4, 1)):
            grid.columnconfigure(c, weight=w)
        for c in (1, 3):
            tk.Frame(grid, bg=BORDER, width=1).grid(row=0, column=c, sticky="ns", padx=14)

        self._group_recog(grid, 0)
        self._group_model(grid, 2)
        self._group_history(grid, 4)

        lf = tk.Frame(sc, bg=CARD)
        lf.pack(fill="x", padx=18, pady=(12, 14))
        self.label(lf, self.t("log"), 9).pack(anchor="w", pady=(0, 2))
        box = tk.Frame(lf, bg=CARD)
        box.pack(fill="both", expand=True)
        self.log_text = tk.Text(box, height=5, bg="#FAFAFA", fg="#3C3C3C", relief="flat",
                                font=(MONO, 9), highlightthickness=1, highlightbackground=BORDER,
                                bd=0, padx=10, pady=6, wrap="word", state="disabled")
        self.log_text.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(box, orient="vertical", command=self.log_text.yview)
        sb.pack(side="right", fill="y")
        self.log_text.config(yscrollcommand=sb.set)

    def _group_recog(self, grid, col):
        g = tk.Frame(grid, bg=CARD)
        g.grid(row=0, column=col, sticky="new")
        self.label(g, self.t("recog"), 9, TEXT).grid(row=0, column=0, columnspan=3, sticky="w",
                                                     pady=(0, 6))

        self.label(g, self.t("stroke")).grid(row=1, column=0, sticky="w")
        self.lbl_w = self.label(g, f"{self.mw} px", 8)
        self.lbl_w.grid(row=1, column=2, sticky="w")
        self.scale = ttk.Scale(g, from_=8, to=40, orient="horizontal", length=110,
                               style="Win.Horizontal.TScale", command=self.on_width)
        self.scale.set(self.mw)
        self.scale.grid(row=1, column=1, padx=6)

        self.v_auto = tk.BooleanVar(value=self.prefs["auto"])
        self.v_center = tk.BooleanVar(value=True)
        self.check(g, self.t("auto"), self.v_auto).grid(row=2, column=0, columnspan=3,
                                                        sticky="w", pady=(6, 0))
        self.check(g, self.t("center"), self.v_center).grid(row=3, column=0, columnspan=3,
                                                            sticky="w")

    def _group_model(self, grid, col):
        g = tk.Frame(grid, bg=CARD)
        g.grid(row=0, column=col, sticky="new")
        g.columnconfigure(1, weight=1)
        self.label(g, self.t("model"), 9, TEXT).grid(row=0, column=0, columnspan=3, sticky="w",
                                                     pady=(0, 6))

        self.label(g, self.t("file")).grid(row=1, column=0, sticky="w")
        self.v_model = tk.StringVar(
            value=os.path.basename(START_MODEL) if START_MODEL else "model.onnx")
        e = tk.Entry(g, textvariable=self.v_model, font=(FONT, 9), bg="white", relief="flat",
                     highlightthickness=1, highlightbackground=BTN_BORDER, highlightcolor=ACCENT,
                     width=16)
        e.grid(row=1, column=1, columnspan=2, sticky="we", padx=(6, 0), ipady=2)

        Button(g, self.t("browse"), self.pick_model).grid(row=2, column=1, sticky="w",
                                                          padx=(6, 0), pady=(6, 0))
        Button(g, self.t("reload"), self.reload).grid(row=2, column=2, sticky="w", pady=(6, 0))
        self.lbl_m = self.label(g, "", 8)
        self.lbl_m.grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))

    def _group_history(self, grid, col):
        g = tk.Frame(grid, bg=CARD)
        g.grid(row=0, column=col, sticky="new")
        hd = tk.Frame(g, bg=CARD)
        hd.grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.label(hd, self.t("history"), 9, TEXT).pack(side="left")
        self.label(hd, self.t("hist_tip"), 8).pack(side="left", padx=(6, 0), pady=(2, 0))

        box = tk.Frame(g, bg=CARD)
        box.grid(row=1, column=0, sticky="w")
        self.hist = tk.Listbox(box, height=4, width=24, font=(MONO, 9), bg="white", fg=TEXT,
                               relief="flat", highlightthickness=1, highlightbackground=BTN_BORDER,
                               bd=0, activestyle="none", selectbackground="#E8F0FA",
                               selectforeground=TEXT, exportselection=False)
        self.hist.pack(side="left", fill="both", expand=True)
        for line in self.history:
            self.hist.insert("end", line)

        row = tk.Frame(g, bg=CARD)
        row.grid(row=2, column=0, sticky="w", pady=(8, 0))
        Button(row, self.t("copy"), self.copy_result).pack(side="left")
        Button(row, self.t("clear_hist"), self.clear_history).pack(side="left", padx=(6, 0))

    # ---------- 设置 ----------
    def open_settings(self):
        SettingsDialog(self)

    def apply_settings(self, prefs):
        changed_lang = prefs["lang"] != self.lang
        self.prefs = prefs
        save_settings(prefs)
        self.lang = prefs["lang"]
        if changed_lang:
            self.mw = prefs["width"]
            self.rebuild()
        self.mw = prefs["width"]
        self.scale.set(self.mw)
        self.on_width(self.mw)
        self.v_auto.set(prefs["auto"])

    def rebuild(self):
        """按当前语言重建界面，保留笔画、模型与历史"""
        self._cancel_pending()
        keep = dict(strokes=self.strokes, mw=self.mw, auto=self.v_auto.get(),
                    center=self.v_center.get(), model=self.v_model.get())
        for w in self.root.winfo_children():
            w.destroy()
        self._build()
        self.v_auto.set(keep["auto"])
        self.v_center.set(keep["center"])
        self.v_model.set(keep["model"])
        self.mw = keep["mw"]
        self.scale.set(self.mw)
        self.on_width(self.mw)
        self.strokes = keep["strokes"]
        self.paint()
        self.load(keep["model"] or "model.onnx")
        if self.strokes:
            self.predict()

    # ---------- 手写板 ----------
    def on_width(self, v):
        self.mw = int(float(v))
        self.lbl_w.config(text=f"{self.mw} px")

    def start(self, e):
        self._cancel_pending()
        self.strokes.append([(e.x, e.y)])
        r = self.mw / 2
        self.canvas.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, fill="white", outline="")

    def _cancel_pending(self):
        if self._pending:
            self.root.after_cancel(self._pending)
            self._pending = None

    def move(self, e):
        s = self.strokes[-1]
        x0, y0 = s[-1]
        s.append((e.x, e.y))
        self.canvas.create_line(x0, y0, e.x, e.y, fill="white", width=self.mw,
                                capstyle="round", smooth=True)

    def end(self, e):
        if self.v_auto.get():                 # 稍等一下，避免多笔数字被拆开误判
            self._cancel_pending()
            self._pending = self.root.after(350, self.predict)

    def clear(self):
        self._cancel_pending()
        self.strokes.clear()
        self.canvas.delete("all")
        self.digit.config(text="?", fg=ACCENT)
        self.conf.config(text=self.t("waiting"))
        self.probs = None
        self.prev_img = self.blank
        self.prev_lbl.config(image=self.blank)
        self.draw_bars()

    def undo(self, e=None):
        """Ctrl+Z 撤销最后一笔"""
        self._cancel_pending()
        if not self.strokes:
            return
        self.strokes.pop()
        self.paint()
        if self.strokes:
            self.predict()
        else:
            self.clear()

    def render(self):
        img = Image.new("L", (S, S), 0)
        d = ImageDraw.Draw(img)
        r = self.mw / 2
        for s in self.strokes:
            if len(s) == 1:
                x, y = s[0]
                d.ellipse([x - r, y - r, x + r, y + r], fill=255)
            else:
                d.line(s, fill=255, width=self.mw, joint="curve")
                for x, y in (s[0], s[-1]):
                    d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        return img

    def prep(self, img):
        box = img.getbbox()
        if not box:
            return None
        img = img.crop(box)
        w, h = img.size
        k = 20 / max(w, h)
        nw, nh = max(1, round(w * k)), max(1, round(h * k))
        img = img.resize((nw, nh), Image.BOX)            # 面积平均，边缘更接近 MNIST
        c = Image.new("L", (28, 28), 0)
        if self.v_center.get():                          # 按重心居中（MNIST 原始归一化方式）
            arr = np.asarray(img, dtype=np.float32)
            ys, xs = np.nonzero(arr > 40)
            cx = xs.mean() if len(xs) else nw / 2
            cy = ys.mean() if len(ys) else nh / 2
            ox, oy = int(round(14 - cx)), int(round(14 - cy))
        else:
            ox, oy = (28 - nw) // 2, (28 - nh) // 2
        c.paste(img, (ox, oy))
        img = c.resize((32, 32), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32) / 255.0
        return ((x - 0.1307) / 0.3081)[None, None, :, :].astype(np.float32)

    def predict(self):
        self._cancel_pending()
        if self.sess is None:
            self.log(self.t("log_no_model"))
            return
        x = self.prep(self.render())
        if x is None:
            return
        p = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]
        self.probs = p
        d, c = int(p.argmax()), float(p.max())
        color = ACCENT if c > 0.85 else ("#9D5D00" if c > 0.5 else "#C42B1C")
        note = "" if c > 0.5 else self.t("unsure")
        self.digit.config(text=str(d), fg=color)
        self.conf.config(text=self.t("conf", v=c * 100) + note)
        self.draw_bars()
        arr = (np.clip(x[0, 0] * 0.3081 + 0.1307, 0, 1) * 255).astype(np.uint8)
        self.prev_img = ImageTk.PhotoImage(Image.fromarray(arr).resize((128, 128), Image.NEAREST))
        self.prev_lbl.config(image=self.prev_img)
        msg = self.t("log_pred", d=d, c=c * 100)
        emit(msg)
        self.log(msg)
        self.add_history(d, c)
        if c < 0.9:                            # 把握不大时给出第二候选，方便判断
            order = np.argsort(p)[::-1]
            self.log(self.t("log_second", d=int(order[1]), c=float(p[order[1]]) * 100))

    # ---------- 概率条 ----------
    def draw_bars(self):
        c = self.bars
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50:
            w, h = 330, 236
        if self.probs is None:
            c.create_text(w / 2, h / 2, text=self.t("bars_tip"), font=(FONT, 9), fill="#9A9A9A")
            return
        best = int(self.probs.argmax())
        rowh = min(28, (h - 8) / 10)
        y0 = (h - rowh * 10) / 2
        barw = w - 96
        for d in range(10):
            y = y0 + d * rowh
            p = float(self.probs[d])
            c.create_text(10, y + rowh / 2, text=str(d), anchor="w",
                          font=(FONT, 9), fill=TEXT if d == best else SUB)
            c.create_rectangle(24, y + 2, 24 + barw, y + rowh - 4, fill="#F0F0F0", width=0)
            c.create_rectangle(24, y + 2, 24 + max(1, barw * p), y + rowh - 4,
                               fill=ACCENT if d == best else "#BFBFBF", width=0)
            c.create_text(w - 6, y + rowh / 2, text=f"{p * 100:4.1f}%", anchor="e",
                          font=(MONO, 8), fill=SUB if d != best else TEXT)

    # ---------- 模型 ----------
    def load(self, path):
        if not os.path.isabs(path):
            path = os.path.join(MODEL_DIR, path)
        try:
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            meta = sess.get_modelmeta().custom_metadata_map
            n = int(meta.get("n_models", 1))
            acc = float(meta.get("acc", 0)) or None
            pm = float(meta.get("params_m", 0))
        except Exception as e:
            self.chip.config(text=self.t("chip_none"), bg="#FDE7E9", fg="#C42B1C")
            self.lbl_m.config(text=self.t("load_fail"))
            self.log(self.t("log_load_fail", e=e))
            return
        self.sess, self.acc = sess, acc
        self.chip.config(text=self.t("chip_loaded", n=n), bg="#E8F6E9", fg="#0F7B0F")
        info = f"{n} × {pm:.2f}M"
        if acc:
            info = self.t("model_info", n=n, p=pm, a=acc * 100)
        self.lbl_m.config(text=info)
        name = os.path.basename(path)
        if acc:
            self.log(self.t("log_loaded", name=name, n=n, a=acc * 100))
        else:
            self.log(self.t("log_loaded_noacc", name=name, n=n))

    def reload(self):
        self.load(self.v_model.get().strip() or "model.onnx")

    def pick_model(self):
        p = filedialog.askopenfilename(title=self.t("model"), initialdir=MODEL_DIR,
                                       filetypes=[("ONNX", "*.onnx"), ("All", "*.*")])
        if p:
            self.v_model.set(p)
            self.load(p)

    # ---------- 历史 ----------
    def add_history(self, d, c):
        line = f"{d}    {c * 100:5.1f}%    {time.strftime('%H:%M:%S')}"
        self.history.insert(0, line)
        del self.history[8:]
        if hasattr(self, "hist"):
            self.hist.insert(0, line)
            if self.hist.size() > 8:
                self.hist.delete(8, "end")

    def clear_history(self):
        self.history.clear()
        if hasattr(self, "hist"):
            self.hist.delete(0, "end")

    def copy_result(self):
        d = self.digit.cget("text")
        if d == "?":
            return
        text = f"{self.t('prefix')}{d}"
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.log(self.t("log_copied", text=text))

    # ---------- 日志 ----------
    def log(self, msg):
        self.log_text.config(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    # ---------- 截图（自检用） ----------
    def shot(self, path):
        def go():
            self.strokes = [[(100, 62), (192, 62), (130, 218)]]
            self.paint()
            self.predict()
            self.root.update()
            time.sleep(0.3)
            self.root.update()
            x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
            ImageGrab.grab(bbox=(x, y, x + self.root.winfo_width(),
                                 y + self.root.winfo_height())).save(path)
            self.root.destroy()
        self.root.attributes("-topmost", True)
        self.root.after(900, go)

    def paint(self):
        self.canvas.delete("all")
        for s in self.strokes:
            if len(s) == 1:
                r = self.mw / 2
                self.canvas.create_oval(s[0][0] - r, s[0][1] - r, s[0][0] + r, s[0][1] + r,
                                        fill="white", outline="")
            else:
                self.canvas.create_line(*[c for p in s for c in p], fill="white",
                                        width=self.mw, capstyle="round", smooth=True)


class SettingsDialog(tk.Toplevel):
    """设置：语言 + 启动默认值"""

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.configure(bg=BG)
        self.title(app.t("set_title"))
        self.resizable(False, False)
        self.transient(app.root)
        w, h = 440, 300
        x = app.root.winfo_rootx() + (app.root.winfo_width() - w) // 2
        y = app.root.winfo_rooty() + (app.root.winfo_height() - h) // 4
        self.geometry(f"{w}x{h}+{x}+{y}")
        self._build()
        self.grab_set()
        self.focus_set()
        self.bind("<Escape>", lambda e: self.destroy())

    def _build(self):
        a = self.app
        tk.Label(self, text=a.t("set_title"), font=(FONT, 13, "bold"), bg=BG, fg=TEXT).pack(
            anchor="w", padx=22, pady=(16, 8))

        card = tk.Frame(self, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="both", expand=True, padx=18, pady=(0, 10))

        tk.Label(card, text=a.t("set_lang"), font=(FONT, 9, "bold"), bg=CARD, fg=TEXT).pack(
            anchor="w", padx=16, pady=(12, 2))
        self.v_lang = tk.StringVar(value=a.lang)
        row = tk.Frame(card, bg=CARD)
        row.pack(anchor="w", padx=16)
        for val, text in (("zh", "中文"), ("en", "English")):
            tk.Radiobutton(row, text=text, value=val, variable=self.v_lang, font=(FONT, 9),
                           bg=CARD, fg=TEXT, activebackground=CARD, selectcolor="white",
                           bd=0, highlightthickness=0, cursor="hand2").pack(side="left",
                                                                           padx=(0, 18))
        tk.Label(card, text=a.t("set_lang_tip"), font=(FONT, 8), bg=CARD, fg=SUB).pack(
            anchor="w", padx=16, pady=(0, 8))

        tk.Frame(card, bg=BORDER, height=1).pack(fill="x", padx=16, pady=(2, 6))
        tk.Label(card, text=a.t("set_defaults"), font=(FONT, 9, "bold"), bg=CARD, fg=TEXT).pack(
            anchor="w", padx=16, pady=(2, 4))

        row2 = tk.Frame(card, bg=CARD)
        row2.pack(fill="x", padx=16)
        tk.Label(row2, text=a.t("set_width"), font=(FONT, 9), bg=CARD, fg=TEXT).pack(side="left")
        self.v_width = tk.IntVar(value=a.prefs["width"])
        self.lbl_w = tk.Label(row2, text=f"{a.prefs['width']} px", font=(FONT, 8), bg=CARD, fg=SUB)
        self.lbl_w.pack(side="right")
        self.scale = ttk.Scale(row2, from_=8, to=40, orient="horizontal", length=150,
                               style="Win.Horizontal.TScale", command=self._on_w)
        self.scale.set(a.prefs["width"])
        self.scale.pack(side="left", padx=8)

        self.v_auto = tk.BooleanVar(value=a.prefs["auto"])
        tk.Checkbutton(card, text=a.t("set_auto"), variable=self.v_auto, font=(FONT, 9),
                       bg=CARD, fg=TEXT, activebackground=CARD, selectcolor="white", bd=0,
                       highlightthickness=0, anchor="w", cursor="hand2").pack(
            anchor="w", padx=16, pady=(8, 0))

        bar = tk.Frame(self, bg=BG)
        bar.pack(fill="x", padx=18, pady=(0, 14))
        Button(bar, a.t("cancel"), self.destroy).pack(side="right")
        Button(bar, a.t("save"), self._save, primary=True).pack(side="right", padx=(0, 8))

    def _on_w(self, v):
        self.lbl_w.config(text=f"{int(float(v))} px")

    def _save(self):
        prefs = {"lang": self.v_lang.get(), "width": int(float(self.scale.get())),
                 "auto": bool(self.v_auto.get())}
        self.destroy()
        self.app.apply_settings(prefs)


def main():
    global SETTINGS, MODEL_DIR, START_MODEL
    if "--model" in sys.argv:                 # 打包启动器：模型放在 exe 旁边
        START_MODEL = os.path.abspath(sys.argv[sys.argv.index("--model") + 1])
        MODEL_DIR = os.path.dirname(START_MODEL)
        SETTINGS = os.path.join(MODEL_DIR, "settings.json")
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    try:
        root = tk.Tk()
        app = App(root)
        try:                                  # 打包版：窗口就绪后关掉启动画面
            import pyi_splash
            pyi_splash.close()
        except Exception:
            pass
        if "--shot" in sys.argv:
            app.shot(sys.argv[sys.argv.index("--shot") + 1])
        root.mainloop()
    except Exception:
        import traceback
        try:
            messagebox.showerror("Error", traceback.format_exc())
        except Exception:
            pass


if __name__ == "__main__":
    main()
