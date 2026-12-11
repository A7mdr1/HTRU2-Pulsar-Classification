"""Desktop GUI for HTRU2 Pulsar Star Classification using the saved best model."""

import math
import pickle
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "best_model.pkl"

FEATURES = [
    ("Mean_IP", "Mean of Integrated Profile", "e.g. 48.37"),
    ("Std_IP", "Std. Dev. of Integrated Profile", "e.g. 30.06"),
    ("Kurtosis_IP", "Excess Kurtosis of Profile", "e.g. 4.50"),
    ("Skewness_IP", "Skewness of Integrated Profile", "e.g. 27.92"),
    ("Mean_DMSNR", "Mean of DM-SNR Curve", "e.g. 69.84"),
    ("Std_DMSNR", "Std. Dev. of DM-SNR Curve", "e.g. 74.18"),
    ("Kurtosis_DMSNR", "Excess Kurtosis of DM-SNR", "e.g. 0.74"),
    ("Skewness_DMSNR", "Skewness of DM-SNR Curve", "e.g. -0.61"),
]

# Unseen test-set reference samples for quick verification
SAMPLE_PULSAR = {
    "Mean_IP": "48.3672",
    "Std_IP": "30.0577",
    "Kurtosis_IP": "4.5009",
    "Skewness_IP": "27.9179",
    "Mean_DMSNR": "69.8386",
    "Std_DMSNR": "74.1808",
    "Kurtosis_DMSNR": "0.7406",
    "Skewness_DMSNR": "-0.6060",
}

SAMPLE_NOISE = {
    "Mean_IP": "135.7500",
    "Std_IP": "44.2327",
    "Kurtosis_IP": "-0.0188",
    "Skewness_IP": "0.2274",
    "Mean_DMSNR": "2.4189",
    "Std_DMSNR": "13.7250",
    "Kurtosis_DMSNR": "9.4362",
    "Skewness_DMSNR": "123.4651",
}


def load_model(path: Path = MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at:\n{path}\nRun pulsar_classification.ipynb first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


class PulsarClassifierApp:
    """Clean Tkinter application for interactive pulsar candidate prediction."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("HTRU2 Pulsar Star Classifier — CAI3101")
        self.root.configure(bg="#f4f6f9")
        self.root.resizable(False, False)

        self.model = load_model()
        self.entries: dict[str, tk.Entry] = {}

        self._configure_styles()
        self._build_ui()

    def _configure_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(16, 8),
                        background="#1f4e79", foreground="white", borderwidth=0)
        style.map("Primary.TButton", background=[("active", "#163a5c")])

        style.configure("Secondary.TButton", font=("Segoe UI", 9), padding=(10, 6),
                        background="#e2e8f0", foreground="#1e293b", borderwidth=0)
        style.map("Secondary.TButton", background=[("active", "#cbd5e1")])

    def _build_ui(self) -> None:
        # Header banner
        header = tk.Frame(self.root, bg="#0f2942", padx=24, pady=16)
        header.pack(fill="x")

        tk.Label(
            header,
            text="HTRU2 Pulsar Star Classifier",
            font=("Segoe UI", 16, "bold"),
            fg="#ffffff",
            bg="#0f2942",
        ).pack(anchor="w")

        model_label = "KNN (K = 3) with StandardScaler"
        tk.Label(
            header,
            text=f"Loaded Model: {model_label}   |   8 Continuous Signal Features",
            font=("Segoe UI", 10),
            fg="#cbd5e1",
            bg="#0f2942",
        ).pack(anchor="w", pady=(3, 0))

        # Main container
        main = tk.Frame(self.root, bg="#f4f6f9", padx=22, pady=18)
        main.pack(fill="both", expand=True)

        # Two-column feature cards
        cards_frame = tk.Frame(main, bg="#f4f6f9")
        cards_frame.pack(fill="x")

        left_card = self._make_card(cards_frame, "Integrated Pulse Profile (Features 1–4)")
        left_card.pack(side="left", fill="both", expand=True, padx=(0, 8))

        right_card = self._make_card(cards_frame, "DM-SNR Curve (Features 5–8)")
        right_card.pack(side="left", fill="both", expand=True, padx=(8, 0))

        for idx, (col, desc, hint) in enumerate(FEATURES):
            parent = left_card if idx < 4 else right_card
            self._add_feature_row(parent, col, desc, hint)

        # Action bar
        actions = tk.Frame(main, bg="#f4f6f9", pady=14)
        actions.pack(fill="x")

        ttk.Button(
            actions,
            text="Load Sample Pulsar (1)",
            style="Secondary.TButton",
            command=lambda: self._fill_sample(SAMPLE_PULSAR),
        ).pack(side="left", padx=(0, 6))

        ttk.Button(
            actions,
            text="Load Sample Non-Pulsar (0)",
            style="Secondary.TButton",
            command=lambda: self._fill_sample(SAMPLE_NOISE),
        ).pack(side="left", padx=(0, 6))

        ttk.Button(
            actions,
            text="Clear",
            style="Secondary.TButton",
            command=self._clear_inputs,
        ).pack(side="left")

        ttk.Button(
            actions,
            text="Predict Class",
            style="Primary.TButton",
            command=self.predict,
        ).pack(side="right")

        # Result card
        self.result_card = tk.Frame(
            main, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1, padx=18, pady=14
        )
        self.result_card.pack(fill="x")

        self.result_title = tk.Label(
            self.result_card,
            text="Prediction Result: Ready",
            font=("Segoe UI", 12, "bold"),
            fg="#334155",
            bg="#ffffff",
        )
        self.result_title.pack(anchor="w")

        self.result_detail = tk.Label(
            self.result_card,
            text="Enter all 8 numeric feature values (or load a sample) and click Predict Class.",
            font=("Segoe UI", 10),
            fg="#64748b",
            bg="#ffffff",
        )
        self.result_detail.pack(anchor="w", pady=(4, 0))

    def _make_card(self, parent: tk.Widget, title: str) -> tk.Frame:
        card = tk.Frame(
            parent, bg="#ffffff", highlightbackground="#d1d9e6", highlightthickness=1, padx=14, pady=12
        )
        tk.Label(
            card,
            text=title,
            font=("Segoe UI", 10, "bold"),
            fg="#1f4e79",
            bg="#ffffff",
        ).pack(anchor="w", pady=(0, 8))
        return card

    def _add_feature_row(self, parent: tk.Widget, col: str, desc: str, hint: str) -> None:
        row = tk.Frame(parent, bg="#ffffff", pady=4)
        row.pack(fill="x")

        lbl_frame = tk.Frame(row, bg="#ffffff")
        lbl_frame.pack(side="left", fill="x", expand=True, padx=(0, 10))

        tk.Label(
            lbl_frame, text=desc, font=("Segoe UI", 9, "bold"), fg="#1e293b", bg="#ffffff"
        ).pack(anchor="w")
        tk.Label(
            lbl_frame, text=f"{col} ({hint})", font=("Segoe UI", 8), fg="#64748b", bg="#ffffff"
        ).pack(anchor="w")

        entry = tk.Entry(
            row,
            width=14,
            font=("Consolas", 10),
            bg="#f8fafc",
            fg="#0f172a",
            relief="solid",
            bd=1,
            justify="right",
        )
        entry.pack(side="right", ipady=3)
        self.entries[col] = entry

    def _fill_sample(self, sample: dict[str, str]) -> None:
        for col, val in sample.items():
            entry = self.entries[col]
            entry.delete(0, tk.END)
            entry.insert(0, val)
        self.predict()

    def _clear_inputs(self) -> None:
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        self._set_result_style("#ffffff", "#cbd5e1", "#334155", "#64748b",
                               "Prediction Result: Ready",
                               "Enter all 8 numeric feature values (or load a sample) and click Predict Class.")

    def _set_result_style(self, bg: str, border: str, title_fg: str, detail_fg: str,
                          title: str, detail: str) -> None:
        self.result_card.configure(bg=bg, highlightbackground=border)
        self.result_title.configure(bg=bg, fg=title_fg, text=title)
        self.result_detail.configure(bg=bg, fg=detail_fg, text=detail)

    def predict(self) -> None:
        values = {}
        for col, desc, _ in FEATURES:
            raw = self.entries[col].get().strip()
            if not raw:
                messagebox.showwarning("Missing Value", f"Please enter a numeric value for '{desc}' ({col}).")
                self.entries[col].focus_set()
                return
            try:
                num = float(raw)
                if not math.isfinite(num):
                    raise ValueError
            except ValueError:
                messagebox.showerror("Invalid Input", f"'{raw}' is not a valid number for '{desc}'.")
                self.entries[col].focus_set()
                return
            values[col] = num

        input_df = pd.DataFrame([values])
        pred = int(self.model.predict(input_df)[0])
        probs = self.model.predict_proba(input_df)[0]
        p_noise, p_pulsar = probs[0] * 100.0, probs[1] * 100.0

        if pred == 1:
            self._set_result_style(
                bg="#fff7ed",
                border="#e07a38",
                title_fg="#9a3412",
                detail_fg="#7c2d12",
                title="Predicted Class: Pulsar Star (Class 1)",
                detail=f"Confidence — Pulsar: {p_pulsar:.1f}%   |   Non-Pulsar (Noise): {p_noise:.1f}%",
            )
        else:
            self._set_result_style(
                bg="#eff6ff",
                border="#3b82c4",
                title_fg="#1e3a8a",
                detail_fg="#1e40af",
                title="Predicted Class: Non-Pulsar / RFI Noise (Class 0)",
                detail=f"Confidence — Non-Pulsar (Noise): {p_noise:.1f}%   |   Pulsar: {p_pulsar:.1f}%",
            )


def main() -> None:
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    PulsarClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
