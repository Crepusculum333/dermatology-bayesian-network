import threading
import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd

from models.parameters import load_training_data
from models.naive_bayes import train_naive_network
from models.extended_bayes import train_extended_network

from inference.enumeration import enumeration_inference
from inference.variable_elimination import variable_elimination

from utils.preprocessing import FEATURES, TARGET

from evaluation.results import ALL_FILES, RESULTS_DIR, load_dataframe


# MODEL CACHE
class ModelCache:
    def __init__(self):
        self._models = {}
        self._training_data = None

    def training_data(self):
        if self._training_data is None:
            self._training_data = load_training_data()
        return self._training_data

    def get(self, name):
        if name not in self._models:
            data = self.training_data()
            if name == "Naive Bayes":
                self._models[name] = train_naive_network(data)
            elif name == "Extended Bayes":
                self._models[name] = train_extended_network(data)
            else:
                raise ValueError(f"Unknown network: {name}")
        return self._models[name]


# INFERENCE DISPATCH
def run_inference(model, algorithm, evidence):
    if algorithm == "Enumeration":
        return enumeration_inference(model=model, query=TARGET, evidence=evidence)
    elif algorithm == "Variable Elimination":
        return variable_elimination(model=model, query=TARGET, evidence=evidence)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")


# GUI
class BayesianDiagnosisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Bayesian Disease Diagnosis — ITCS440")
        self.root.geometry("900x720")

        self.cache = ModelCache()

        self._build_controls()
        self._build_evidence_inputs()
        self._build_results_panel()
        self._build_evaluation_panel()

    def _build_controls(self):
        frame = ttk.LabelFrame(self.root, text="1. Network & Algorithm")
        frame.pack(fill="x", padx=10, pady=6)

        ttk.Label(frame, text="Network:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        self.network_var = tk.StringVar(value="Naive Bayes")
        ttk.Combobox(
            frame, textvariable=self.network_var,
            values=["Naive Bayes", "Extended Bayes"],
            state="readonly", width=18
        ).grid(row=0, column=1, sticky="w", padx=6)

        ttk.Label(frame, text="Algorithm:").grid(row=0, column=2, sticky="w", padx=6)
        self.algorithm_var = tk.StringVar(value="Variable Elimination")
        ttk.Combobox(
            frame, textvariable=self.algorithm_var,
            values=["Enumeration", "Variable Elimination"],
            state="readonly", width=22
        ).grid(row=0, column=3, sticky="w", padx=6)

    def _build_evidence_inputs(self):
        frame = ttk.LabelFrame(self.root, text="2. Evidence (unknown = ?)")
        frame.pack(fill="x", padx=10, pady=6)

        self.evidence_vars = {}

        for i, feature in enumerate(FEATURES):
            row, col = divmod(i, 3)

            ttk.Label(frame, text=f"{feature}:").grid(
                row=row, column=col * 2, sticky="e", padx=(8, 2), pady=3
            )

            var = tk.StringVar(value="?")
            ttk.Combobox(
                frame, textvariable=var,
                values=["?", "0", "1"],
                state="readonly", width=4
            ).grid(row=row, column=col * 2 + 1, sticky="w", padx=(0, 8), pady=3)

            self.evidence_vars[feature] = var

        ttk.Button(
            frame, text="Clear Evidence",
            command=self._clear_evidence
        ).grid(row=4, column=0, columnspan=2, pady=6, padx=8, sticky="w")

    def _clear_evidence(self):
        for var in self.evidence_vars.values():
            var.set("?")

    def _build_results_panel(self):
        frame = ttk.LabelFrame(self.root, text="3. Posterior Distribution")
        frame.pack(fill="x", padx=10, pady=6)

        ttk.Button(
            frame, text="Run Inference",
            command=self._on_run_inference
        ).pack(side="left", padx=8, pady=8)

        self.result_text = tk.Text(
            frame, height=7, width=80, state="disabled",
            font=("Courier", 10)
        )
        self.result_text.pack(side="left", fill="x", expand=True, padx=8, pady=8)

    def _set_result_text(self, content):
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, content)
        self.result_text.configure(state="disabled")

    def _on_run_inference(self):
        evidence = {}
        for feature, var in self.evidence_vars.items():
            value = var.get()
            if value in ("0", "1"):
                evidence[feature] = int(value)

        network = self.network_var.get()
        algorithm = self.algorithm_var.get()

        self._set_result_text("Running inference...")

        threading.Thread(
            target=self._run_inference_worker,
            args=(network, algorithm, evidence),
            daemon=True
        ).start()

    def _run_inference_worker(self, network, algorithm, evidence):
        try:
            model = self.cache.get(network)
            posterior = run_inference(model, algorithm, evidence)

            lines = [
                f"Network:   {network}",
                f"Algorithm: {algorithm}",
                f"Evidence:  {evidence if evidence else '(none)'}",
                "",
                f"P(psoriasis = 0 | evidence) = {posterior[0]:.6f}",
                f"P(psoriasis = 1 | evidence) = {posterior[1]:.6f}",
            ]
            self.root.after(0, self._set_result_text, "\n".join(lines))

        except Exception as exc:
            self.root.after(
                0,
                lambda: messagebox.showerror("Inference error", str(exc))
            )

    def _build_evaluation_panel(self):
        frame = ttk.LabelFrame(self.root, text="4. Saved Evaluation Results")
        frame.pack(fill="both", expand=True, padx=10, pady=6)

        ttk.Button(
            frame, text="Load Latest Results",
            command=self._load_results
        ).pack(anchor="w", padx=8, pady=6)

        self.tree = ttk.Treeview(frame, show="headings", height=12)
        self.tree.pack(fill="both", expand=True, padx=8, pady=6)

        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")

        default_label = next(iter(ALL_FILES))
        self.result_table_selector = tk.StringVar(value=default_label)
        ttk.Combobox(
            frame, textvariable=self.result_table_selector,
            values=list(ALL_FILES.keys()),
            state="readonly", width=40
        ).pack(anchor="w", padx=8, pady=4)

    def _load_results(self):
        label = self.result_table_selector.get()
        filename = ALL_FILES[label]

        try:
            df = load_dataframe(filename)
        except FileNotFoundError:
            messagebox.showinfo(
                "No results",
                f"File not found: {RESULTS_DIR / filename}\n\n"
                "Run the evaluation scripts first."
            )
            return

        def fmt(v):
            if isinstance(v, float):
                if abs(v) < 1e-10:
                    return "0"
                if abs(v) < 1e-3:
                    return f"{v:.4g}"
                return f"{v:.4f}"
            return str(v)

        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = list(df.columns)

        for col in df.columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=140, anchor="w")

        for _, row in df.iterrows():
            self.tree.insert("", "end", values=[fmt(v) for v in row.values])


# ENTRY POINT

def launch():
    root = tk.Tk()
    BayesianDiagnosisApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch()