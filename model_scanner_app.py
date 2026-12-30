#!/usr/bin/env python3
"""
Desktop Application - Local Model Scanner
Grouped models, headers, wheel scrolling, and rich detail cards.
"""

import customtkinter as ctk
from pathlib import Path
import json
import os
import subprocess
import sys
import threading
import time
from typing import Dict, List, Any, Callable
import tkinter as tk
import model_scanner as scanner
import hf_enrich

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class ScrollArea(ctk.CTkFrame):
    """Canvas + inner-frame scroll area.

    Wheel and click handling is done globally in ModelScannerApp via
    winfo_containing() hit-testing, because customtkinter widgets swallow
    bind() and real clicks land on internal canvases (e.g. inside
    CTkLabel), not on the CTkFrame/CTkLabel I would otherwise bind to.
    """

    def __init__(self, parent, width: int = 250, **kwargs):
        super().__init__(parent, fg_color="#242424", **kwargs)
        # Explicit initial width: a canvas otherwise requests space for its
        # window item and every ScrollArea demands ~394px, starving the
        # flexible center column at smaller window sizes.
        self._canvas = tk.Canvas(self, highlightthickness=0, bd=0, background="#242424",
                                 width=width, height=200)
        self._scrollbar = ctk.CTkScrollbar(self, orientation="vertical",
                                           command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=self._scrollbar.set)
        self._canvas.pack(side="left", fill="both", expand=True)
        self._scrollbar.pack(side="right", fill="y")
        self.inner = ctk.CTkFrame(self._canvas, fg_color="transparent")
        self._window = self._canvas.create_window((0, 0), window=self.inner, anchor="nw")
        # Window width follows the canvas viewport only. (Setting it from
        # the inner frame's requested width shrank/clipped the content.)
        tk.Widget.bind(self._canvas, "<Configure>", self._on_canvas_configure)
        tk.Widget.bind(self.inner, "<Configure>", self._on_inner_configure)

    def _on_inner_configure(self, event):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self._canvas.itemconfigure(self._window, width=event.width)

    def add(self, widget):
        widget.pack(fill="x", pady=4, padx=8)
        return widget

    def clear(self):
        for child in self.inner.winfo_children():
            child.destroy()
        self._canvas.yview_moveto(0)

    def contains(self, widget) -> bool:
        """True if widget is the canvas or a descendant of the inner frame."""
        current = widget
        while current:
            if current is self.inner or current is self._canvas:
                return True
            try:
                parent = current.nametowidget(current.winfo_parent())
            except tk.TclError:
                return False
            if parent is current:  # top-level window: stop, don't loop forever
                return False
            current = parent
        return False


class ModelScannerApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Local Model Scanner")
        self.geometry("1450x850")
        self.minsize(1200, 700)

        self.default_path = Path("/Users/prashant/work/models")
        self.current_models: List[Dict] = []
        self.filtered_models: List[Dict] = []
        self.selected_model = None
        self._scanning = False
        # Resizable panel state.
        self._sidebar_width = 270
        self._details_width = 430
        self._sidebar_collapsed = False
        self._details_collapsed = False
        self._drag: Dict[str, Any] = {}

        self._setup_ui()
        # Global hit-tested handlers: real clicks land on internal canvases
        # (inside CTkLabel), so per-widget bindings never fire. Walk up from
        # the widget under the pointer to find a marked row/category.
        tk.Widget.bind_all(self, "<Button-1>", self._on_global_click)
        tk.Widget.bind_all(self, "<MouseWheel>", self._on_global_wheel)
        tk.Widget.bind_all(self, "<Button-4>", lambda e: self._on_global_wheel(e, delta=1))
        tk.Widget.bind_all(self, "<Button-5>", lambda e: self._on_global_wheel(e, delta=-1))
        self._scan_models()

    # ------------------------------------------------------------ UI ----
    def _setup_ui(self):
        self.status_var = ctk.StringVar(value="Ready")
        status = ctk.CTkLabel(self, textvariable=self.status_var, anchor="w", text_color="gray70")
        status.pack(side="bottom", fill="x", padx=18, pady=(0, 8))

        header = ctk.CTkFrame(self, height=70, corner_radius=0, fg_color="#1f1f1f")
        header.pack(fill="x")
        ctk.CTkLabel(header, text="Local Model Scanner",
                     font=ctk.CTkFont(size=26, weight="bold")).pack(side="left", padx=30, pady=15)
        ctk.CTkLabel(header, text="Browse, filter, and inspect your local AI models",
                     font=ctk.CTkFont(size=14), text_color="gray60").pack(side="left", padx=10, pady=15)
        controls = ctk.CTkFrame(header, fg_color="transparent")
        controls.pack(side="right", padx=25)
        ctk.CTkButton(controls, text="Change Folder", width=130, command=self._choose_folder).pack(side="left", padx=4)
        ctk.CTkButton(controls, text="Rescan", width=100, fg_color="#27ae60", command=self._scan_models).pack(side="left", padx=4)
        ctk.CTkButton(controls, text="Export JSON", width=110, command=self._export_json).pack(side="left", padx=4)

        container = ctk.CTkFrame(self)
        container.pack(fill="both", expand=True, padx=15, pady=15)
        # Columns: sidebar, handle, center, handle, details. Only the
        # center grows; side panels keep their (user-dragged) widths.
        container.grid_columnconfigure(0, weight=0, minsize=self._sidebar_width)
        container.grid_columnconfigure(1, weight=0, minsize=6)
        container.grid_columnconfigure(2, weight=1)
        container.grid_columnconfigure(3, weight=0, minsize=6)
        container.grid_columnconfigure(4, weight=0, minsize=self._details_width)
        container.grid_rowconfigure(0, weight=1)
        self._container = container

        self._create_sidebar(container)
        self._sidebar_handle = self._make_handle(container, 1, "sidebar")
        self._create_model_list(container)
        self._details_handle = self._make_handle(container, 3, "details")
        self._create_details_panel(container)

    # ------------------------------------------------------- panel drag ----
    def _make_handle(self, parent, column: int, side: str) -> ctk.CTkFrame:
        handle = ctk.CTkFrame(parent, width=8, fg_color="#141414", cursor="sb_h_double_arrow")
        handle.grid(row=0, column=column, sticky="ns")
        tk.Widget.bind(handle, "<ButtonPress-1>", lambda e: self._drag_start(side, handle, e))
        tk.Widget.bind(handle, "<B1-Motion>", lambda e: self._drag_move(side, e))
        tk.Widget.bind(handle, "<ButtonRelease-1>", lambda e: self._drag_end(side, handle))
        return handle

    def _drag_start(self, side: str, handle, event):
        current = self._sidebar_width if side == "sidebar" else self._details_width
        self._drag[side] = {"start_x": event.x_root, "start_width": current}
        # Grab the pointer so B1-Motion keeps coming to the handle even
        # when the pointer moves over the adjacent panels.
        handle.grab_set()

    def _sync_panel_width(self, side: str):
        """Keep the ScrollArea canvas width in step with the panel width.
        grid minsize alone can only grow a column; shrinking also needs
        the canvas to stop requesting its initial width."""
        if side == "sidebar":
            self.category_frame._canvas.configure(width=max(120, self._sidebar_width - 40))
        else:
            self.details_area._canvas.configure(width=max(180, self._details_width - 46))

    def _drag_move(self, side: str, event):
        state = self._drag.get(side)
        if not state:
            return
        delta = event.x_root - state["start_x"]
        if side == "sidebar":
            self._sidebar_width = max(180, min(560, state["start_width"] + delta))
            self._container.grid_columnconfigure(0, minsize=self._sidebar_width)
        else:
            # Dragging the left edge of the details panel: moving left widens it.
            self._details_width = max(320, min(780, state["start_width"] - delta))
            self._container.grid_columnconfigure(4, minsize=self._details_width)
        self._sync_panel_width(side)

    def _drag_end(self, side: str, handle):
        try:
            handle.grab_release()
        except tk.TclError:
            pass
        # Too narrow to be useful: collapse into a rail with a toggle
        # button, and reset to a sane width for when it is reopened.
        if side == "sidebar" and self._sidebar_width < 210:
            self._sidebar_width = 270
            self._toggle_panel("sidebar")
        elif side == "details" and self._details_width < 350:
            self._details_width = 430
            self._toggle_panel("details")

    def _make_rail(self, parent, column: int, side: str):
        """Slim strip shown in place of a collapsed panel, with a VS Code
        style layout icon (window outline with the panel side highlighted)."""
        rail = ctk.CTkFrame(parent, width=40, corner_radius=8, fg_color="#1f1f1f")
        rail.grid(row=0, column=column, sticky="ns")
        canvas = tk.Canvas(rail, width=28, height=28, highlightthickness=0, bd=0,
                           background="#1f1f1f", cursor="hand2")
        canvas.pack(pady=10)
        # Window outline.
        canvas.create_rectangle(2, 2, 25, 25, outline="#9aa0a6", width=2)
        # Highlighted panel segment on the collapsed side.
        if side == "sidebar":
            canvas.create_rectangle(2, 2, 11, 25, fill="#6b7280", outline="#6b7280")
        else:
            canvas.create_rectangle(16, 2, 25, 25, fill="#6b7280", outline="#6b7280")
        tk.Widget.bind(canvas, "<Button-1>", lambda e: self._toggle_panel(side))
        tk.Widget.bind(canvas, "<Enter>", lambda e: canvas.configure(background="#2b2b2b"))
        tk.Widget.bind(canvas, "<Leave>", lambda e: canvas.configure(background="#1f1f1f"))
        return rail

    def _toggle_panel(self, side: str):
        if side == "sidebar":
            self._sidebar_collapsed = not self._sidebar_collapsed
            if self._sidebar_collapsed:
                self.sidebar_frame.grid_remove()
                self._sidebar_handle.grid_remove()
                self._sidebar_rail = self._make_rail(self._container, 0, "sidebar")
                self._container.grid_columnconfigure(0, minsize=38)
            else:
                self.sidebar_frame.grid()
                self._sidebar_handle.grid()
                self._sidebar_rail.grid_remove()
                self._container.grid_columnconfigure(0, minsize=self._sidebar_width)
                self._sync_panel_width("sidebar")
        else:
            self._details_collapsed = not self._details_collapsed
            if self._details_collapsed:
                self.detail_panel.grid_remove()
                self._details_handle.grid_remove()
                self._details_rail = self._make_rail(self._container, 4, "details")
                self._container.grid_columnconfigure(4, minsize=38)
            else:
                self.detail_panel.grid()
                self._details_handle.grid()
                self._details_rail.grid_remove()
                self._container.grid_columnconfigure(4, minsize=self._details_width)
                self._sync_panel_width("details")

    def _create_sidebar(self, parent):
        self.sidebar_frame = ctk.CTkFrame(parent, corner_radius=12)
        self.sidebar_frame.grid(row=0, column=0, padx=(0, 4), sticky="nsew")
        sidebar = self.sidebar_frame
        header_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        header_row.pack(fill="x", padx=16, pady=(14, 0))
        ctk.CTkLabel(header_row, text="Library", font=ctk.CTkFont(size=15, weight="bold")).pack(side="left")
        ctk.CTkButton(header_row, text="«", width=28, height=26, fg_color="transparent",
                      border_color="gray30", command=lambda: self._toggle_panel("sidebar")).pack(side="right")
        ctk.CTkLabel(sidebar, text="Statistics", font=ctk.CTkFont(size=18, weight="bold")).pack(pady=(15, 10), padx=20, anchor="w")
        self.stats_text = ctk.CTkTextbox(sidebar, height=150)
        self.stats_text.pack(padx=20, pady=10, fill="x")
        ctk.CTkLabel(sidebar, text="Categories", font=ctk.CTkFont(size=18, weight="bold")).pack(pady=(20, 10), padx=20, anchor="w")
        self.category_frame = ScrollArea(sidebar, width=230)
        self.category_frame.pack(fill="both", expand=True, padx=12, pady=(0, 20))

    def _create_model_list(self, parent):
        list_frame = ctk.CTkFrame(parent, corner_radius=12)
        list_frame.grid(row=0, column=2, padx=4, sticky="nsew")

        title_row = ctk.CTkFrame(list_frame, fg_color="transparent")
        title_row.pack(fill="x", padx=20, pady=(18, 8))
        ctk.CTkLabel(title_row, text="Models", font=ctk.CTkFont(size=20, weight="bold")).pack(side="left")
        self.list_count_label = ctk.CTkLabel(title_row, text="", text_color="gray60")
        self.list_count_label.pack(side="left", padx=12)

        filter_frame = ctk.CTkFrame(list_frame, fg_color="transparent")
        filter_frame.pack(fill="x", padx=20, pady=(0, 12))
        self.search_var = ctk.StringVar()
        self.search_entry = ctk.CTkEntry(filter_frame, textvariable=self.search_var,
                                         placeholder_text="Search by name or type...", width=240)
        self.search_entry.pack(side="left", padx=(0, 10))
        # Trace the variable itself: fires on typing, backspace, and
        # programmatic changes alike (KeyRelease on the CTkEntry frame
        # never fires because keystrokes go to its internal tk.Entry).
        self.search_var.trace_add("write", lambda *_: self._apply_filters())
        ctk.CTkButton(filter_frame, text="Clear", width=70,
                      command=self._clear_filters).pack(side="left", padx=(0, 15))
        self.type_var = ctk.StringVar(value="All Types")
        self.type_menu = ctk.CTkOptionMenu(filter_frame, variable=self.type_var, values=["All Types"],
                                           width=180, command=lambda _: self._apply_filters())
        self.type_menu.pack(side="left")

        # Header row, aligned with the model rows below.
        header = ctk.CTkFrame(list_frame, fg_color="#2b2b2b", height=34, corner_radius=6)
        header.pack(fill="x", padx=15, pady=(0, 6))
        header.grid_columnconfigure(1, weight=1)
        header.pack_propagate(False)
        ctk.CTkLabel(header, text="Type", width=170, anchor="w",
                     font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, padx=16, pady=8, sticky="w")
        ctk.CTkLabel(header, text="Model", anchor="w",
                     font=ctk.CTkFont(weight="bold")).grid(row=0, column=1, padx=8, pady=8, sticky="w")
        ctk.CTkLabel(header, text="Size", width=90, anchor="e",
                     font=ctk.CTkFont(weight="bold")).grid(row=0, column=2, padx=12, pady=8, sticky="e")

        self.list_area = ScrollArea(list_frame, width=400)
        self.list_area.pack(fill="both", expand=True, padx=15, pady=(0, 12))

    def _create_details_panel(self, parent):
        self.detail_panel = ctk.CTkFrame(parent, corner_radius=12)
        self.detail_panel.grid(row=0, column=4, sticky="nsew", padx=(4, 0))
        header_row = ctk.CTkFrame(self.detail_panel, fg_color="transparent")
        header_row.pack(fill="x", padx=20, pady=(14, 0))
        ctk.CTkLabel(header_row, text="Model Information",
                     font=ctk.CTkFont(size=18, weight="bold")).pack(side="left")
        ctk.CTkButton(header_row, text="»", width=28, height=26, fg_color="transparent",
                      border_color="gray30", command=lambda: self._toggle_panel("details")).pack(side="right")
        self.details_area = ScrollArea(self.detail_panel, width=410)
        self.details_area.pack(fill="both", expand=True, padx=15, pady=(0, 20))
        self._show_placeholder()

    def _show_placeholder(self):
        self.details_area.clear()
        card = ctk.CTkFrame(self.details_area.inner, fg_color="#2a2a2a", corner_radius=10)
        self.details_area.add(card)
        ctk.CTkLabel(card, text="Select a model to see its details.",
                     text_color="gray60").pack(padx=20, pady=24)

    # --------------------------------------------------------- scanning ----
    def _scan_models(self):
        if self._scanning:
            return
        self._scanning = True
        self.set_status(f"Scanning {self.default_path}...")
        threading.Thread(target=self._run_scan, daemon=True).start()

    def _run_scan(self):
        started = time.perf_counter()

        def progress(index: int, total: int, name: str):
            self.after(0, lambda: self.status_var.set(f"Reading {index}/{total}: {name[:48]}"))

        try:
            models = scanner.scan_directory(self.default_path, progress=progress)
            self.after(0, self._finish_scan, models, None, time.perf_counter() - started)
        except Exception as exc:  # keep the window usable on scan errors
            self.after(0, self._finish_scan, [], str(exc), time.perf_counter() - started)

    def _finish_scan(self, models, error, elapsed):
        self._scanning = False
        if error:
            self.set_status(f"Error: {error[:80]}")
            return
        self.current_models = models
        self._update_type_filter()
        self._update_sidebar(models)
        self._apply_filters()
        self.set_status(f"Found {len(models)} models in {elapsed:.2f}s")
        self._enrich_unknown_categories()

    def _enrich_unknown_categories(self):
        """Ask Hugging Face only for models the local classifier could not
        place (category Unknown/Model). Never overrides a structural or
        config-based decision; pipeline_tag is a tiebreaker, not evidence."""
        targets = []
        for model in self.current_models:
            if model.get("category") in ("Unknown", "Model"):
                repo = hf_enrich.derive_hf_repo(model)
                if repo:
                    targets.append((model, repo))
        if not targets:
            return
        self.set_status(f"Checking Hugging Face for {len(targets)} unclassified model(s)...")

        def worker():
            changed = False
            for model, repo in targets:
                info, error = hf_enrich.get_hf_info(repo)
                if error or not info:
                    continue
                category = hf_enrich.pipeline_category(info.get("pipeline_tag"))
                if category and category != model.get("category"):
                    model["category"] = category
                    model["category_source"] = "Hugging Face pipeline_tag"
                    changed = True
            if changed:
                self.after(0, self._refresh_after_enrichment)

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_after_enrichment(self):
        self._update_type_filter()
        self._update_sidebar(self.current_models)
        self._apply_filters()
        self.set_status(f"Found {len(self.current_models)} models (Hugging Face enrichment applied)")

    def _update_type_filter(self):
        categories = ["All Types"] + sorted({m.get("category", "Model") for m in self.current_models})
        self.type_menu.configure(values=categories)
        self.type_var.set("All Types")

    def _update_sidebar(self, models):
        self.stats_text.delete("0.0", "end")
        from collections import Counter
        type_count = Counter(m.get("category", "Other") for m in models)
        total_size = sum(m.get("size", 0) for m in models)
        text = f"Total Models: {len(models)}\n"
        text += f"Total Size: {scanner.human_readable_size(total_size)}\n\nCategories:\n"
        for name, count in type_count.most_common(12):
            text += f"• {name}: {count}\n"
        self.stats_text.insert("0.0", text)

        self.category_frame.clear()
        for category, count in type_count.most_common(12):
            frame = ctk.CTkFrame(self.category_frame.inner, height=32, fg_color="#2a2a2a", cursor="hand2")
            self.category_frame.add(frame)
            ctk.CTkLabel(frame, text=category[:28], anchor="w", text_color="lightblue").pack(side="left", padx=12, pady=6)
            ctk.CTkLabel(frame, text=str(count), text_color="#f39c12",
                         font=ctk.CTkFont(weight="bold")).pack(side="right", padx=12)
            frame._category = category  # marker for the global click handler

    # ----------------------------------------------------------- list ----
    def _clear_filters(self):
        self.search_var.set("")
        self.type_var.set("All Types")
        # Setting the variable programmatically does not fire the
        # OptionMenu command, so refresh explicitly.
        self._apply_filters()

    def _apply_filters(self):
        terms = self.search_var.get().lower().split()
        selected_type = self.type_var.get()
        self.filtered_models = []
        for model in self.current_models:
            if selected_type != "All Types" and model.get("category") != selected_type:
                continue
            details = model.get("details", {}) if isinstance(model.get("details"), dict) else {}
            # Search only the file itself: name, category, path, and
            # structure-derived architecture/quantization. Config-derived
            # labels (model_type, architectures, type) are excluded, so an
            # uploader's config claim cannot surface unrelated models.
            haystack = " ".join(str(part) for part in (
                model.get("name", ""), model.get("category", ""),
                model.get("path", ""), details.get("architecture", ""),
                details.get("quantization", ""),
            )).lower()
            # Every whitespace-separated term must match (AND search).
            if terms and not all(term in haystack for term in terms):
                continue
            self.filtered_models.append(model)
        self._render_model_list()

    def _render_model_list(self):
        self.list_area.clear()
        visible = self.filtered_models
        self.list_count_label.configure(text=f"{len(visible)} shown")
        if not visible:
            query = self.search_var.get().strip()
            message = f"No models match \"{query}\"." if query else "No models match the selected filter."
            empty = ctk.CTkLabel(self.list_area.inner, text=message, text_color="gray60")
            self.list_area.add(empty)
            return
        for model in visible:
            self._create_model_row(model)

    def _create_model_row(self, model):
        row = ctk.CTkFrame(self.list_area.inner, height=52, corner_radius=8, fg_color="#252525")
        self.list_area.add(row)
        row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(row, text=model.get("category", "Model"), width=170, anchor="w",
                     text_color="#4fc3f7").grid(row=0, column=0, padx=16, pady=8, sticky="w")
        name = model.get("name", "")
        if model.get("shard_count"):
            name = f"{name}  ({model['shard_count']} files)"
        ctk.CTkLabel(row, text=name, anchor="w", font=ctk.CTkFont(size=13)).grid(
            row=0, column=1, padx=8, pady=8, sticky="w")
        ctk.CTkLabel(row, text=model.get("size_hr", ""), width=90, anchor="e",
                     text_color="#81c784").grid(row=0, column=2, padx=12, pady=8, sticky="e")
        row._model = model  # marker for the global click handler

    # -------------------------------------------------------- details ----
    def _show_model_details(self, model):
        self.selected_model = model
        self.details_area.clear()
        details = model.get("details", {}) if isinstance(model.get("details"), dict) else {}

        overview = {
            "Name": model.get("name"),
            "Category": model.get("category"),
            "Type": model.get("type"),
            "Total size": model.get("size_hr"),
        }
        if details.get("format"):
            overview["Format"] = details["format"]
        if model.get("shard_count"):
            overview["Files"] = f"{model['shard_count']} shards"
        if model.get("category_source"):
            overview["Classified by"] = model["category_source"]
        overview["Location"] = model.get("parent_dir", "")
        overview["Modified"] = model.get("modified", "")
        overview_card = self._add_card("Overview", overview)
        if overview_card is not None:
            ctk.CTkButton(overview_card, text="Open Folder",
                          command=self._open_model_folder).pack(fill="x", padx=18, pady=(10, 14))

        provenance = self._provenance(details, model)
        if provenance:
            self._add_card("Provenance", provenance)

        architecture = self._architecture(details)
        if architecture:
            self._add_card("Architecture", architecture)

        quantization = self._quantization(details)
        if quantization:
            self._add_card("Quantization", quantization)

        if details.get("error"):
            self._add_card("Read Error", {"Error": details["error"]})
        if model.get("configs"):
            self._add_card("Associated Files", {"Configs": ", ".join(model["configs"])})

        if model.get("shards"):
            self._add_files_card(model["shards"])

        if isinstance(details.get("key_metadata"), dict) and details["key_metadata"]:
            raw = {k: str(v) for k, v in list(details["key_metadata"].items())[:20]}
            self._add_card("Raw Metadata", raw, show_all=False)

        # Paths are already listed in the Files card for shards; for
        # single files show one wrapped path.
        if not model.get("shards"):
            self._add_card("Paths", {"Primary": model.get("path", "")})
        self._start_online_enrichment(model)

    def _provenance(self, details: Dict[str, Any], model: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if details.get("quantized_by"):
            out["Quantized by"] = details["quantized_by"]
        if details.get("repo_url"):
            out["Repository"] = details["repo_url"]
        elif details.get("hf_url"):
            out["Repository"] = details["hf_url"]
        elif details.get("source"):
            out["Source"] = details["source"]
        if details.get("license"):
            out["License"] = details["license"]
        if details.get("tags"):
            out["Tags"] = ", ".join(str(t) for t in details["tags"])
        if details.get("languages"):
            out["Languages"] = ", ".join(str(t) for t in details["languages"])
        if details.get("basename"):
            out["Base model"] = details["basename"]
        if details.get("finetune"):
            out["Fine-tune"] = details["finetune"]
        if details.get("general_type"):
            out["Role"] = details["general_type"]
        return out

    def _architecture(self, details: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if details.get("architecture") and details["architecture"] != "Unknown":
            out["Architecture"] = details["architecture"]
        if details.get("architectures"):
            out["Classes"] = details["architectures"]
        if details.get("model_type"):
            out["Model type"] = details["model_type"]
        if details.get("context_length") not in (None, "N/A"):
            out["Context window"] = scanner.format_context(details["context_length"]) or str(details["context_length"])
        if details.get("block_count"):
            out["Layers"] = details["block_count"]
        if details.get("hidden_size"):
            out["Hidden size"] = details["hidden_size"]
        if details.get("embedding_length"):
            out["Embedding length"] = details["embedding_length"]
        if details.get("feed_forward_length"):
            out["Feed-forward length"] = details["feed_forward_length"]
        if details.get("num_attention_heads"):
            out["Attention heads"] = details["num_attention_heads"]
        if details.get("attention_head_count"):
            out["Attention heads"] = details["attention_head_count"]
        if details.get("num_key_value_heads"):
            out["KV heads"] = details["num_key_value_heads"]
        if details.get("attention_head_count_kv"):
            out["KV heads"] = details["attention_head_count_kv"]
        if details.get("expert_count"):
            used = details.get("expert_used_count")
            out["Experts"] = f"{details['expert_count']} total" + (f", {used} active" if used else "")
        if details.get("vocab_size"):
            out["Vocabulary"] = f"{details['vocab_size']:,}"
        if details.get("parameters"):
            out["Parameters"] = details["parameters"]
        if details.get("tensor_count"):
            out["Tensors"] = details["tensor_count"]
        if details.get("rope_freq_base"):
            out["RoPE base"] = details["rope_freq_base"]
        if details.get("vision_block_count"):
            out["Vision layers"] = details["vision_block_count"]
        if details.get("vision_image_size"):
            out["Vision input size"] = details["vision_image_size"]
        if details.get("projection_dim"):
            out["Projection dimension"] = details["projection_dim"]
        if details.get("dtype") or details.get("torch_dtype"):
            out["Data type"] = details.get("dtype") or details.get("torch_dtype")
        if details.get("dtypes"):
            out["Data types"] = details["dtypes"]
        if details.get("lora_rank"):
            out["LoRA rank"] = details["lora_rank"]
        if details.get("lora_alpha"):
            out["LoRA alpha"] = details["lora_alpha"]
        if details.get("latent_channels"):
            out["Latent channels"] = details["latent_channels"]
        return out

    def _quantization(self, details: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if details.get("quantization") and details["quantization"] != "unknown":
            out["Quantization"] = details["quantization"]
        if details.get("size_label"):
            out["Size label"] = details["size_label"]
        if details.get("total_size"):
            out["Total size (index)"] = details["total_size"]
        return out

    def _start_online_enrichment(self, model: Dict[str, Any]):
        """Fetch Hugging Face metadata in the background (only when a
        source repo is known); insert an Online Information card when done."""
        repo = hf_enrich.derive_hf_repo(model)
        if not repo:
            return
        card = ctk.CTkFrame(self.details_area.inner, fg_color="#2a2a2a", corner_radius=10)
        self.details_area.add(card)
        ctk.CTkLabel(card, text="Online Information (Hugging Face)",
                     font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=18, pady=(14, 6))
        status = ctk.CTkLabel(card, text=f"Fetching {repo} ...", text_color="gray70")
        status.pack(anchor="w", padx=18, pady=(0, 14))

        def worker():
            info, error = hf_enrich.get_hf_info(repo)
            self.after(0, self._show_online_info, model, card, info, error)

        threading.Thread(target=worker, daemon=True).start()

    def _show_online_info(self, model, card, info, error):
        if self.selected_model is not model or not card.winfo_exists():
            return
        for child in card.winfo_children():
            child.destroy()
        ctk.CTkLabel(card, text="Online Information (Hugging Face)",
                     font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=18, pady=(14, 6))
        if error or not info:
            ctk.CTkLabel(card, text=f"Could not fetch online info: {error or 'unknown error'}",
                         text_color="gray70", wraplength=380, justify="left").pack(anchor="w", padx=18, pady=(0, 14))
            return
        data = {
            "Repository": info.get("url", ""),
            "Author": info.get("author", ""),
            "Downloads": f"{info['downloads']:,}" if isinstance(info.get("downloads"), int) else "",
            "Likes": info.get("likes", ""),
            "Created": info.get("created", ""),
            "Last modified": info.get("last_modified", ""),
            "Pipeline": info.get("pipeline_tag", ""),
            "Library": info.get("library_name", ""),
            "License": info.get("license", ""),
            "Tags": ", ".join(info.get("tags", [])[:8]),
            "Description": info.get("description", ""),
        }
        for key, value in data.items():
            if not value:
                continue
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=18, pady=2)
            ctk.CTkLabel(row, text=key + ":", width=110, anchor="w", text_color="gray70").pack(side="left")
            ctk.CTkLabel(row, text=str(value), anchor="w", text_color="white", justify="left",
                         wraplength=self._value_wraplength(key_width=110)).pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(card, text="", height=6).pack()

    def _value_wraplength(self, key_width: int = 130) -> int:
        """Wrap long values inside the actual card width (canvas - card
        padding - key column), so nothing clips at any panel width."""
        canvas_width = self.details_area._canvas.winfo_width()
        return max(120, canvas_width - 36 - key_width - 16)

    def _add_files_card(self, shards: List[Dict[str, Any]]):
        card = ctk.CTkFrame(self.details_area.inner, fg_color="#2a2a2a", corner_radius=10)
        self.details_area.add(card)
        ctk.CTkLabel(card, text=f"Files ({len(shards)})", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=18, pady=(14, 6))
        for shard in shards:
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=18, pady=2)
            ctk.CTkLabel(row, text=shard.get("name", ""), anchor="w",
                         wraplength=self._value_wraplength(key_width=90)).pack(side="left", fill="x", expand=True)
            ctk.CTkLabel(row, text=shard.get("size_hr", ""), text_color="#81c784", width=90, anchor="e").pack(side="right")

    def _add_card(self, title: str, data: Dict[str, Any], show_all: bool = True):
        if not data:
            return
        card = ctk.CTkFrame(self.details_area.inner, fg_color="#2a2a2a", corner_radius=10)
        self.details_area.add(card)
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=18, pady=(14, 6))
        for key, value in data.items():
            if value in (None, "", [], {}):
                continue
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=18, pady=2)
            ctk.CTkLabel(row, text=str(key) + ":", width=130, anchor="w", text_color="gray70").pack(side="left")
            ctk.CTkLabel(row, text=str(value), anchor="w", text_color="white", justify="left",
                         wraplength=self._value_wraplength(key_width=130)).pack(side="left", fill="x", expand=True)
        return card

    # ------------------------------------------- global event handling ----
    def _widget_at_pointer(self, event):
        try:
            return self.winfo_containing(event.x_root, event.y_root)
        except tk.TclError:
            return None

    @staticmethod
    def _walk_up(widget):
        current = widget
        while current:
            yield current
            try:
                parent = current.nametowidget(current.winfo_parent())
            except tk.TclError:
                return
            if parent is current:  # top-level window: stop
                return
            current = parent

    def _on_global_click(self, event):
        target = self._widget_at_pointer(event)
        if target is None:
            return
        for widget in self._walk_up(target):
            if hasattr(widget, "_model"):
                self._show_model_details(widget._model)
                return
            if hasattr(widget, "_category"):
                self._select_category(widget._category)
                return

    def _on_global_wheel(self, event, delta=None):
        target = self._widget_at_pointer(event)
        if target is None:
            return
        for area in (self.list_area, self.details_area, self.category_frame):
            if area.contains(target):
                if delta is None:
                    delta = -1 if (getattr(event, "delta", 0) or 0) > 0 else 1
                area._canvas.yview_scroll(3 * delta, "units")
                return

    # ----------------------------------------------------------- misc ----
    def _open_model_folder(self):
        if not self.selected_model or not self.selected_model.get("path"):
            self.set_status("Select a model first, then use Open Folder.")
            return
        folder = Path(self.selected_model["path"]).parent
        if not folder.is_dir():
            self.set_status(f"Folder not found: {folder}")
            return
        try:
            if sys.platform == "darwin":
                subprocess.run(["open", str(folder)], check=True)
            elif sys.platform.startswith("win"):
                os.startfile(str(folder))  # type: ignore[attr-defined]
            else:
                subprocess.run(["xdg-open", str(folder)], check=True)
            self.set_status(f"Opened folder: {folder}")
        except Exception as exc:
            self.set_status(f"Could not open folder: {exc}")

    def _choose_folder(self):
        from tkinter import filedialog
        folder = filedialog.askdirectory(initialdir=str(self.default_path))
        if folder:
            self.default_path = Path(folder)
            self._scan_models()

    def _export_json(self):
        if not self.current_models:
            return
        from tkinter import filedialog
        file = filedialog.asksaveasfilename(defaultextension=".json", initialfile="models.json")
        if file:
            with open(file, "w", encoding="utf-8") as handle:
                json.dump(self.current_models, handle, indent=2, default=str)

    def _select_category(self, category: str):
        if category in list(self.type_menu.cget("values")):
            self.type_var.set(category)
            self._apply_filters()

    def set_status(self, text: str):
        self.status_var.set(text)


if __name__ == "__main__":
    app = ModelScannerApp()
    app.mainloop()
