
## Directory Structure

```
DATASET_GEN/
├── gui/
│   ├── __init__.py
│   ├── main_window.py          # Main application window
│   ├── panels/
│   │   ├── __init__.py
│   │   ├── config_panel.py     # Configuration editor
│   │   ├── execution_panel.py  # Task execution & progress
│   │   ├── log_panel.py        # Log viewer
│   │   ├── dataset_panel.py    # Dataset viewer/editor
│   │   └── task_panel.py       # Task selection & management
│   ├── dialogs/
│   │   ├── __init__.py
│   │   ├── settings_dialog.py  # Settings dialog
│   │   ├── export_dialog.py    # Export options
│   │   └── profile_dialog.py   # Model profile editor
│   ├── widgets/
│   │   ├── __init__.py
│   │   ├── progress_widget.py  # Custom progress indicators
│   │   ├── code_editor.py      # JSON/Code editor
│   │   └── stats_widget.py     # Statistics display
│   ├── workers/
│   │   ├── __init__.py
│   │   └── pipeline_worker.py  # Background workers
│   ├── styles/
│   │   ├── __init__.py
│   │   ├── dark_theme.qss      # Dark theme stylesheet
│   │   └── light_theme.qss     # Light theme stylesheet
│   └── resources/
│       └── icons/              # Icon files
├── run_gui.py                  # GUI entry point
└── [existing files...]
```

## Installation

```bash
pip install PySide6 pandas
```

---

## File 1: `run_gui.py` (Entry Point)

```python
#!/usr/bin/env python3
"""
GUI Entry Point for Dataset Generator
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

from gui.main_window import MainWindow


def main():
    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    
    app = QApplication(sys.argv)
    app.setApplicationName("Dataset Generator")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("DatasetGen")
    
    # Set default font
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
```

---

## File 2: `gui/__init__.py`

```python
"""
Dataset Generator GUI Package
"""

__version__ = "1.0.0"
```

---

## File 3: `gui/main_window.py` (Main Application Window)

```python
"""
Main Window — Central hub with dockable panels
"""

import os
import sys
from datetime import datetime
from typing import Optional, Dict, Any

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QDockWidget, QMenuBar, QMenu, QToolBar, QStatusBar,
    QMessageBox, QFileDialog, QSplitter, QTabWidget,
    QLabel, QPushButton, QProgressBar, QApplication,
    QStackedWidget, QFrame, QSizePolicy
)
from PySide6.QtCore import Qt, QSettings, QTimer, Signal, Slot, QSize
from PySide6.QtGui import QAction, QIcon, QKeySequence, QCloseEvent

# Import panels
from gui.panels.config_panel import ConfigPanel
from gui.panels.execution_panel import ExecutionPanel
from gui.panels.log_panel import LogPanel
from gui.panels.dataset_panel import DatasetPanel
from gui.panels.task_panel import TaskPanel

# Import workers
from gui.workers.pipeline_worker import PipelineWorker

# Import styles
from gui.styles import load_stylesheet


class MainWindow(QMainWindow):
    """
    Main application window with dockable panels and toolbar.
    """
    
    # Signals
    status_message = Signal(str, int)  # message, timeout
    
    def __init__(self):
        super().__init__()
        
        # State
        self.current_project_path: Optional[str] = None
        self.is_running = False
        self.worker: Optional[PipelineWorker] = None
        
        # Settings
        self.settings = QSettings("DatasetGen", "DatasetGenerator")
        
        # Setup UI
        self._setup_window()
        self._setup_menubar()
        self._setup_toolbar()
        self._setup_central_widget()
        self._setup_dock_widgets()
        self._setup_statusbar()
        self._setup_connections()
        
        # Apply theme
        self._apply_theme("dark")
        
        # Restore state
        self._restore_state()
        
        # Auto-refresh timer
        self.refresh_timer = QTimer()
        self.refresh_timer.timeout.connect(self._auto_refresh)
        self.refresh_timer.start(5000)  # 5 seconds
        
    def _setup_window(self):
        """Configure main window properties."""
        self.setWindowTitle("Dataset Generator — Advanced Pipeline Manager")
        self.setMinimumSize(1400, 900)
        self.resize(1600, 1000)
        
        # Enable dock nesting
        self.setDockNestingEnabled(True)
        
    def _setup_menubar(self):
        """Create menu bar."""
        menubar = self.menuBar()
        
        # ═══════════════════════════════════════════════════
        # File Menu
        # ═══════════════════════════════════════════════════
        file_menu = menubar.addMenu("&File")
        
        # New Project
        new_action = QAction("&New Project", self)
        new_action.setShortcut(QKeySequence.New)
        new_action.triggered.connect(self._new_project)
        file_menu.addAction(new_action)
        
        # Open Project
        open_action = QAction("&Open Project...", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self._open_project)
        file_menu.addAction(open_action)
        
        # Recent Projects
        self.recent_menu = file_menu.addMenu("Recent Projects")
        self._update_recent_menu()
        
        file_menu.addSeparator()
        
        # Import CSV
        import_csv_action = QAction("&Import CSV...", self)
        import_csv_action.setShortcut("Ctrl+I")
        import_csv_action.triggered.connect(self._import_csv)
        file_menu.addAction(import_csv_action)
        
        # Export
        export_menu = file_menu.addMenu("Export")
        export_csv_action = QAction("Export as CSV...", self)
        export_csv_action.triggered.connect(lambda: self._export_dataset("csv"))
        export_menu.addAction(export_csv_action)
        
        export_json_action = QAction("Export as JSON...", self)
        export_json_action.triggered.connect(lambda: self._export_dataset("json"))
        export_menu.addAction(export_json_action)
        
        export_parquet_action = QAction("Export as Parquet...", self)
        export_parquet_action.triggered.connect(lambda: self._export_dataset("parquet"))
        export_menu.addAction(export_parquet_action)
        
        file_menu.addSeparator()
        
        # Save Config
        save_config_action = QAction("&Save Configuration", self)
        save_config_action.setShortcut(QKeySequence.Save)
        save_config_action.triggered.connect(self._save_config)
        file_menu.addAction(save_config_action)
        
        file_menu.addSeparator()
        
        # Exit
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # ═══════════════════════════════════════════════════
        # Edit Menu
        # ═══════════════════════════════════════════════════
        edit_menu = menubar.addMenu("&Edit")
        
        # Configuration
        config_action = QAction("&Configuration...", self)
        config_action.setShortcut("Ctrl+,")
        config_action.triggered.connect(self._show_config_dialog)
        edit_menu.addAction(config_action)
        
        # Model Profiles
        profiles_action = QAction("&Model Profiles...", self)
        profiles_action.triggered.connect(self._show_profiles_dialog)
        edit_menu.addAction(profiles_action)
        
        edit_menu.addSeparator()
        
        # Clear Progress
        clear_progress_action = QAction("Clear &Progress Files", self)
        clear_progress_action.triggered.connect(self._clear_progress)
        edit_menu.addAction(clear_progress_action)
        
        # Clear Logs
        clear_logs_action = QAction("Clear &Logs", self)
        clear_logs_action.triggered.connect(self._clear_logs)
        edit_menu.addAction(clear_logs_action)
        
        # ═══════════════════════════════════════════════════
        # Pipeline Menu
        # ═══════════════════════════════════════════════════
        pipeline_menu = menubar.addMenu("&Pipeline")
        
        # Run Task
        self.run_task_action = QAction("&Run Selected Task", self)
        self.run_task_action.setShortcut("F5")
        self.run_task_action.triggered.connect(self._run_selected_task)
        pipeline_menu.addAction(self.run_task_action)
        
        # Run Full Pipeline
        self.run_full_action = QAction("Run &Full Pipeline", self)
        self.run_full_action.setShortcut("Ctrl+F5")
        self.run_full_action.triggered.connect(self._run_full_pipeline)
        pipeline_menu.addAction(self.run_full_action)
        
        pipeline_menu.addSeparator()
        
        # Pause
        self.pause_action = QAction("&Pause", self)
        self.pause_action.setShortcut("F6")
        self.pause_action.setEnabled(False)
        self.pause_action.triggered.connect(self._pause_pipeline)
        pipeline_menu.addAction(self.pause_action)
        
        # Stop
        self.stop_action = QAction("&Stop", self)
        self.stop_action.setShortcut("Shift+F5")
        self.stop_action.setEnabled(False)
        self.stop_action.triggered.connect(self._stop_pipeline)
        pipeline_menu.addAction(self.stop_action)
        
        pipeline_menu.addSeparator()
        
        # Resume
        self.resume_action = QAction("Resume from &Progress", self)
        self.resume_action.triggered.connect(self._resume_pipeline)
        pipeline_menu.addAction(self.resume_action)
        
        # Build Skeleton
        skeleton_action = QAction("&Build Skeleton", self)
        skeleton_action.triggered.connect(self._build_skeleton)
        pipeline_menu.addAction(skeleton_action)
        
        # Validate Dataset
        validate_action = QAction("&Validate Dataset", self)
        validate_action.triggered.connect(self._validate_dataset)
        pipeline_menu.addAction(validate_action)
        
        # ═══════════════════════════════════════════════════
        # View Menu
        # ═══════════════════════════════════════════════════
        view_menu = menubar.addMenu("&View")
        
        # Panels submenu
        panels_menu = view_menu.addMenu("&Panels")
        
        self.toggle_config_action = QAction("&Configuration Panel", self, checkable=True)
        self.toggle_config_action.setChecked(True)
        panels_menu.addAction(self.toggle_config_action)
        
        self.toggle_tasks_action = QAction("&Tasks Panel", self, checkable=True)
        self.toggle_tasks_action.setChecked(True)
        panels_menu.addAction(self.toggle_tasks_action)
        
        self.toggle_log_action = QAction("&Log Panel", self, checkable=True)
        self.toggle_log_action.setChecked(True)
        panels_menu.addAction(self.toggle_log_action)
        
        self.toggle_dataset_action = QAction("&Dataset Panel", self, checkable=True)
        self.toggle_dataset_action.setChecked(True)
        panels_menu.addAction(self.toggle_dataset_action)
        
        view_menu.addSeparator()
        
        # Themes
        themes_menu = view_menu.addMenu("&Theme")
        
        dark_theme_action = QAction("&Dark Theme", self)
        dark_theme_action.triggered.connect(lambda: self._apply_theme("dark"))
        themes_menu.addAction(dark_theme_action)
        
        light_theme_action = QAction("&Light Theme", self)
        light_theme_action.triggered.connect(lambda: self._apply_theme("light"))
        themes_menu.addAction(light_theme_action)
        
        view_menu.addSeparator()
        
        # Refresh
        refresh_action = QAction("&Refresh All", self)
        refresh_action.setShortcut("F5")
        refresh_action.triggered.connect(self._refresh_all)
        view_menu.addAction(refresh_action)
        
        # ═══════════════════════════════════════════════════
        # Help Menu
        # ═══════════════════════════════════════════════════
        help_menu = menubar.addMenu("&Help")
        
        docs_action = QAction("&Documentation", self)
        docs_action.setShortcut("F1")
        docs_action.triggered.connect(self._show_docs)
        help_menu.addAction(docs_action)
        
        help_menu.addSeparator()
        
        about_action = QAction("&About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)
        
    def _setup_toolbar(self):
        """Create main toolbar."""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setObjectName("MainToolbar")
        toolbar.setMovable(True)
        toolbar.setIconSize(QSize(24, 24))
        self.addToolBar(toolbar)
        
        # ═══════════════════════════════════════════════════
        # Pipeline Controls
        # ═══════════════════════════════════════════════════
        
        # Run button
        self.run_btn = QPushButton("▶ Run")
        self.run_btn.setObjectName("runButton")
        self.run_btn.setMinimumWidth(80)
        self.run_btn.clicked.connect(self._run_selected_task)
        toolbar.addWidget(self.run_btn)
        
        # Run Full button
        self.run_full_btn = QPushButton("▶▶ Full Pipeline")
        self.run_full_btn.setObjectName("runFullButton")
        self.run_full_btn.setMinimumWidth(100)
        self.run_full_btn.clicked.connect(self._run_full_pipeline)
        toolbar.addWidget(self.run_full_btn)
        
        toolbar.addSeparator()
        
        # Pause button
        self.pause_btn = QPushButton("⏸ Pause")
        self.pause_btn.setObjectName("pauseButton")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._pause_pipeline)
        toolbar.addWidget(self.pause_btn)
        
        # Stop button
        self.stop_btn = QPushButton("⏹ Stop")
        self.stop_btn.setObjectName("stopButton")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_pipeline)
        toolbar.addWidget(self.stop_btn)
        
        toolbar.addSeparator()
        
        # Resume button
        self.resume_btn = QPushButton("↺ Resume")
        self.resume_btn.setObjectName("resumeButton")
        self.resume_btn.clicked.connect(self._resume_pipeline)
        toolbar.addWidget(self.resume_btn)
        
        toolbar.addSeparator()
        
        # Progress bar in toolbar
        self.toolbar_progress = QProgressBar()
        self.toolbar_progress.setMinimumWidth(200)
        self.toolbar_progress.setMaximumWidth(300)
        self.toolbar_progress.setValue(0)
        self.toolbar_progress.setFormat("%p% - %v/%m rows")
        toolbar.addWidget(self.toolbar_progress)
        
        # Spacer
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar.addWidget(spacer)
        
        # Status indicator
        self.status_indicator = QLabel("● Ready")
        self.status_indicator.setObjectName("statusIndicator")
        toolbar.addWidget(self.status_indicator)
        
    def _setup_central_widget(self):
        """Setup central widget with execution panel."""
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        layout = QVBoxLayout(self.central_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Main splitter
        self.main_splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(self.main_splitter)
        
        # Execution panel (center)
        self.execution_panel = ExecutionPanel(self)
        self.main_splitter.addWidget(self.execution_panel)
        
        # Dataset panel (right)
        self.dataset_panel = DatasetPanel(self)
        self.main_splitter.addWidget(self.dataset_panel)
        
        # Set splitter sizes
        self.main_splitter.setSizes([600, 800])
        
    def _setup_dock_widgets(self):
        """Setup dockable panels."""
        
        # ═══════════════════════════════════════════════════
        # Left Dock — Tasks Panel
        # ═══════════════════════════════════════════════════
        self.tasks_dock = QDockWidget("Tasks", self)
        self.tasks_dock.setObjectName("TasksDock")
        self.tasks_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        
        self.task_panel = TaskPanel(self)
        self.tasks_dock.setWidget(self.task_panel)
        
        self.addDockWidget(Qt.LeftDockWidgetArea, self.tasks_dock)
        self.toggle_tasks_action.toggled.connect(self.tasks_dock.setVisible)
        self.tasks_dock.visibilityChanged.connect(self.toggle_tasks_action.setChecked)
        
        # ═══════════════════════════════════════════════════
        # Left Dock — Configuration Panel
        # ═══════════════════════════════════════════════════
        self.config_dock = QDockWidget("Configuration", self)
        self.config_dock.setObjectName("ConfigDock")
        self.config_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        
        self.config_panel = ConfigPanel(self)
        self.config_dock.setWidget(self.config_panel)
        
        self.addDockWidget(Qt.LeftDockWidgetArea, self.config_dock)
        self.tabifyDockWidget(self.tasks_dock, self.config_dock)
        self.toggle_config_action.toggled.connect(self.config_dock.setVisible)
        self.config_dock.visibilityChanged.connect(self.toggle_config_action.setChecked)
        
        # ═══════════════════════════════════════════════════
        # Bottom Dock — Log Panel
        # ═══════════════════════════════════════════════════
        self.log_dock = QDockWidget("Logs", self)
        self.log_dock.setObjectName("LogDock")
        self.log_dock.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.TopDockWidgetArea)
        
        self.log_panel = LogPanel(self)
        self.log_dock.setWidget(self.log_panel)
        
        self.addDockWidget(Qt.BottomDockWidgetArea, self.log_dock)
        self.toggle_log_action.toggled.connect(self.log_dock.setVisible)
        self.log_dock.visibilityChanged.connect(self.toggle_log_action.setChecked)
        
        # Raise tasks dock
        self.tasks_dock.raise_()
        
    def _setup_statusbar(self):
        """Setup status bar."""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        
        # Permanent widgets
        self.model_label = QLabel("Model: -")
        self.model_label.setObjectName("statusModelLabel")
        self.statusbar.addPermanentWidget(self.model_label)
        
        self.rows_label = QLabel("Rows: 0")
        self.rows_label.setObjectName("statusRowsLabel")
        self.statusbar.addPermanentWidget(self.rows_label)
        
        self.api_calls_label = QLabel("API Calls: 0")
        self.api_calls_label.setObjectName("statusApiLabel")
        self.statusbar.addPermanentWidget(self.api_calls_label)
        
    def _setup_connections(self):
        """Setup signal connections between components."""
        
        # Task panel → Execution
        self.task_panel.task_selected.connect(self.execution_panel.set_task)
        self.task_panel.task_double_clicked.connect(self._run_selected_task)
        
        # Config panel → Update config
        self.config_panel.config_changed.connect(self._on_config_changed)
        
        # Dataset panel → Status
        self.dataset_panel.dataset_loaded.connect(self._on_dataset_loaded)
        
        # Log updates
        self.status_message.connect(self._show_status_message)
        
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  PIPELINE CONTROL METHODS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def _run_selected_task(self):
        """Run the currently selected task."""
        if self.is_running:
            QMessageBox.warning(self, "Already Running", "A task is already running.")
            return
        
        task_name = self.task_panel.get_selected_task()
        if not task_name:
            QMessageBox.warning(self, "No Task Selected", "Please select a task to run.")
            return
        
        input_csv = self.dataset_panel.get_current_csv_path()
        config = self.config_panel.get_config()
        
        self._start_worker(
            task_names=[task_name],
            input_csv=input_csv,
            config=config,
            force_restart=config.get("force_restart", False)
        )
        
    def _run_full_pipeline(self):
        """Run the full pipeline."""
        if self.is_running:
            QMessageBox.warning(self, "Already Running", "A task is already running.")
            return
        
        input_csv = self.dataset_panel.get_current_csv_path()
        config = self.config_panel.get_config()
        
        tasks = ["text", "img_desc", "cta", "audience"]
        
        self._start_worker(
            task_names=tasks,
            input_csv=input_csv,
            config=config,
            force_restart=config.get("force_restart", False)
        )
        
    def _start_worker(self, task_names: list, input_csv: Optional[str], 
                      config: dict, force_restart: bool = False):
        """Start the pipeline worker thread."""
        self.is_running = True
        self._update_ui_running(True)
        
        # Create worker
        self.worker = PipelineWorker(
            task_names=task_names,
            input_csv=input_csv,
            config=config,
            force_restart=force_restart
        )
        
        # Connect signals
        self.worker.progress_updated.connect(self._on_progress_updated)
        self.worker.batch_completed.connect(self._on_batch_completed)
        self.worker.task_completed.connect(self._on_task_completed)
        self.worker.log_message.connect(self._on_log_message)
        self.worker.error_occurred.connect(self._on_error_occurred)
        self.worker.finished.connect(self._on_worker_finished)
        
        # Start
        self.worker.start()
        
        self.log_panel.log_info(f"Started: {', '.join(task_names)}")
        self._show_status_message(f"Running: {', '.join(task_names)}", 0)
        
    def _pause_pipeline(self):
        """Pause the running pipeline."""
        if self.worker:
            self.worker.pause()
            self.pause_btn.setText("▶ Resume")
            self.pause_btn.clicked.disconnect()
            self.pause_btn.clicked.connect(self._unpause_pipeline)
            self.status_indicator.setText("● Paused")
            self.log_panel.log_warning("Pipeline paused")
            
    def _unpause_pipeline(self):
        """Resume paused pipeline."""
        if self.worker:
            self.worker.resume()
            self.pause_btn.setText("⏸ Pause")
            self.pause_btn.clicked.disconnect()
            self.pause_btn.clicked.connect(self._pause_pipeline)
            self.status_indicator.setText("● Running")
            self.log_panel.log_info("Pipeline resumed")
            
    def _stop_pipeline(self):
        """Stop the running pipeline."""
        if self.worker:
            reply = QMessageBox.question(
                self, "Stop Pipeline",
                "Are you sure you want to stop the pipeline?\nProgress will be saved.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.worker.stop()
                self.log_panel.log_warning("Pipeline stopped by user")
                
    def _resume_pipeline(self):
        """Resume from saved progress."""
        # Check for progress files
        from config import OUTPUT_DIR
        import glob
        import json
        
        progress_files = glob.glob(os.path.join(OUTPUT_DIR, "_progress_*.json"))
        
        if not progress_files:
            QMessageBox.information(
                self, "No Progress Found",
                "No saved progress files found."
            )
            return
        
        # Show selection dialog or auto-select most recent
        # For now, auto-select most recent
        most_recent = max(progress_files, key=os.path.getmtime)
        
        with open(most_recent, 'r') as f:
            progress = json.load(f)
        
        task_name = progress.get("task_name", "unknown")
        completed = progress.get("completed_batches", 0)
        total = progress.get("total_batches", 0)
        
        reply = QMessageBox.question(
            self, "Resume Progress",
            f"Found progress for task '{task_name}':\n"
            f"Completed: {completed}/{total} batches\n\n"
            f"Resume from this point?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes
        )
        
        if reply == QMessageBox.Yes:
            config = self.config_panel.get_config()
            config["force_restart"] = False
            
            self._start_worker(
                task_names=[task_name],
                input_csv=progress.get("csv_path"),
                config=config,
                force_restart=False
            )
            
    def _build_skeleton(self):
        """Build skeleton dataset."""
        from core.skeleton import build_skeleton, verify_skeleton
        from config import OUTPUT_DIR, TOTAL_ROWS
        
        self.log_panel.log_info(f"Building skeleton with {TOTAL_ROWS:,} rows...")
        
        try:
            df = build_skeleton(seed=42)
            errors = verify_skeleton(df)
            
            if errors:
                self.log_panel.log_error(f"Skeleton verification failed: {errors}")
                QMessageBox.warning(
                    self, "Skeleton Error",
                    f"Skeleton verification failed:\n" + "\n".join(errors[:5])
                )
                return
            
            # Save
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            path = os.path.join(OUTPUT_DIR, f"skeleton_{TOTAL_ROWS}.csv")
            df.to_csv(path, index=False)
            
            self.log_panel.log_success(f"Skeleton saved: {path}")
            self.dataset_panel.load_csv(path)
            
            QMessageBox.information(
                self, "Skeleton Built",
                f"Skeleton built successfully!\n\n"
                f"Rows: {len(df):,}\n"
                f"Columns: {len(df.columns)}\n"
                f"Path: {path}"
            )
            
        except Exception as e:
            self.log_panel.log_error(f"Failed to build skeleton: {e}")
            QMessageBox.critical(self, "Error", f"Failed to build skeleton:\n{e}")
            
    def _validate_dataset(self):
        """Validate current dataset."""
        path = self.dataset_panel.get_current_csv_path()
        
        if not path:
            QMessageBox.warning(
                self, "No Dataset",
                "Please load a dataset first."
            )
            return
        
        from core.validator import validate_dataset
        import pandas as pd
        
        try:
            df = pd.read_csv(path)
            ok, errors = validate_dataset(df)
            
            if ok:
                self.log_panel.log_success("Dataset validation passed!")
                QMessageBox.information(
                    self, "Validation Passed",
                    "Dataset validation passed!\n\n"
                    f"Rows: {len(df):,}\n"
                    f"Columns: {len(df.columns)}"
                )
            else:
                self.log_panel.log_warning(f"Validation issues: {len(errors)}")
                error_text = "\n".join(errors[:10])
                if len(errors) > 10:
                    error_text += f"\n... and {len(errors) - 10} more"
                    
                QMessageBox.warning(
                    self, "Validation Issues",
                    f"Found {len(errors)} issues:\n\n{error_text}"
                )
                
        except Exception as e:
            self.log_panel.log_error(f"Validation error: {e}")
            QMessageBox.critical(self, "Error", f"Validation failed:\n{e}")
            
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  WORKER SIGNAL HANDLERS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    @Slot(int, int, str)
    def _on_progress_updated(self, current: int, total: int, message: str):
        """Handle progress update from worker."""
        self.toolbar_progress.setMaximum(total)
        self.toolbar_progress.setValue(current)
        self.execution_panel.update_progress(current, total, message)
        self.rows_label.setText(f"Rows: {current}/{total}")
        
    @Slot(int, int, float, int)
    def _on_batch_completed(self, batch_num: int, total_batches: int, 
                            elapsed: float, filled: int):
        """Handle batch completion."""
        self.execution_panel.add_batch_result(batch_num, total_batches, elapsed, filled)
        self.log_panel.log_info(
            f"Batch {batch_num}/{total_batches} completed in {elapsed:.1f}s "
            f"({filled} filled)"
        )
        
    @Slot(str, int, float, str)
    def _on_task_completed(self, task_name: str, rows: int, elapsed: float, output_path: str):
        """Handle task completion."""
        self.execution_panel.mark_task_complete(task_name)
        self.log_panel.log_success(
            f"Task '{task_name}' completed: {rows:,} rows in {elapsed:.1f}s"
        )
        
        # Refresh dataset panel
        if output_path:
            self.dataset_panel.load_csv(output_path)
            
    @Slot(str, str)
    def _on_log_message(self, level: str, message: str):
        """Handle log message from worker."""
        if level == "info":
            self.log_panel.log_info(message)
        elif level == "warning":
            self.log_panel.log_warning(message)
        elif level == "error":
            self.log_panel.log_error(message)
        elif level == "success":
            self.log_panel.log_success(message)
        else:
            self.log_panel.log_info(message)
            
    @Slot(str)
    def _on_error_occurred(self, error: str):
        """Handle error from worker."""
        self.log_panel.log_error(error)
        QMessageBox.critical(self, "Pipeline Error", error)
        
    @Slot()
    def _on_worker_finished(self):
        """Handle worker completion."""
        self.is_running = False
        self._update_ui_running(False)
        self.worker = None
        self._show_status_message("Pipeline finished", 5000)
        
    def _update_ui_running(self, running: bool):
        """Update UI state based on running status."""
        self.run_btn.setEnabled(not running)
        self.run_full_btn.setEnabled(not running)
        self.pause_btn.setEnabled(running)
        self.stop_btn.setEnabled(running)
        self.resume_btn.setEnabled(not running)
        
        self.run_task_action.setEnabled(not running)
        self.run_full_action.setEnabled(not running)
        self.pause_action.setEnabled(running)
        self.stop_action.setEnabled(running)
        self.resume_action.setEnabled(not running)
        
        if running:
            self.status_indicator.setText("● Running")
            self.status_indicator.setStyleSheet("color: #4CAF50;")
        else:
            self.status_indicator.setText("● Ready")
            self.status_indicator.setStyleSheet("color: #2196F3;")
            self.toolbar_progress.setValue(0)
            
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  FILE OPERATIONS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def _new_project(self):
        """Create new project."""
        self.config_panel.reset_to_defaults()
        self.dataset_panel.clear()
        self.log_panel.clear()
        self.execution_panel.reset()
        self.current_project_path = None
        self.setWindowTitle("Dataset Generator — New Project")
        
    def _open_project(self):
        """Open project configuration."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project",
            "", "JSON Files (*.json);;All Files (*)"
        )
        
        if path:
            self.config_panel.load_config(path)
            self.current_project_path = path
            self._add_to_recent(path)
            self.setWindowTitle(f"Dataset Generator — {os.path.basename(path)}")
            
    def _save_config(self):
        """Save current configuration."""
        if self.current_project_path:
            self.config_panel.save_config(self.current_project_path)
        else:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Configuration",
                "config.json", "JSON Files (*.json);;All Files (*)"
            )
            if path:
                self.config_panel.save_config(path)
                self.current_project_path = path
                self._add_to_recent(path)
                
    def _import_csv(self):
        """Import CSV file."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Import CSV",
            "", "CSV Files (*.csv);;All Files (*)"
        )
        
        if path:
            self.dataset_panel.load_csv(path)
            self.log_panel.log_info(f"Loaded: {path}")
            
    def _export_dataset(self, format: str):
        """Export current dataset."""
        df = self.dataset_panel.get_dataframe()
        
        if df is None or df.empty:
            QMessageBox.warning(self, "No Data", "No dataset to export.")
            return
        
        extensions = {"csv": "*.csv", "json": "*.json", "parquet": "*.parquet"}
        
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export as {format.upper()}",
            f"dataset.{format}",
            f"{format.upper()} Files ({extensions[format]});;All Files (*)"
        )
        
        if path:
            try:
                if format == "csv":
                    df.to_csv(path, index=False)
                elif format == "json":
                    df.to_json(path, orient="records", indent=2)
                elif format == "parquet":
                    df.to_parquet(path, index=False)
                    
                self.log_panel.log_success(f"Exported: {path}")
                QMessageBox.information(
                    self, "Export Complete",
                    f"Dataset exported to:\n{path}"
                )
            except Exception as e:
                self.log_panel.log_error(f"Export failed: {e}")
                QMessageBox.critical(self, "Export Error", str(e))
                
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  UTILITIES
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    def _apply_theme(self, theme: str):
        """Apply theme stylesheet."""
        stylesheet = load_stylesheet(theme)
        self.setStyleSheet(stylesheet)
        self.settings.setValue("theme", theme)
        
    def _on_config_changed(self, config: dict):
        """Handle configuration change."""
        model = config.get("model_name", "Unknown")
        self.model_label.setText(f"Model: {model}")
        
    def _on_dataset_loaded(self, path: str, row_count: int, col_count: int):
        """Handle dataset loaded."""
        self.rows_label.setText(f"Rows: {row_count}")
        self._show_status_message(f"Loaded {row_count:,} rows from {os.path.basename(path)}", 3000)
        
    @Slot(str, int)
    def _show_status_message(self, message: str, timeout: int):
        """Show status bar message."""
        self.statusbar.showMessage(message, timeout)
        
    def _update_recent_menu(self):
        """Update recent projects menu."""
        self.recent_menu.clear()
        recent = self.settings.value("recent_projects", [])
        
        for path in recent[:10]:
            if os.path.exists(path):
                action = QAction(os.path.basename(path), self)
                action.setData(path)
                action.triggered.connect(lambda checked, p=path: self.config_panel.load_config(p))
                self.recent_menu.addAction(action)
                
    def _add_to_recent(self, path: str):
        """Add path to recent projects."""
        recent = self.settings.value("recent_projects", [])
        if path in recent:
            recent.remove(path)
        recent.insert(0, path)
        self.settings.setValue("recent_projects", recent[:10])
        self._update_recent_menu()
        
    def _clear_progress(self):
        """Clear all progress files."""
        from config import OUTPUT_DIR
        import glob
        
        patterns = ["_progress_*.json", "_progress_*.csv", "_temp_*.csv"]
        removed = 0
        
        for pattern in patterns:
            for f in glob.glob(os.path.join(OUTPUT_DIR, pattern)):
                os.remove(f)
                removed += 1
                
        self.log_panel.log_info(f"Cleared {removed} progress files")
        QMessageBox.information(self, "Cleared", f"Removed {removed} progress files.")
        
    def _clear_logs(self):
        """Clear log panel."""
        self.log_panel.clear()
        
    def _refresh_all(self):
        """Refresh all panels."""
        self.dataset_panel.refresh()
        self.task_panel.refresh()
        self.log_panel.log_info("Refreshed all panels")
        
    def _auto_refresh(self):
        """Auto-refresh callback."""
        if not self.is_running:
            self.dataset_panel.refresh_file_list()
            
    def _show_config_dialog(self):
        """Show configuration dialog."""
        from gui.dialogs.settings_dialog import SettingsDialog
        dialog = SettingsDialog(self.config_panel.get_config(), self)
        if dialog.exec():
            self.config_panel.set_config(dialog.get_config())
            
    def _show_profiles_dialog(self):
        """Show model profiles dialog."""
        from gui.dialogs.profile_dialog import ProfileDialog
        dialog = ProfileDialog(self)
        dialog.exec()
        
    def _show_docs(self):
        """Show documentation."""
        import webbrowser
        docs_path = os.path.join(os.path.dirname(__file__), "..", "docs", "USER_GUIDE.md")
        if os.path.exists(docs_path):
            webbrowser.open(f"file://{os.path.abspath(docs_path)}")
        else:
            QMessageBox.information(
                self, "Documentation",
                "Documentation not found.\nCheck the docs/ directory."
            )
            
    def _show_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self, "About Dataset Generator",
            "<h2>Dataset Generator</h2>"
            "<p>Version 1.0.0</p>"
            "<p>Advanced Pipeline Manager for AI Dataset Generation</p>"
            "<p>Built with PySide6 (Qt for Python)</p>"
        )
        
    def _restore_state(self):
        """Restore window state from settings."""
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
            
        state = self.settings.value("windowState")
        if state:
            self.restoreState(state)
            
        theme = self.settings.value("theme", "dark")
        self._apply_theme(theme)
        
    def _save_state(self):
        """Save window state to settings."""
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("windowState", self.saveState())
        
    def closeEvent(self, event: QCloseEvent):
        """Handle window close."""
        if self.is_running:
            reply = QMessageBox.question(
                self, "Confirm Exit",
                "A task is running. Stop and exit?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply == QMessageBox.No:
                event.ignore()
                return
            
            if self.worker:
                self.worker.stop()
                self.worker.wait(5000)
                
        self._save_state()
        event.accept()
```

---

## File 4: `gui/panels/__init__.py`

```python
"""GUI Panels Package"""

from .config_panel import ConfigPanel
from .execution_panel import ExecutionPanel
from .log_panel import LogPanel
from .dataset_panel import DatasetPanel
from .task_panel import TaskPanel

__all__ = [
    "ConfigPanel",
    "ExecutionPanel", 
    "LogPanel",
    "DatasetPanel",
    "TaskPanel"
]
```

---

## File 5: `gui/panels/config_panel.py`

```python
"""
Configuration Panel — Edit all pipeline settings
"""

import json
import os
from typing import Dict, Any

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QGroupBox, QLabel, QLineEdit, QSpinBox, QDoubleSpinBox,
    QComboBox, QCheckBox, QPushButton, QScrollArea,
    QFrame, QTextEdit, QTabWidget, QFileDialog, QMessageBox
)
from PySide6.QtCore import Signal, Qt

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config import (
    MODEL_PROFILES, ACTIVE_PROFILE, TOTAL_ROWS, TEXT_BATCH_SIZE,
    OUTPUT_DIR, TEMPERATURE, MAX_TOKENS, TOP_P, 
    FREQUENCY_PENALTY, PRESENCE_PENALTY, NVIDIA_API_KEY
)


class ConfigPanel(QWidget):
    """
    Configuration panel with all settings organized in tabs.
    """
    
    config_changed = Signal(dict)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
        self._load_defaults()
        
    def _setup_ui(self):
        """Setup the configuration UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Scroll area for all content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        content = QWidget()
        content_layout = QVBoxLayout(content)
        
        # ═══════════════════════════════════════════════════
        # Model Configuration
        # ═══════════════════════════════════════════════════
        model_group = QGroupBox("Model Configuration")
        model_layout = QFormLayout(model_group)
        
        # Profile selector
        self.profile_combo = QComboBox()
        self.profile_combo.addItems(list(MODEL_PROFILES.keys()))
        self.profile_combo.currentTextChanged.connect(self._on_profile_changed)
        model_layout.addRow("Profile:", self.profile_combo)
        
        # Model name (read-only display)
        self.model_name_label = QLabel()
        self.model_name_label.setStyleSheet("color: #888; font-style: italic;")
        model_layout.addRow("Model:", self.model_name_label)
        
        # API Key
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        self.api_key_edit.setPlaceholderText("Enter your API key...")
        
        api_key_layout = QHBoxLayout()
        api_key_layout.addWidget(self.api_key_edit)
        
        self.show_key_btn = QPushButton("👁")
        self.show_key_btn.setMaximumWidth(30)
        self.show_key_btn.setCheckable(True)
        self.show_key_btn.toggled.connect(self._toggle_api_key_visibility)
        api_key_layout.addWidget(self.show_key_btn)
        
        model_layout.addRow("API Key:", api_key_layout)
        
        content_layout.addWidget(model_group)
        
        # ═══════════════════════════════════════════════════
        # Generation Parameters
        # ═══════════════════════════════════════════════════
        gen_group = QGroupBox("Generation Parameters")
        gen_layout = QFormLayout(gen_group)
        
        # Temperature
        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setRange(0.0, 2.0)
        self.temperature_spin.setSingleStep(0.1)
        self.temperature_spin.setDecimals(2)
        gen_layout.addRow("Temperature:", self.temperature_spin)
        
        # Top P
        self.top_p_spin = QDoubleSpinBox()
        self.top_p_spin.setRange(0.0, 1.0)
        self.top_p_spin.setSingleStep(0.05)
        self.top_p_spin.setDecimals(2)
        gen_layout.addRow("Top P:", self.top_p_spin)
        
        # Max Tokens
        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(100, 32000)
        self.max_tokens_spin.setSingleStep(100)
        gen_layout.addRow("Max Tokens:", self.max_tokens_spin)
        
        # Frequency Penalty
        self.freq_penalty_spin = QDoubleSpinBox()
        self.freq_penalty_spin.setRange(0.0, 2.0)
        self.freq_penalty_spin.setSingleStep(0.1)
        self.freq_penalty_spin.setDecimals(2)
        gen_layout.addRow("Frequency Penalty:", self.freq_penalty_spin)
        
        # Presence Penalty
        self.pres_penalty_spin = QDoubleSpinBox()
        self.pres_penalty_spin.setRange(0.0, 2.0)
        self.pres_penalty_spin.setSingleStep(0.1)
        self.pres_penalty_spin.setDecimals(2)
        gen_layout.addRow("Presence Penalty:", self.pres_penalty_spin)
        
        # Streaming
        self.stream_check = QCheckBox("Enable Streaming")
        gen_layout.addRow("", self.stream_check)
        
        # Thinking Mode
        self.thinking_check = QCheckBox("Enable Thinking Mode")
        gen_layout.addRow("", self.thinking_check)
        
        content_layout.addWidget(gen_group)
        
        # ═══════════════════════════════════════════════════
        # Dataset Configuration
        # ═══════════════════════════════════════════════════
        dataset_group = QGroupBox("Dataset Configuration")
        dataset_layout = QFormLayout(dataset_group)
        
        # Total Rows
        self.total_rows_spin = QSpinBox()
        self.total_rows_spin.setRange(10, 100000)
        self.total_rows_spin.setSingleStep(100)
        dataset_layout.addRow("Total Rows:", self.total_rows_spin)
        
        # Batch Size
        self.batch_size_spin = QSpinBox()
        self.batch_size_spin.setRange(1, 100)
        dataset_layout.addRow("Batch Size:", self.batch_size_spin)
        
        # Output Directory
        output_layout = QHBoxLayout()
        self.output_dir_edit = QLineEdit()
        output_layout.addWidget(self.output_dir_edit)
        
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_output_dir)
        output_layout.addWidget(browse_btn)
        
        dataset_layout.addRow("Output Dir:", output_layout)
        
        content_layout.addWidget(dataset_group)
        
        # ═══════════════════════════════════════════════════
        # Retry Configuration
        # ═══════════════════════════════════════════════════
        retry_group = QGroupBox("Retry Configuration")
        retry_layout = QFormLayout(retry_group)
        
        # Max Retries
        self.max_retries_spin = QSpinBox()
        self.max_retries_spin.setRange(1, 10)
        retry_layout.addRow("Max Retries:", self.max_retries_spin)
        
        # Retry Delay
        self.retry_delay_spin = QDoubleSpinBox()
        self.retry_delay_spin.setRange(0.5, 30.0)
        self.retry_delay_spin.setSingleStep(0.5)
        retry_layout.addRow("Retry Delay (s):", self.retry_delay_spin)
        
        # Batch Delay
        self.batch_delay_spin = QDoubleSpinBox()
        self.batch_delay_spin.setRange(0.0, 10.0)
        self.batch_delay_spin.setSingleStep(0.5)
        retry_layout.addRow("Batch Delay (s):", self.batch_delay_spin)
        
        content_layout.addWidget(retry_group)
        
        # ═══════════════════════════════════════════════════
        # Options
        # ═══════════════════════════════════════════════════
        options_group = QGroupBox("Options")
        options_layout = QVBoxLayout(options_group)
        
        self.force_restart_check = QCheckBox("Force Restart (ignore saved progress)")
        options_layout.addWidget(self.force_restart_check)
        
        self.log_responses_check = QCheckBox("Log API Responses")
        options_layout.addWidget(self.log_responses_check)
        
        self.dedup_check = QCheckBox("Enable Deduplication")
        self.dedup_check.setChecked(True)
        options_layout.addWidget(self.dedup_check)
        
        content_layout.addWidget(options_group)
        
        # Spacer
        content_layout.addStretch()
        
        scroll.setWidget(content)
        layout.addWidget(scroll)
        
        # ═══════════════════════════════════════════════════
        # Action Buttons
        # ═══════════════════════════════════════════════════
        btn_layout = QHBoxLayout()
        
        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.clicked.connect(self.reset_to_defaults)
        btn_layout.addWidget(reset_btn)
        
        apply_btn = QPushButton("Apply Changes")
        apply_btn.clicked.connect(self._apply_changes)
        btn_layout.addWidget(apply_btn)
        
        layout.addLayout(btn_layout)
        
    def _load_defaults(self):
        """Load default values from config."""
        self.profile_combo.setCurrentText(ACTIVE_PROFILE)
        self._on_profile_changed(ACTIVE_PROFILE)
        
        self.api_key_edit.setText(NVIDIA_API_KEY if NVIDIA_API_KEY else "")
        self.total_rows_spin.setValue(TOTAL_ROWS)
        self.batch_size_spin.setValue(TEXT_BATCH_SIZE)
        self.output_dir_edit.setText(OUTPUT_DIR)
        self.max_retries_spin.setValue(3)
        self.retry_delay_spin.setValue(3.0)
        self.batch_delay_spin.setValue(2.0)
        self.log_responses_check.setChecked(True)
        
    def _on_profile_changed(self, profile_name: str):
        """Handle profile selection change."""
        if profile_name not in MODEL_PROFILES:
            return
            
        profile = MODEL_PROFILES[profile_name]
        
        self.model_name_label.setText(profile.get("model_name", ""))
        self.temperature_spin.setValue(profile.get("temperature", 0.7))
        self.top_p_spin.setValue(profile.get("top_p", 0.9))
        self.max_tokens_spin.setValue(profile.get("max_tokens", 4096))
        self.freq_penalty_spin.setValue(profile.get("frequency_penalty", 0.0))
        self.pres_penalty_spin.setValue(profile.get("presence_penalty", 0.0))
        self.stream_check.setChecked(profile.get("stream", True))
        self.thinking_check.setChecked(profile.get("thinking", False))
        
    def _toggle_api_key_visibility(self, show: bool):
        """Toggle API key visibility."""
        self.api_key_edit.setEchoMode(
            QLineEdit.Normal if show else QLineEdit.Password
        )
        
    def _browse_output_dir(self):
        """Browse for output directory."""
        path = QFileDialog.getExistingDirectory(
            self, "Select Output Directory",
            self.output_dir_edit.text()
        )
        if path:
            self.output_dir_edit.setText(path)
            
    def _apply_changes(self):
        """Apply configuration changes."""
        config = self.get_config()
        self.config_changed.emit(config)
        
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration as dictionary."""
        profile_name = self.profile_combo.currentText()
        profile = MODEL_PROFILES.get(profile_name, {})
        
        return {
            "profile": profile_name,
            "model_name": profile.get("model_name", ""),
            "api_key": self.api_key_edit.text(),
            "temperature": self.temperature_spin.value(),
            "top_p": self.top_p_spin.value(),
            "max_tokens": self.max_tokens_spin.value(),
            "frequency_penalty": self.freq_penalty_spin.value(),
            "presence_penalty": self.pres_penalty_spin.value(),
            "stream": self.stream_check.isChecked(),
            "thinking": self.thinking_check.isChecked(),
            "total_rows": self.total_rows_spin.value(),
            "batch_size": self.batch_size_spin.value(),
            "output_dir": self.output_dir_edit.text(),
            "max_retries": self.max_retries_spin.value(),
            "retry_delay": self.retry_delay_spin.value(),
            "batch_delay": self.batch_delay_spin.value(),
            "force_restart": self.force_restart_check.isChecked(),
            "log_responses": self.log_responses_check.isChecked(),
            "deduplicate": self.dedup_check.isChecked(),
        }
        
    def set_config(self, config: Dict[str, Any]):
        """Set configuration from dictionary."""
        if "profile" in config:
            self.profile_combo.setCurrentText(config["profile"])
        if "api_key" in config:
            self.api_key_edit.setText(config["api_key"])
        if "temperature" in config:
            self.temperature_spin.setValue(config["temperature"])
        if "top_p" in config:
            self.top_p_spin.setValue(config["top_p"])
        if "max_tokens" in config:
            self.max_tokens_spin.setValue(config["max_tokens"])
        if "frequency_penalty" in config:
            self.freq_penalty_spin.setValue(config["frequency_penalty"])
        if "presence_penalty" in config:
            self.pres_penalty_spin.setValue(config["presence_penalty"])
        if "stream" in config:
            self.stream_check.setChecked(config["stream"])
        if "thinking" in config:
            self.thinking_check.setChecked(config["thinking"])
        if "total_rows" in config:
            self.total_rows_spin.setValue(config["total_rows"])
        if "batch_size" in config:
            self.batch_size_spin.setValue(config["batch_size"])
        if "output_dir" in config:
            self.output_dir_edit.setText(config["output_dir"])
        if "max_retries" in config:
            self.max_retries_spin.setValue(config["max_retries"])
        if "retry_delay" in config:
            self.retry_delay_spin.setValue(config["retry_delay"])
        if "batch_delay" in config:
            self.batch_delay_spin.setValue(config["batch_delay"])
        if "force_restart" in config:
            self.force_restart_check.setChecked(config["force_restart"])
        if "log_responses" in config:
            self.log_responses_check.setChecked(config["log_responses"])
        if "deduplicate" in config:
            self.dedup_check.setChecked(config["deduplicate"])
            
        self.config_changed.emit(self.get_config())
        
    def reset_to_defaults(self):
        """Reset all values to defaults."""
        self._load_defaults()
        self.config_changed.emit(self.get_config())
        
    def save_config(self, path: str):
        """Save configuration to file."""
        config = self.get_config()
        # Don't save API key
        config["api_key"] = ""
        
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
            
    def load_config(self, path: str):
        """Load configuration from file."""
        try:
            with open(path, 'r') as f:
                config = json.load(f)
            self.set_config(config)
        except Exception as e:
            QMessageBox.warning(
                self, "Load Error",
                f"Failed to load configuration:\n{e}"
            )
```

---

## File 6: `gui/panels/task_panel.py`

```python
"""
Task Panel — Task selection and management
"""

import os
import sys
from typing import Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTreeWidget, QTreeWidgetItem,
    QLabel, QPushButton, QGroupBox, QTextEdit, QSplitter, QMenu
)
from PySide6.QtCore import Signal, Qt
from PySide6.QtGui import QFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from agents.task_config import TaskRegistry


class TaskPanel(QWidget):
    """
    Panel for selecting and viewing task details.
    """
    
    task_selected = Signal(str)  # task_name
    task_double_clicked = Signal(str)  # task_name for running
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
        self._load_tasks()
        
    def _setup_ui(self):
        """Setup the task panel UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Header
        header = QLabel("Available Tasks")
        header.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(header)
        
        # Splitter for tree and details
        splitter = QSplitter(Qt.Vertical)
        
        # Task tree
        self.task_tree = QTreeWidget()
        self.task_tree.setHeaderHidden(True)
        self.task_tree.setRootIsDecorated(False)
        self.task_tree.itemSelectionChanged.connect(self._on_selection_changed)
        self.task_tree.itemDoubleClicked.connect(self._on_double_click)
        self.task_tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.task_tree.customContextMenuRequested.connect(self._show_context_menu)
        
        splitter.addWidget(self.task_tree)
        
        # Task details
        details_group = QGroupBox("Task Details")
        details_layout = QVBoxLayout(details_group)
        
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        self.details_text.setMinimumHeight(150)
        details_layout.addWidget(self.details_text)
        
        splitter.addWidget(details_group)
        
        splitter.setSizes([200, 150])
        layout.addWidget(splitter)
        
        # Action buttons
        btn_layout = QHBoxLayout()
        
        self.run_btn = QPushButton("▶ Run Task")
        self.run_btn.clicked.connect(self._run_selected)
        btn_layout.addWidget(self.run_btn)
        
        refresh_btn = QPushButton("↻ Refresh")
        refresh_btn.clicked.connect(self.refresh)
        btn_layout.addWidget(refresh_btn)
        
        layout.addLayout(btn_layout)
        
    def _load_tasks(self):
        """Load tasks from registry."""
        self.task_tree.clear()
        
        # Import tasks to register them
        try:
            from agents.tasks import text_task, img_desc_task, cta_task, audience_task, headline_task
        except ImportError:
            pass
        
        tasks = TaskRegistry.all()
        
        # Group by category (simple grouping)
        pipeline_tasks = ["text", "img_desc", "cta", "audience"]
        other_tasks = []
        
        for name in tasks:
            if name in pipeline_tasks:
                continue
            other_tasks.append(name)
        
        # Add pipeline tasks
        pipeline_item = QTreeWidgetItem(["📋 Pipeline Tasks"])
        pipeline_item.setExpanded(True)
        font = pipeline_item.font(0)
        font.setBold(True)
        pipeline_item.setFont(0, font)
        
        for name in pipeline_tasks:
            if name in tasks:
                task = tasks[name]
                item = QTreeWidgetItem([f"  {name}"])
                item.setData(0, Qt.UserRole, name)
                item.setToolTip(0, f"Columns: {', '.join(task.output_columns)}")
                pipeline_item.addChild(item)
                
        self.task_tree.addTopLevelItem(pipeline_item)
        
        # Add other tasks
        if other_tasks:
            other_item = QTreeWidgetItem(["📦 Other Tasks"])
            other_item.setExpanded(True)
            font = other_item.font(0)
            font.setBold(True)
            other_item.setFont(0, font)
            
            for name in other_tasks:
                task = tasks[name]
                item = QTreeWidgetItem([f"  {name}"])
                item.setData(0, Qt.UserRole, name)
                item.setToolTip(0, f"Columns: {', '.join(task.output_columns)}")
                other_item.addChild(item)
                
            self.task_tree.addTopLevelItem(other_item)
            
        # Expand all
        self.task_tree.expandAll()
        
    def _on_selection_changed(self):
        """Handle task selection."""
        task_name = self.get_selected_task()
        if task_name:
            self._show_task_details(task_name)
            self.task_selected.emit(task_name)
            
    def _on_double_click(self, item: QTreeWidgetItem, column: int):
        """Handle double click to run task."""
        task_name = item.data(0, Qt.UserRole)
        if task_name:
            self.task_double_clicked.emit(task_name)
            
    def _show_context_menu(self, pos):
        """Show context menu."""
        item = self.task_tree.itemAt(pos)
        if not item:
            return
            
        task_name = item.data(0, Qt.UserRole)
        if not task_name:
            return
            
        menu = QMenu(self)
        
        run_action = menu.addAction("▶ Run Task")
        run_action.triggered.connect(lambda: self.task_double_clicked.emit(task_name))
        
        menu.addSeparator()
        
        details_action = menu.addAction("View Details")
        details_action.triggered.connect(lambda: self._show_task_details(task_name))
        
        menu.exec(self.task_tree.mapToGlobal(pos))
        
    def _show_task_details(self, task_name: str):
        """Display task details."""
        task = TaskRegistry.get(task_name)
        if not task:
            self.details_text.setPlainText("Task not found.")
            return
            
        details = f"""<h3>{task.name.upper()}</h3>
<b>Output Columns:</b><br/>
{', '.join(task.output_columns)}<br/><br/>

<b>Primary Column:</b> {task.primary_column}<br/>
<b>Min Length:</b> {task.min_length} chars<br/>
<b>Deduplication:</b> {'Yes' if task.deduplicate else 'No'}<br/><br/>

<b>System Prompt:</b><br/>
<pre style="font-size: 11px; white-space: pre-wrap;">{task.system_prompt[:500]}{'...' if len(task.system_prompt) > 500 else ''}</pre>
"""
        self.details_text.setHtml(details)
        
    def _run_selected(self):
        """Run the selected task."""
        task_name = self.get_selected_task()
        if task_name:
            self.task_double_clicked.emit(task_name)
            
    def get_selected_task(self) -> Optional[str]:
        """Get currently selected task name."""
        items = self.task_tree.selectedItems()
        if not items:
            return None
        return items[0].data(0, Qt.UserRole)
        
    def refresh(self):
        """Refresh task list."""
        self._load_tasks()
```

---

## File 7: `gui/panels/execution_panel.py`

```python
"""
Execution Panel — Real-time progress and batch monitoring
"""

from datetime import datetime
from typing import Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QProgressBar, QTableWidget, QTableWidgetItem, QHeaderView,
    QTextEdit, QSplitter, QFrame
)
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QColor


class ExecutionPanel(QWidget):
    """
    Panel showing real-time execution progress and statistics.
    """
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_task = None
        self._setup_ui()
        
    def _setup_ui(self):
        """Setup execution panel UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # Header
        header_layout = QHBoxLayout()
        
        self.task_label = QLabel("No Task Selected")
        self.task_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        header_layout.addWidget(self.task_label)
        
        header_layout.addStretch()
        
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("font-size: 14px; color: #888;")
        header_layout.addWidget(self.status_label)
        
        layout.addLayout(header_layout)
        
        # Progress section
        progress_group = QGroupBox("Progress")
        progress_layout = QVBoxLayout(progress_group)
        
        # Overall progress
        overall_layout = QHBoxLayout()
        overall_layout.addWidget(QLabel("Overall:"))
        
        self.overall_progress = QProgressBar()
        self.overall_progress.setMinimum(0)
        self.overall_progress.setMaximum(100)
        self.overall_progress.setValue(0)
        self.overall_progress.setTextVisible(True)
        self.overall_progress.setFormat("%p% (%v/%m)")
        overall_layout.addWidget(self.overall_progress)
        
        self.overall_label = QLabel("0/0")
        overall_layout.addWidget(self.overall_label)
        
        progress_layout.addLayout(overall_layout)
        
        # Batch progress
        batch_layout = QHBoxLayout()
        batch_layout.addWidget(QLabel("Batch:"))
        
        self.batch_progress = QProgressBar()
        self.batch_progress.setMinimum(0)
        self.batch_progress.setMaximum(100)
        self.batch_progress.setValue(0)
        self.batch_progress.setFormat("Batch %v/%m")
        batch_layout.addWidget(self.batch_progress)
        
        self.batch_label = QLabel("0/0")
        batch_layout.addWidget(self.batch_label)
        
        progress_layout.addLayout(batch_layout)
        
        layout.addWidget(progress_group)
        
        # Statistics
        stats_group = QGroupBox("Statistics")
        stats_layout = QHBoxLayout(stats_group)
        
        # Create stat cards
        self.stat_cards = {}
        stats = [
            ("Rows Processed", "rows_processed", "0"),
            ("Filled", "filled", "0"),
            ("Gaps", "gaps", "0"),
            ("API Calls", "api_calls", "0"),
            ("Elapsed", "elapsed", "0:00"),
            ("ETA", "eta", "-"),
        ]
        
        for label, key, default in stats:
            card = self._create_stat_card(label, default)
            self.stat_cards[key] = card
            stats_layout.addWidget(card)
            
        layout.addWidget(stats_group)
        
        # Splitter for batch table and activity
        splitter = QSplitter(Qt.Vertical)
        
        # Batch results table
        batch_group = QGroupBox("Batch Results")
        batch_table_layout = QVBoxLayout(batch_group)
        
        self.batch_table = QTableWidget()
        self.batch_table.setColumnCount(5)
        self.batch_table.setHorizontalHeaderLabels([
            "Batch", "Status", "Filled", "Time", "Rate"
        ])
        self.batch_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.batch_table.setAlternatingRowColors(True)
        
        batch_table_layout.addWidget(self.batch_table)
        splitter.addWidget(batch_group)
        
        # Activity log
        activity_group = QGroupBox("Activity")
        activity_layout = QVBoxLayout(activity_group)
        
        self.activity_log = QTextEdit()
        self.activity_log.setReadOnly(True)
        self.activity_log.setMaximumHeight(150)
        
        activity_layout.addWidget(self.activity_log)
        splitter.addWidget(activity_group)
        
        splitter.setSizes([300, 150])
        layout.addWidget(splitter)
        
    def _create_stat_card(self, label: str, value: str) -> QFrame:
        """Create a statistics card widget."""
        card = QFrame()
        card.setObjectName("statCard")
        card.setStyleSheet("""
            QFrame#statCard {
                background-color: #2d2d2d;
                border-radius: 8px;
                padding: 10px;
            }
        """)
        
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 5, 10, 5)
        
        value_label = QLabel(value)
        value_label.setObjectName("statValue")
        value_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #4CAF50;")
        value_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(value_label)
        
        name_label = QLabel(label)
        name_label.setStyleSheet("font-size: 11px; color: #888;")
        name_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(name_label)
        
        # Store value label reference
        card.value_label = value_label
        
        return card
        
    def set_task(self, task_name: str):
        """Set current task."""
        self.current_task = task_name
        self.task_label.setText(f"Task: {task_name.upper()}")
        self.reset()
        
    def reset(self):
        """Reset all progress indicators."""
        self.overall_progress.setValue(0)
        self.batch_progress.setValue(0)
        self.overall_label.setText("0/0")
        self.batch_label.setText("0/0")
        self.batch_table.setRowCount(0)
        self.activity_log.clear()
        self.status_label.setText("Ready")
        
        for key, card in self.stat_cards.items():
            card.value_label.setText("0" if key != "eta" else "-")
            
    @Slot(int, int, str)
    def update_progress(self, current: int, total: int, message: str = ""):
        """Update progress indicators."""
        if total > 0:
            pct = int((current / total) * 100)
            self.overall_progress.setMaximum(total)
            self.overall_progress.setValue(current)
            self.overall_label.setText(f"{current}/{total}")
            
        if message:
            self.status_label.setText(message)
            
        # Update stats
        self.stat_cards["rows_processed"].value_label.setText(str(current))
        
    def add_batch_result(self, batch_num: int, total_batches: int, 
                         elapsed: float, filled: int):
        """Add a batch result to the table."""
        row = self.batch_table.rowCount()
        self.batch_table.insertRow(row)
        
        # Batch number
        self.batch_table.setItem(row, 0, QTableWidgetItem(f"{batch_num}/{total_batches}"))
        
        # Status
        status_item = QTableWidgetItem("✓ Complete")
        status_item.setForeground(QColor("#4CAF50"))
        self.batch_table.setItem(row, 1, status_item)
        
        # Filled count
        self.batch_table.setItem(row, 2, QTableWidgetItem(str(filled)))
        
        # Time
        self.batch_table.setItem(row, 3, QTableWidgetItem(f"{elapsed:.1f}s"))
        
        # Rate
        rate = filled / elapsed if elapsed > 0 else 0
        self.batch_table.setItem(row, 4, QTableWidgetItem(f"{rate:.1f}/s"))
        
        # Update batch progress
        self.batch_progress.setMaximum(total_batches)
        self.batch_progress.setValue(batch_num)
        self.batch_label.setText(f"{batch_num}/{total_batches}")
        
        # Scroll to latest
        self.batch_table.scrollToBottom()
        
        # Log activity
        self.log_activity(f"Batch {batch_num}/{total_batches} completed: {filled} rows in {elapsed:.1f}s")
        
    def mark_task_complete(self, task_name: str):
        """Mark task as complete."""
        self.status_label.setText("✓ Complete")
        self.status_label.setStyleSheet("font-size: 14px; color: #4CAF50;")
        self.log_activity(f"Task '{task_name}' completed!")
        
    def update_stats(self, stats: dict):
        """Update statistics display."""
        for key, value in stats.items():
            if key in self.stat_cards:
                self.stat_cards[key].value_label.setText(str(value))
                
    def log_activity(self, message: str):
        """Add message to activity log."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.activity_log.append(f"[{timestamp}] {message}")
```

---

## File 8: `gui/panels/log_panel.py`

```python
"""
Log Panel — Detailed logging with filtering
"""

from datetime import datetime
from typing import List

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTextEdit, QPushButton,
    QComboBox, QLineEdit, QLabel, QFileDialog
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCharFormat, QColor, QFont


class LogPanel(QWidget):
    """
    Advanced log viewer with filtering and export.
    """
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._log_entries: List[dict] = []
        self._setup_ui()
        
    def _setup_ui(self):
        """Setup log panel UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Toolbar
        toolbar = QHBoxLayout()
        
        # Filter by level
        toolbar.addWidget(QLabel("Level:"))
        self.level_filter = QComboBox()
        self.level_filter.addItems(["All", "Info", "Success", "Warning", "Error"])
        self.level_filter.currentTextChanged.connect(self._apply_filter)
        toolbar.addWidget(self.level_filter)
        
        # Search
        toolbar.addWidget(QLabel("Search:"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search logs...")
        self.search_edit.textChanged.connect(self._apply_filter)
        toolbar.addWidget(self.search_edit)
        
        toolbar.addStretch()
        
        # Actions
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self.clear)
        toolbar.addWidget(clear_btn)
        
        export_btn = QPushButton("Export")
        export_btn.clicked.connect(self._export_logs)
        toolbar.addWidget(export_btn)
        
        layout.addLayout(toolbar)
        
        # Log viewer
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", 10))
        layout.addWidget(self.log_view)
        
        # Status bar
        self.status_label = QLabel("0 entries")
        layout.addWidget(self.status_label)
        
    def log_info(self, message: str):
        """Log info message."""
        self._add_log("INFO", message, "#2196F3")
        
    def log_success(self, message: str):
        """Log success message."""
        self._add_log("SUCCESS", message, "#4CAF50")
        
    def log_warning(self, message: str):
        """Log warning message."""
        self._add_log("WARNING", message, "#FF9800")
        
    def log_error(self, message: str):
        """Log error message."""
        self._add_log("ERROR", message, "#F44336")
        
    def _add_log(self, level: str, message: str, color: str):
        """Add log entry."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        entry = {
            "timestamp": timestamp,
            "level": level,
            "message": message,
            "color": color,
        }
        self._log_entries.append(entry)
        
        # Check filter
        if self._should_show(entry):
            self._append_entry(entry)
            
        self._update_status()
        
    def _append_entry(self, entry: dict):
        """Append entry to view."""
        html = f'<span style="color:#888;">[{entry["timestamp"]}]</span> '
        html += f'<span style="color:{entry["color"]}; font-weight:bold;">[{entry["level"]}]</span> '
        html += f'<span style="color:#ccc;">{entry["message"]}</span>'
        
        self.log_view.append(html)
        
    def _should_show(self, entry: dict) -> bool:
        """Check if entry should be shown with current filters."""
        # Level filter
        level_filter = self.level_filter.currentText()
        if level_filter != "All" and entry["level"].upper() != level_filter.upper():
            return False
            
        # Search filter
        search = self.search_edit.text().lower()
        if search and search not in entry["message"].lower():
            return False
            
        return True
        
    def _apply_filter(self):
        """Apply current filters to log view."""
        self.log_view.clear()
        
        for entry in self._log_entries:
            if self._should_show(entry):
                self._append_entry(entry)
                
    def _update_status(self):
        """Update status label."""
        total = len(self._log_entries)
        visible = sum(1 for e in self._log_entries if self._should_show(e))
        
        if visible != total:
            self.status_label.setText(f"{visible}/{total} entries")
        else:
            self.status_label.setText(f"{total} entries")
            
    def clear(self):
        """Clear all logs."""
        self._log_entries.clear()
        self.log_view.clear()
        self._update_status()
        
    def _export_logs(self):
        """Export logs to file."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Logs",
            f"logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "Text Files (*.txt);;All Files (*)"
        )
        
        if path:
            with open(path, 'w') as f:
                for entry in self._log_entries:
                    f.write(f"[{entry['timestamp']}] [{entry['level']}] {entry['message']}\n")
```

---

## File 9: `gui/panels/dataset_panel.py`

```python
"""
Dataset Panel — Dataset viewer and editor
"""

import os
import glob
from datetime import datetime
from typing import Optional

import pandas as pd

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QTableView, QTreeWidget, QTreeWidgetItem, QGroupBox,
    QLabel, QPushButton, QFileDialog, QHeaderView,
    QAbstractItemView, QMenu, QLineEdit, QComboBox
)
from PySide6.QtCore import Qt, Signal, QAbstractTableModel, QModelIndex
from PySide6.QtGui import QColor

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config import OUTPUT_DIR


class PandasModel(QAbstractTableModel):
    """Table model for pandas DataFrame."""
    
    def __init__(self, df: pd.DataFrame = None, parent=None):
        super().__init__(parent)
        self._df = df if df is not None else pd.DataFrame()
        
    def rowCount(self, parent=QModelIndex()):
        return len(self._df)
        
    def columnCount(self, parent=QModelIndex()):
        return len(self._df.columns)
        
    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
            
        if role == Qt.DisplayRole:
            value = self._df.iloc[index.row(), index.column()]
            if pd.isna(value):
                return ""
            return str(value)[:200]  # Truncate long values
            
        elif role == Qt.ToolTipRole:
            value = self._df.iloc[index.row(), index.column()]
            if pd.isna(value):
                return "Empty"
            return str(value)
            
        elif role == Qt.BackgroundRole:
            value = self._df.iloc[index.row(), index.column()]
            if pd.isna(value) or (isinstance(value, str) and len(value.strip()) == 0):
                return QColor(60, 40, 40)  # Highlight empty cells
                
        return None
        
    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            if orientation == Qt.Horizontal:
                return self._df.columns[section]
            else:
                return section + 1
        return None
        
    def setDataFrame(self, df: pd.DataFrame):
        self.beginResetModel()
        self._df = df
        self.endResetModel()
        
    def getDataFrame(self) -> pd.DataFrame:
        return self._df


class DatasetPanel(QWidget):
    """
    Panel for viewing and managing datasets.
    """
    
    dataset_loaded = Signal(str, int, int)  # path, rows, cols
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_path: Optional[str] = None
        self._model = PandasModel()
        self._setup_ui()
        self.refresh_file_list()
        
    def _setup_ui(self):
        """Setup dataset panel UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Splitter for file list and table
        splitter = QSplitter(Qt.Horizontal)
        
        # Left side - file list
        file_widget = QWidget()
        file_layout = QVBoxLayout(file_widget)
        file_layout.setContentsMargins(0, 0, 0, 0)
        
        file_header = QHBoxLayout()
        file_header.addWidget(QLabel("Files"))
        
        refresh_btn = QPushButton("↻")
        refresh_btn.setMaximumWidth(30)
        refresh_btn.clicked.connect(self.refresh_file_list)
        file_header.addWidget(refresh_btn)
        
        file_layout.addLayout(file_header)
        
        self.file_tree = QTreeWidget()
        self.file_tree.setHeaderHidden(True)
        self.file_tree.itemClicked.connect(self._on_file_selected)
        self.file_tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.file_tree.customContextMenuRequested.connect(self._show_file_context_menu)
        file_layout.addWidget(self.file_tree)
        
        splitter.addWidget(file_widget)
        
        # Right side - table view
        table_widget = QWidget()
        table_layout = QVBoxLayout(table_widget)
        table_layout.setContentsMargins(0, 0, 0, 0)
        
        # Table toolbar
        table_toolbar = QHBoxLayout()
        
        self.path_label = QLabel("No file loaded")
        self.path_label.setStyleSheet("font-style: italic; color: #888;")
        table_toolbar.addWidget(self.path_label)
        
        table_toolbar.addStretch()
        
        # Column filter
        table_toolbar.addWidget(QLabel("Column:"))
        self.column_filter = QComboBox()
        self.column_filter.addItem("All Columns")
        self.column_filter.currentTextChanged.connect(self._filter_columns)
        table_toolbar.addWidget(self.column_filter)
        
        # Search
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search...")
        self.search_edit.setMaximumWidth(200)
        self.search_edit.textChanged.connect(self._search_data)
        table_toolbar.addWidget(self.search_edit)
        
        table_layout.addLayout(table_toolbar)
        
        # Table view
        self.table_view = QTableView()
        self.table_view.setModel(self._model)
        self.table_view.setAlternatingRowColors(True)
        self.table_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_view.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table_view.horizontalHeader().setStretchLastSection(True)
        
        table_layout.addWidget(self.table_view)
        
        # Stats
        self.stats_label = QLabel("Rows: 0 | Columns: 0")
        table_layout.addWidget(self.stats_label)
        
        splitter.addWidget(table_widget)
        
        splitter.setSizes([200, 600])
        layout.addWidget(splitter)
        
    def refresh_file_list(self):
        """Refresh the file list."""
        self.file_tree.clear()
        
        if not os.path.exists(OUTPUT_DIR):
            return
            
        # Get all CSV files
        csv_files = glob.glob(os.path.join(OUTPUT_DIR, "*.csv"))
        
        # Sort by modification time
        csv_files.sort(key=os.path.getmtime, reverse=True)
        
        # Group by type
        datasets = []
        progress = []
        skeletons = []
        
        for filepath in csv_files:
            basename = os.path.basename(filepath)
            if basename.startswith("_progress"):
                progress.append(filepath)
            elif "skeleton" in basename.lower():
                skeletons.append(filepath)
            else:
                datasets.append(filepath)
                
        # Add to tree
        if datasets:
            datasets_item = QTreeWidgetItem(["📊 Datasets"])
            datasets_item.setExpanded(True)
            for path in datasets:
                self._add_file_item(datasets_item, path)
            self.file_tree.addTopLevelItem(datasets_item)
            
        if skeletons:
            skeleton_item = QTreeWidgetItem(["🦴 Skeletons"])
            for path in skeletons:
                self._add_file_item(skeleton_item, path)
            self.file_tree.addTopLevelItem(skeleton_item)
            
        if progress:
            progress_item = QTreeWidgetItem(["⏳ Progress"])
            for path in progress:
                self._add_file_item(progress_item, path)
            self.file_tree.addTopLevelItem(progress_item)
            
    def _add_file_item(self, parent: QTreeWidgetItem, filepath: str):
        """Add file item to tree."""
        basename = os.path.basename(filepath)
        stat = os.stat(filepath)
        size_kb = stat.st_size / 1024
        mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%m/%d %H:%M")
        
        item = QTreeWidgetItem([f"{basename} ({size_kb:.0f}KB, {mtime})"])
        item.setData(0, Qt.UserRole, filepath)
        item.setToolTip(0, filepath)
        parent.addChild(item)
        
    def _on_file_selected(self, item: QTreeWidgetItem, column: int):
        """Handle file selection."""
        path = item.data(0, Qt.UserRole)
        if path and os.path.exists(path):
            self.load_csv(path)
            
    def _show_file_context_menu(self, pos):
        """Show context menu for file."""
        item = self.file_tree.itemAt(pos)
        if not item:
            return
            
        path = item.data(0, Qt.UserRole)
        if not path:
            return
            
        menu = QMenu(self)
        
        load_action = menu.addAction("Load")
        load_action.triggered.connect(lambda: self.load_csv(path))
        
        menu.addSeparator()
        
        delete_action = menu.addAction("Delete")
        delete_action.triggered.connect(lambda: self._delete_file(path))
        
        menu.exec(self.file_tree.mapToGlobal(pos))
        
    def load_csv(self, path: str):
        """Load CSV file into table."""
        try:
            df = pd.read_csv(path)
            self._model.setDataFrame(df)
            self._current_path = path
            
            # Update UI
            self.path_label.setText(os.path.basename(path))
            self.stats_label.setText(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
            
            # Update column filter
            self.column_filter.clear()
            self.column_filter.addItem("All Columns")
            self.column_filter.addItems(df.columns.tolist())
            
            # Emit signal
            self.dataset_loaded.emit(path, len(df), len(df.columns))
            
        except Exception as e:
            self.path_label.setText(f"Error: {e}")
            
    def _filter_columns(self, column: str):
        """Filter to show specific column."""
        # This would hide/show columns - simplified here
        pass
        
    def _search_data(self, text: str):
        """Search in data."""
        # Simplified search - would implement proper filtering
        pass
        
    def _delete_file(self, path: str):
        """Delete file."""
        try:
            os.remove(path)
            self.refresh_file_list()
        except Exception as e:
            print(f"Failed to delete: {e}")
            
    def get_current_csv_path(self) -> Optional[str]:
        """Get current CSV path."""
        return self._current_path
        
    def get_dataframe(self) -> Optional[pd.DataFrame]:
        """Get current dataframe."""
        df = self._model.getDataFrame()
        return df if not df.empty else None
        
    def clear(self):
        """Clear current dataset."""
        self._model.setDataFrame(pd.DataFrame())
        self._current_path = None
        self.path_label.setText("No file loaded")
        self.stats_label.setText("Rows: 0 | Columns: 0")
        
    def refresh(self):
        """Refresh everything."""
        self.refresh_file_list()
        if self._current_path and os.path.exists(self._current_path):
            self.load_csv(self._current_path)
```

---

## File 10: `gui/workers/pipeline_worker.py`

```python
"""
Pipeline Worker — Background thread for running pipeline
"""

import os
import sys
import time
from typing import List, Optional, Dict, Any

from PySide6.QtCore import QThread, Signal, QMutex, QWaitCondition

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


class PipelineWorker(QThread):
    """
    Worker thread for running pipeline tasks.
    """
    
    # Signals
    progress_updated = Signal(int, int, str)  # current, total, message
    batch_completed = Signal(int, int, float, int)  # batch_num, total, elapsed, filled
    task_completed = Signal(str, int, float, str)  # task_name, rows, elapsed, output_path
    log_message = Signal(str, str)  # level, message
    error_occurred = Signal(str)  # error message
    
    def __init__(
        self,
        task_names: List[str],
        input_csv: Optional[str],
        config: Dict[str, Any],
        force_restart: bool = False,
        parent=None
    ):
        super().__init__(parent)
        
        self.task_names = task_names
        self.input_csv = input_csv
        self.config = config
        self.force_restart = force_restart
        
        # Control flags
        self._stop_requested = False
        self._pause_requested = False
        self._mutex = QMutex()
        self._pause_condition = QWaitCondition()
        
    def run(self):
        """Main worker thread execution."""
        try:
            # Import here to avoid circular imports
            from pipeline.orchestrator import DatasetPipeline
            from agents.task_config import TaskRegistry
            
            # Create pipeline with custom callback wrapper
            pipeline = DatasetPipeline(verbose=False)
            
            # Monkey-patch display methods to emit signals
            original_display = pipeline.display
            
            def log_wrapper(msg, **kwargs):
                self.log_message.emit("info", msg)
                
            def success_wrapper(msg):
                self.log_message.emit("success", msg)
                
            def error_wrapper(msg):
                self.log_message.emit("error", msg)
                
            def warning_wrapper(msg):
                self.log_message.emit("warning", msg)
                
            pipeline.display.log = log_wrapper
            pipeline.display.success = success_wrapper
            pipeline.display.error = error_wrapper
            pipeline.display.warning = warning_wrapper
            
            # Run tasks
            for task_name in self.task_names:
                if self._stop_requested:
                    break
                    
                self._check_pause()
                
                self.log_message.emit("info", f"Starting task: {task_name}")
                
                task = TaskRegistry.get(task_name)
                if not task:
                    self.error_occurred.emit(f"Unknown task: {task_name}")
                    continue
                    
                start_time = time.time()
                
                # Run task
                df = pipeline.run_task(
                    task_name,
                    input_csv=self.input_csv,
                    force_restart=self.force_restart
                )
                
                elapsed = time.time() - start_time
                
                if df.empty:
                    self.error_occurred.emit(f"Task '{task_name}' failed")
                else:
                    # Find output file
                    output_path = self._get_latest_output(task_name)
                    
                    self.task_completed.emit(
                        task_name,
                        len(df),
                        elapsed,
                        output_path or ""
                    )
                    
                    # Use this output as input for next task
                    if output_path:
                        self.input_csv = output_path
                        
        except Exception as e:
            import traceback
            self.error_occurred.emit(f"{e}\n{traceback.format_exc()}")
            
    def _check_pause(self):
        """Check and handle pause."""
        self._mutex.lock()
        while self._pause_requested and not self._stop_requested:
            self._pause_condition.wait(self._mutex)
        self._mutex.unlock()
        
    def _get_latest_output(self, task_name: str) -> Optional[str]:
        """Get the most recent output file for a task."""
        from config import OUTPUT_DIR
        import glob
        
        pattern = os.path.join(OUTPUT_DIR, f"dataset_{task_name}_*.csv")
        files = glob.glob(pattern)
        
        if files:
            return max(files, key=os.path.getmtime)
        return None
        
    def pause(self):
        """Pause execution."""
        self._mutex.lock()
        self._pause_requested = True
        self._mutex.unlock()
        
    def resume(self):
        """Resume execution."""
        self._mutex.lock()
        self._pause_requested = False
        self._pause_condition.wakeAll()
        self._mutex.unlock()
        
    def stop(self):
        """Stop execution."""
        self._mutex.lock()
        self._stop_requested = True
        self._pause_requested = False
        self._pause_condition.wakeAll()
        self._mutex.unlock()
```

---

## File 11: `gui/styles/__init__.py`

```python
"""
GUI Styles Package
"""

import os


def load_stylesheet(theme: str = "dark") -> str:
    """Load stylesheet for given theme."""
    style_dir = os.path.dirname(__file__)
    style_file = os.path.join(style_dir, f"{theme}_theme.qss")
    
    if os.path.exists(style_file):
        with open(style_file, 'r') as f:
            return f.read()
    
    # Return default dark theme
    return get_default_dark_theme()


def get_default_dark_theme() -> str:
    """Get default dark theme stylesheet."""
    return """
/* ═══════════════════════════════════════════════════════════════
   DARK THEME STYLESHEET
   ═══════════════════════════════════════════════════════════════ */

/* Global */
QWidget {
    background-color: #1e1e1e;
    color: #cccccc;
    font-family: "Segoe UI", sans-serif;
    font-size: 12px;
}

QMainWindow {
    background-color: #1e1e1e;
}

/* Menu Bar */
QMenuBar {
    background-color: #2d2d2d;
    border-bottom: 1px solid #3d3d3d;
    padding: 2px;
}

QMenuBar::item {
    padding: 5px 10px;
    background: transparent;
}

QMenuBar::item:selected {
    background: #3d3d3d;
}

QMenu {
    background-color: #2d2d2d;
    border: 1px solid #3d3d3d;
}

QMenu::item {
    padding: 5px 30px 5px 20px;
}

QMenu::item:selected {
    background-color: #094771;
}

QMenu::separator {
    height: 1px;
    background: #3d3d3d;
    margin: 5px 10px;
}

/* Tool Bar */
QToolBar {
    background-color: #2d2d2d;
    border-bottom: 1px solid #3d3d3d;
    padding: 5px;
    spacing: 5px;
}

QToolBar::separator {
    width: 1px;
    background: #3d3d3d;
    margin: 0 5px;
}

/* Buttons */
QPushButton {
    background-color: #3d3d3d;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 6px 16px;
    min-width: 80px;
}

QPushButton:hover {
    background-color: #4d4d4d;
    border-color: #666666;
}

QPushButton:pressed {
    background-color: #2d2d2d;
}

QPushButton:disabled {
    background-color: #2d2d2d;
    color: #666666;
    border-color: #3d3d3d;
}

QPushButton#runButton {
    background-color: #2e7d32;
    border-color: #388e3c;
    color: white;
}

QPushButton#runButton:hover {
    background-color: #388e3c;
}

QPushButton#runFullButton {
    background-color: #1565c0;
    border-color: #1976d2;
    color: white;
}

QPushButton#runFullButton:hover {
    background-color: #1976d2;
}

QPushButton#stopButton {
    background-color: #c62828;
    border-color: #d32f2f;
    color: white;
}

QPushButton#stopButton:hover {
    background-color: #d32f2f;
}

QPushButton#pauseButton {
    background-color: #f57c00;
    border-color: #ff9800;
    color: white;
}

/* Input Fields */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #3d3d3d;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 5px;
    selection-background-color: #094771;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #007acc;
}

QComboBox::drop-down {
    border: none;
    padding-right: 10px;
}

QComboBox QAbstractItemView {
    background-color: #2d2d2d;
    border: 1px solid #3d3d3d;
    selection-background-color: #094771;
}

/* Checkbox */
QCheckBox {
    spacing: 8px;
}

QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border-radius: 3px;
    border: 1px solid #555555;
    background: #3d3d3d;
}

QCheckBox::indicator:checked {
    background: #007acc;
    border-color: #007acc;
}

/* Group Box */
QGroupBox {
    border: 1px solid #3d3d3d;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 10px;
    font-weight: bold;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #888888;
}

/* Tab Widget */
QTabWidget::pane {
    border: 1px solid #3d3d3d;
    border-radius: 4px;
}

QTabBar::tab {
    background: #2d2d2d;
    border: 1px solid #3d3d3d;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 8px 16px;
    margin-right: 2px;
}

QTabBar::tab:selected {
    background: #1e1e1e;
    border-bottom: 2px solid #007acc;
}

QTabBar::tab:hover:!selected {
    background: #3d3d3d;
}

/* Dock Widget */
QDockWidget {
    titlebar-close-icon: url(close.png);
    titlebar-normal-icon: url(float.png);
}

QDockWidget::title {
    background: #2d2d2d;
    padding: 8px;
    border-bottom: 1px solid #3d3d3d;
}

QDockWidget::close-button, QDockWidget::float-button {
    background: transparent;
    border: none;
    padding: 0px;
}

/* Scroll Bar */
QScrollBar:vertical {
    background: #1e1e1e;
    width: 12px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #4d4d4d;
    border-radius: 6px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover {
    background: #5d5d5d;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QScrollBar:horizontal {
    background: #1e1e1e;
    height: 12px;
    margin: 0;
}

QScrollBar::handle:horizontal {
    background: #4d4d4d;
    border-radius: 6px;
    min-width: 30px;
}

/* Progress Bar */
QProgressBar {
    background-color: #2d2d2d;
    border: 1px solid #3d3d3d;
    border-radius: 4px;
    text-align: center;
    height: 20px;
}

QProgressBar::chunk {
    background-color: #007acc;
    border-radius: 3px;
}

/* Table View */
QTableView {
    background-color: #1e1e1e;
    alternate-background-color: #252525;
    gridline-color: #3d3d3d;
    selection-background-color: #094771;
    border: 1px solid #3d3d3d;
}

QTableView::item {
    padding: 5px;
}

QHeaderView::section {
    background-color: #2d2d2d;
    border: none;
    border-right: 1px solid #3d3d3d;
    border-bottom: 1px solid #3d3d3d;
    padding: 5px;
    font-weight: bold;
}

/* Tree View */
QTreeWidget, QTreeView {
    background-color: #1e1e1e;
    alternate-background-color: #252525;
    border: 1px solid #3d3d3d;
}

QTreeWidget::item, QTreeView::item {
    padding: 5px;
}

QTreeWidget::item:selected, QTreeView::item:selected {
    background-color: #094771;
}

QTreeWidget::item:hover, QTreeView::item:hover {
    background-color: #2d2d2d;
}

/* Text Edit */
QTextEdit, QPlainTextEdit {
    background-color: #1e1e1e;
    border: 1px solid #3d3d3d;
    border-radius: 4px;
    selection-background-color: #094771;
}

/* Status Bar */
QStatusBar {
    background-color: #007acc;
    color: white;
}

QStatusBar::item {
    border: none;
}

/* Splitter */
QSplitter::handle {
    background: #3d3d3d;
}

QSplitter::handle:horizontal {
    width: 2px;
}

QSplitter::handle:vertical {
    height: 2px;
}

/* Labels */
QLabel#statusIndicator {
    font-size: 14px;
    font-weight: bold;
    padding: 5px 10px;
}

QLabel#statusModelLabel, QLabel#statusRowsLabel, QLabel#statusApiLabel {
    padding: 0 10px;
    border-left: 1px solid rgba(255,255,255,0.3);
}

/* Stat Card */
QFrame#statCard {
    background-color: #2d2d2d;
    border: 1px solid #3d3d3d;
    border-radius: 8px;
    min-width: 100px;
}
"""
```

---

## File 12: `gui/dialogs/__init__.py`

```python
"""GUI Dialogs Package"""

from .settings_dialog import SettingsDialog
from .profile_dialog import ProfileDialog

__all__ = ["SettingsDialog", "ProfileDialog"]
```

---

## File 13: `gui/dialogs/settings_dialog.py`

```python
"""
Settings Dialog — Advanced configuration editor
"""

from typing import Dict, Any

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTabWidget,
    QWidget, QFormLayout, QLineEdit, QSpinBox, QDoubleSpinBox,
    QCheckBox, QComboBox, QPushButton, QDialogButtonBox,
    QGroupBox, QTextEdit, QLabel
)
from PySide6.QtCore import Qt


class SettingsDialog(QDialog):
    """
    Advanced settings dialog with tabbed interface.
    """
    
    def __init__(self, config: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.config = config.copy()
        self._setup_ui()
        self._load_config()
        
    def _setup_ui(self):
        """Setup dialog UI."""
        self.setWindowTitle("Settings")
        self.setMinimumSize(600, 500)
        
        layout = QVBoxLayout(self)
        
        # Tab widget
        tabs = QTabWidget()
        
        # API tab
        api_tab = QWidget()
        api_layout = QFormLayout(api_tab)
        
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        api_layout.addRow("API Key:", self.api_key_edit)
        
        self.base_url_edit = QLineEdit()
        api_layout.addRow("Base URL:", self.base_url_edit)
        
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(10, 300)
        api_layout.addRow("Timeout (s):", self.timeout_spin)
        
        tabs.addTab(api_tab, "API")
        
        # Generation tab
        gen_tab = QWidget()
        gen_layout = QFormLayout(gen_tab)
        
        self.batch_size_spin = QSpinBox()
        self.batch_size_spin.setRange(1, 100)
        gen_layout.addRow("Batch Size:", self.batch_size_spin)
        
        self.max_retries_spin = QSpinBox()
        self.max_retries_spin.setRange(1, 10)
        gen_layout.addRow("Max Retries:", self.max_retries_spin)
        
        self.delay_spin = QDoubleSpinBox()
        self.delay_spin.setRange(0, 30)
        gen_layout.addRow("Batch Delay (s):", self.delay_spin)
        
        tabs.addTab(gen_tab, "Generation")
        
        # Logging tab
        log_tab = QWidget()
        log_layout = QFormLayout(log_tab)
        
        self.log_responses_check = QCheckBox("Log API Responses")
        log_layout.addRow("", self.log_responses_check)
        
        self.log_dir_edit = QLineEdit()
        log_layout.addRow("Log Directory:", self.log_dir_edit)
        
        tabs.addTab(log_tab, "Logging")
        
        layout.addWidget(tabs)
        
        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
    def _load_config(self):
        """Load config into UI."""
        self.api_key_edit.setText(self.config.get("api_key", ""))
        self.batch_size_spin.setValue(self.config.get("batch_size", 30))
        self.max_retries_spin.setValue(self.config.get("max_retries", 3))
        self.delay_spin.setValue(self.config.get("batch_delay", 2.0))
        self.log_responses_check.setChecked(self.config.get("log_responses", True))
        self.log_dir_edit.setText(self.config.get("log_dir", "api_logs"))
        
    def get_config(self) -> Dict[str, Any]:
        """Get updated config."""
        self.config["api_key"] = self.api_key_edit.text()
        self.config["batch_size"] = self.batch_size_spin.value()
        self.config["max_retries"] = self.max_retries_spin.value()
        self.config["batch_delay"] = self.delay_spin.value()
        self.config["log_responses"] = self.log_responses_check.isChecked()
        self.config["log_dir"] = self.log_dir_edit.text()
        return self.config
```

---

## File 14: `gui/dialogs/profile_dialog.py`

```python
"""
Profile Dialog — Model profile editor
"""

import json
from typing import Dict, Any

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QStackedWidget, QWidget, QFormLayout, QLineEdit, QDoubleSpinBox,
    QSpinBox, QCheckBox, QComboBox, QPushButton, QGroupBox,
    QMessageBox
)
from PySide6.QtCore import Qt

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config import MODEL_PROFILES


class ProfileDialog(QDialog):
    """
    Dialog for viewing and editing model profiles.
    """
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.profiles = {k: v.copy() for k, v in MODEL_PROFILES.items()}
        self._setup_ui()
        self._load_profiles()
        
    def _setup_ui(self):
        """Setup dialog UI."""
        self.setWindowTitle("Model Profiles")
        self.setMinimumSize(800, 600)
        
        layout = QHBoxLayout(self)
        
        # Left side - profile list
        left_layout = QVBoxLayout()
        
        self.profile_list = QListWidget()
        self.profile_list.currentItemChanged.connect(self._on_profile_selected)
        left_layout.addWidget(self.profile_list)
        
        # Profile actions
        btn_layout = QHBoxLayout()
        
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._add_profile)
        btn_layout.addWidget(add_btn)
        
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_profile)
        btn_layout.addWidget(remove_btn)
        
        left_layout.addLayout(btn_layout)
        
        layout.addLayout(left_layout, 1)
        
        # Right side - profile editor
        self.editor_widget = QWidget()
        editor_layout = QFormLayout(self.editor_widget)
        
        self.name_edit = QLineEdit()
        self.name_edit.setReadOnly(True)
        editor_layout.addRow("Profile Name:", self.name_edit)
        
        self.model_edit = QLineEdit()
        editor_layout.addRow("Model Name:", self.model_edit)
        
        self.api_type_combo = QComboBox()
        self.api_type_combo.addItems(["chat", "responses"])
        editor_layout.addRow("API Type:", self.api_type_combo)
        
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0, 2)
        self.temp_spin.setSingleStep(0.1)
        editor_layout.addRow("Temperature:", self.temp_spin)
        
        self.top_p_spin = QDoubleSpinBox()
        self.top_p_spin.setRange(0, 1)
        self.top_p_spin.setSingleStep(0.05)
        editor_layout.addRow("Top P:", self.top_p_spin)
        
        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(100, 32000)
        editor_layout.addRow("Max Tokens:", self.max_tokens_spin)
        
        self.stream_check = QCheckBox()
        editor_layout.addRow("Stream:", self.stream_check)
        
        self.thinking_check = QCheckBox()
        editor_layout.addRow("Thinking:", self.thinking_check)
        
        self.thinking_style_combo = QComboBox()
        self.thinking_style_combo.addItems(["none", "standard", "glm", "responses"])
        editor_layout.addRow("Thinking Style:", self.thinking_style_combo)
        
        layout.addWidget(self.editor_widget, 2)
        
        # Dialog buttons
        btn_box_layout = QVBoxLayout()
        
        save_btn = QPushButton("Save Changes")
        save_btn.clicked.connect(self._save_current)
        btn_box_layout.addWidget(save_btn)
        
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_box_layout.addWidget(close_btn)
        
        btn_box_layout.addStretch()
        
        layout.addLayout(btn_box_layout)
        
    def _load_profiles(self):
        """Load profiles into list."""
        self.profile_list.clear()
        for name in self.profiles:
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, name)
            self.profile_list.addItem(item)
            
        if self.profile_list.count() > 0:
            self.profile_list.setCurrentRow(0)
            
    def _on_profile_selected(self, current, previous):
        """Handle profile selection."""
        if not current:
            return
            
        name = current.data(Qt.UserRole)
        profile = self.profiles.get(name, {})
        
        self.name_edit.setText(name)
        self.model_edit.setText(profile.get("model_name", ""))
        self.api_type_combo.setCurrentText(profile.get("api_type", "chat"))
        self.temp_spin.setValue(profile.get("temperature", 0.7))
        self.top_p_spin.setValue(profile.get("top_p", 0.9))
        self.max_tokens_spin.setValue(profile.get("max_tokens", 4096))
        self.stream_check.setChecked(profile.get("stream", True))
        self.thinking_check.setChecked(profile.get("thinking", False))
        self.thinking_style_combo.setCurrentText(profile.get("thinking_style", "none"))
        
    def _save_current(self):
        """Save current profile."""
        current = self.profile_list.currentItem()
        if not current:
            return
            
        name = current.data(Qt.UserRole)
        
        self.profiles[name] = {
            "model_name": self.model_edit.text(),
            "api_type": self.api_type_combo.currentText(),
            "temperature": self.temp_spin.value(),
            "top_p": self.top_p_spin.value(),
            "max_tokens": self.max_tokens_spin.value(),
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "stream": self.stream_check.isChecked(),
            "thinking": self.thinking_check.isChecked(),
            "thinking_style": self.thinking_style_combo.currentText(),
        }
        
        QMessageBox.information(self, "Saved", f"Profile '{name}' saved.")
        
    def _add_profile(self):
        """Add new profile."""
        from PySide6.QtWidgets import QInputDialog
        
        name, ok = QInputDialog.getText(self, "New Profile", "Profile name:")
        if ok and name:
            if name in self.profiles:
                QMessageBox.warning(self, "Exists", "Profile already exists.")
                return
                
            self.profiles[name] = {
                "model_name": "",
                "api_type": "chat",
                "temperature": 0.7,
                "top_p": 0.9,
                "max_tokens": 4096,
                "stream": True,
                "thinking": False,
                "thinking_style": "none",
            }
            
            self._load_profiles()
            
    def _remove_profile(self):
        """Remove selected profile."""
        current = self.profile_list.currentItem()
        if not current:
            return
            
        name = current.data(Qt.UserRole)
        
        reply = QMessageBox.question(
            self, "Confirm",
            f"Remove profile '{name}'?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            del self.profiles[name]
            self._load_profiles()
```

---

## Running the GUI

```bash
# Install dependencies
pip install PySide6 pandas

# Run the GUI
python run_gui.py
```

---

