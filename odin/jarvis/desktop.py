"""Optional PySide6 desktop chat interface for ODIN JARVIS.

Run with: python -m odin.jarvis.desktop --checkpoint checkpoints/odin-0.pt
Install the optional UI dependency with: pip install -e ".[desktop]"
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from odin.jarvis.providers.odin import OdinProvider
from odin.jarvis.session import JarvisConversation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Open the local ODIN JARVIS desktop chat."
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/odin-0.pt",
        help="Path to a checkpoint produced by ODIN.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device. The default selects CUDA when available.",
    )
    parser.add_argument(
        "--memory-db",
        default="data/odin_memory.sqlite3",
        help="Local SQLite path used only after memory is explicitly enabled.",
    )
    args = parser.parse_args(argv)

    try:
        from PySide6.QtCore import QThread, Signal
        from PySide6.QtWidgets import (
            QApplication,
            QCheckBox,
            QFileDialog,
            QFrame,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QMainWindow,
            QPlainTextEdit,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )
    except ImportError as exc:
        raise SystemExit(
            'PySide6 is required for the desktop UI. Install it with: '
            'python -m pip install -e ".[desktop]"'
        ) from exc

    from odin.memory import ConversationStore

    class ModelLoader(QThread):
        loaded = Signal(object)
        failed = Signal(str)

        def __init__(self, checkpoint: Path, device: str) -> None:
            super().__init__()
            self.checkpoint = checkpoint
            self.device = device

        def run(self) -> None:
            try:
                provider = OdinProvider(
                    self.checkpoint,
                    device=self.device,
                )
            except Exception as exc:
                self.failed.emit(str(exc))
            else:
                self.loaded.emit(provider)

    class ReplyWorker(QThread):
        completed = Signal(object)
        failed = Signal(str)

        def __init__(
            self,
            session: JarvisConversation,
            prompt: str,
        ) -> None:
            super().__init__()
            self.session = session
            self.prompt = prompt

        def run(self) -> None:
            try:
                reply = asyncio.run(self.session.send(self.prompt, timeout=180.0))
            except Exception as exc:
                self.failed.emit(str(exc))
            else:
                self.completed.emit(reply)

    class JarvisWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("ODIN | JARVIS")
            self.setMinimumSize(900, 620)
            self.resize(1120, 740)
            self.provider: OdinProvider | None = None
            self.session: JarvisConversation | None = None
            self.loader: ModelLoader | None = None
            self.reply_worker: ReplyWorker | None = None
            self.memory_db = Path(args.memory_db)
            self._build_ui()
            self._apply_theme()
            self._append(
                "SYSTEM",
                "JARVIS desktop is ready. Load an ODIN checkpoint to begin. "
                "The current model's response quality depends on its training.",
            )
            if args.checkpoint:
                self.checkpoint_edit.setText(args.checkpoint)

        def _build_ui(self) -> None:
            root = QWidget()
            layout = QHBoxLayout(root)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)

            sidebar = QFrame()
            sidebar.setObjectName("Sidebar")
            sidebar.setFixedWidth(270)
            side = QVBoxLayout(sidebar)
            side.setContentsMargins(22, 24, 22, 22)
            side.setSpacing(12)

            brand = QLabel("ODIN")
            brand.setObjectName("Brand")
            subtitle = QLabel("JARVIS DESKTOP")
            subtitle.setObjectName("Muted")
            side.addWidget(brand)
            side.addWidget(subtitle)
            side.addSpacing(22)

            self.new_chat_button = QPushButton("＋   New conversation")
            self.new_chat_button.setObjectName("Secondary")
            self.new_chat_button.clicked.connect(self._new_conversation)
            side.addWidget(self.new_chat_button)

            side.addSpacing(18)
            side.addWidget(self._section_label("MODEL CHECKPOINT"))
            self.checkpoint_edit = QLineEdit()
            self.checkpoint_edit.setPlaceholderText("checkpoints/odin-0.pt")
            side.addWidget(self.checkpoint_edit)

            browse_row = QHBoxLayout()
            self.browse_button = QPushButton("Browse")
            self.browse_button.clicked.connect(self._browse_checkpoint)
            self.load_button = QPushButton("Load ODIN")
            self.load_button.setObjectName("Primary")
            self.load_button.clicked.connect(self._load_checkpoint)
            browse_row.addWidget(self.browse_button)
            browse_row.addWidget(self.load_button)
            side.addLayout(browse_row)

            self.model_status = QLabel("MODEL NOT LOADED")
            self.model_status.setObjectName("Status")
            self.model_status.setWordWrap(True)
            side.addWidget(self.model_status)
            side.addStretch(1)

            local_label = QLabel("LOCAL INFERENCE ONLY")
            local_label.setObjectName("LocalLabel")
            side.addWidget(local_label)
            side.addWidget(QLabel("No hosted model or cloud inference provider."))
            layout.addWidget(sidebar)

            main_panel = QWidget()
            main_layout = QVBoxLayout(main_panel)
            main_layout.setContentsMargins(28, 24, 28, 22)
            main_layout.setSpacing(14)

            header = QHBoxLayout()
            title_col = QVBoxLayout()
            title = QLabel("JARVIS")
            title.setObjectName("PageTitle")
            self.subtitle_label = QLabel("ODIN LOCAL ASSISTANT")
            self.subtitle_label.setObjectName("Muted")
            title_col.addWidget(title)
            title_col.addWidget(self.subtitle_label)
            header.addLayout(title_col)
            header.addStretch(1)
            self.runtime_status = QLabel("OFFLINE")
            self.runtime_status.setObjectName("Status")
            header.addWidget(self.runtime_status)
            main_layout.addLayout(header)

            self.transcript = QPlainTextEdit()
            self.transcript.setObjectName("Transcript")
            self.transcript.setReadOnly(True)
            self.transcript.setPlaceholderText("Conversation will appear here.")
            main_layout.addWidget(self.transcript, 1)

            composer = QHBoxLayout()
            self.message_edit = QLineEdit()
            self.message_edit.setObjectName("Composer")
            self.message_edit.setPlaceholderText("Message ODIN…")
            self.message_edit.returnPressed.connect(self._send)
            self.message_edit.setEnabled(False)
            self.send_button = QPushButton("Send")
            self.send_button.setObjectName("Primary")
            self.send_button.setEnabled(False)
            self.send_button.clicked.connect(self._send)
            composer.addWidget(self.message_edit, 1)
            composer.addWidget(self.send_button)
            main_layout.addLayout(composer)

            footer = QHBoxLayout()
            self.memory_toggle = QCheckBox("Save this conversation on this device")
            self.memory_toggle.setEnabled(False)
            self.memory_toggle.toggled.connect(self._toggle_memory)
            footer.addWidget(self.memory_toggle)
            footer.addStretch(1)
            privacy = QLabel("OFF by default · local SQLite only")
            privacy.setObjectName("Muted")
            footer.addWidget(privacy)
            main_layout.addLayout(footer)

            layout.addWidget(main_panel, 1)
            self.setCentralWidget(root)

        @staticmethod
        def _section_label(text: str) -> QLabel:
            label = QLabel(text)
            label.setObjectName("Section")
            return label

        def _apply_theme(self) -> None:
            self.setStyleSheet(
                """
                QMainWindow, QWidget {
                    background: #10151b;
                    color: #e6edf3;
                    font-family: Segoe UI;
                    font-size: 10pt;
                }
                QFrame#Sidebar {
                    background: #151c24;
                    border-right: 1px solid #293541;
                }
                QLabel#Brand {
                    color: #e8f1f5;
                    font-size: 27pt;
                    font-weight: 700;
                    letter-spacing: 3px;
                }
                QLabel#PageTitle {
                    color: #edf4f7;
                    font-size: 20pt;
                    font-weight: 650;
                }
                QLabel#Muted { color: #82909c; font-size: 9pt; }
                QLabel#Section {
                    color: #8e9ba7;
                    font-size: 8pt;
                    font-weight: 700;
                    letter-spacing: 1px;
                }
                QLabel#Status {
                    color: #79d6c3;
                    font-size: 9pt;
                    font-weight: 700;
                }
                QLabel#LocalLabel {
                    color: #65cdb7;
                    font-size: 9pt;
                    font-weight: 700;
                    letter-spacing: 1px;
                }
                QLineEdit, QPlainTextEdit {
                    background: #0e141a;
                    border: 1px solid #2a3743;
                    border-radius: 7px;
                    padding: 10px;
                    selection-background-color: #256d68;
                }
                QPlainTextEdit#Transcript {
                    color: #d7e1e8;
                    font-family: Consolas;
                    font-size: 10pt;
                    padding: 14px;
                }
                QPushButton {
                    background: #263441;
                    color: #e6edf3;
                    border: 1px solid #344655;
                    border-radius: 7px;
                    padding: 9px 12px;
                    font-weight: 600;
                }
                QPushButton:hover { background: #314452; }
                QPushButton:disabled {
                    color: #6f7b85;
                    background: #1b242c;
                    border-color: #26313b;
                }
                QPushButton#Primary {
                    background: #176f65;
                    border-color: #238b7e;
                    color: white;
                }
                QPushButton#Primary:hover { background: #1c8377; }
                QPushButton#Secondary { text-align: left; }
                QCheckBox { color: #aab8c3; spacing: 8px; }
                QCheckBox::indicator {
                    width: 15px; height: 15px;
                    border: 1px solid #52616e;
                    border-radius: 3px;
                    background: #0e141a;
                }
                QCheckBox::indicator:checked {
                    background: #176f65;
                    border-color: #35a394;
                }
                """
            )

        def _append(self, role: str, content: str) -> None:
            self.transcript.appendPlainText(f"{role}\\n{content.strip()}\\n")

        def _browse_checkpoint(self) -> None:
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "Select an ODIN checkpoint",
                str(Path.cwd()),
                "ODIN checkpoints (*.pt);;All files (*)",
            )
            if selected:
                self.checkpoint_edit.setText(selected)

        def _load_checkpoint(self) -> None:
            if self.loader is not None or (
                self.reply_worker is not None and self.reply_worker.isRunning()
            ):
                return
            checkpoint = Path(self.checkpoint_edit.text().strip()).expanduser()
            if not checkpoint.is_file():
                self.model_status.setText("CHECKPOINT NOT FOUND")
                self._append("SYSTEM", f"Checkpoint does not exist: {checkpoint}")
                return

            self.load_button.setEnabled(False)
            self.browse_button.setEnabled(False)
            self.model_status.setText("LOADING CHECKPOINT…")
            self.runtime_status.setText("INITIALIZING")
            self.loader = ModelLoader(checkpoint, args.device)
            self.loader.loaded.connect(self._model_loaded)
            self.loader.failed.connect(self._model_failed)
            self.loader.finished.connect(self._loader_finished)
            self.loader.finished.connect(self.loader.deleteLater)
            self.loader.start()

        def _model_loaded(self, provider: OdinProvider) -> None:
            if self.session is not None:
                self.session.close()
                self.memory_toggle.blockSignals(True)
                self.memory_toggle.setChecked(False)
                self.memory_toggle.blockSignals(False)
                self.transcript.clear()
            self.provider = provider
            self.session = JarvisConversation(provider)
            self.model_status.setText(f"READY · {provider.model_id}")
            self.runtime_status.setText("ODIN ONLINE")
            self.message_edit.setEnabled(True)
            self.send_button.setEnabled(True)
            self.memory_toggle.setEnabled(True)
            self.message_edit.setFocus()
            self._append(
                "SYSTEM",
                f"Loaded {provider.model_id} on {provider.device}. "
                "Response quality is determined by this checkpoint.",
            )

        def _model_failed(self, error: str) -> None:
            if self.session is None:
                self.model_status.setText("MODEL LOAD FAILED")
                self.runtime_status.setText("OFFLINE")
            else:
                self.model_status.setText("LOAD FAILED · PREVIOUS MODEL READY")
                self.runtime_status.setText("ODIN ONLINE")
            self._append("ERROR", error)

        def _loader_finished(self) -> None:
            self.loader = None
            self.load_button.setEnabled(True)
            self.browse_button.setEnabled(True)

        def _send(self) -> None:
            if self.session is None or self.reply_worker is not None:
                return
            prompt = self.message_edit.text().strip()
            if not prompt:
                return
            self.message_edit.clear()
            self._append("YOU", prompt)
            self._set_busy(True)
            self.runtime_status.setText("GENERATING")
            worker = ReplyWorker(self.session, prompt)
            self.reply_worker = worker
            worker.completed.connect(self._reply_completed)
            worker.failed.connect(self._reply_failed)
            worker.finished.connect(self._reply_finished)
            worker.finished.connect(worker.deleteLater)
            worker.start()

        def _reply_completed(self, reply: object) -> None:
            self._append("ODIN", reply.content)
            self.runtime_status.setText(f"ODIN ONLINE · {reply.model}")

        def _reply_failed(self, error: str) -> None:
            self._append("ERROR", error)
            self.runtime_status.setText("REQUEST FAILED")

        def _reply_finished(self) -> None:
            self.reply_worker = None
            self._set_busy(False)

        def _set_busy(self, busy: bool) -> None:
            self.message_edit.setEnabled(not busy and self.session is not None)
            self.send_button.setEnabled(not busy and self.session is not None)
            self.new_chat_button.setEnabled(not busy)
            self.memory_toggle.setEnabled(not busy and self.session is not None)
            self.load_button.setEnabled(not busy and self.loader is None)

        def _new_conversation(self) -> None:
            if self.session is None or self.reply_worker is not None:
                return
            self.session.clear()
            self.transcript.clear()
            self._append("SYSTEM", "New conversation started.")

        def _toggle_memory(self, enabled: bool) -> None:
            if self.session is None:
                return
            try:
                if enabled:
                    store = ConversationStore(self.memory_db)
                    self.session.enable_memory(store)
                    self._append(
                        "SYSTEM",
                        f"Local history enabled · {self.memory_db}",
                    )
                else:
                    self.session.disable_memory()
                    self._append("SYSTEM", "Local history disabled. Saved chats remain.")
            except Exception as exc:
                self.memory_toggle.blockSignals(True)
                self.memory_toggle.setChecked(False)
                self.memory_toggle.blockSignals(False)
                self._append("ERROR", f"Could not change local history setting: {exc}")

        def closeEvent(self, event) -> None:
            if (
                (self.loader is not None and self.loader.isRunning())
                or (
                    self.reply_worker is not None
                    and self.reply_worker.isRunning()
                )
            ):
                self.runtime_status.setText("WAIT FOR CURRENT TASK")
                event.ignore()
                return
            if self.session is not None:
                self.session.close()
            event.accept()

    application = QApplication([])
    application.setApplicationName("ODIN JARVIS")
    window = JarvisWindow()
    window.show()
    return int(application.exec())


if __name__ == "__main__":
    raise SystemExit(main())
