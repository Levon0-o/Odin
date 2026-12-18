"""Optional PySide6 desktop chat interface for ODIN JARVIS.

Run with: python -m odin.jarvis.desktop --checkpoint checkpoints/odin-0.pt
Install the optional UI dependency with: pip install -e ".[desktop]"
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path


def message_presentation(role: str) -> tuple[str, str]:
    """Return a fixed style name and label for a transcript message role."""
    variants = {
        "YOU": ("UserBubble", "YOU"),
        "ODIN": ("AssistantBubble", "ODIN"),
        "SYSTEM": ("SystemBubble", "SYSTEM"),
        "ERROR": ("ErrorBubble", "ERROR"),
    }
    return variants.get(str(role).strip().upper(), ("SystemBubble", "SYSTEM"))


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
        from PySide6.QtCore import Qt, QThread, QTimer, Signal
        from PySide6.QtWidgets import (
            QApplication,
            QCheckBox,
            QFileDialog,
            QFrame,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QMainWindow,
            QPushButton,
            QScrollArea,
            QSizePolicy,
            QVBoxLayout,
            QWidget,
        )
    except ImportError as exc:
        raise SystemExit(
            'PySide6 is required for the desktop UI. Install it with: '
            'python -m pip install -e ".[desktop]"'
        ) from exc

    from odin.jarvis.providers.odin import OdinProvider
    from odin.jarvis.session import JarvisConversation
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
            self.setMinimumSize(980, 660)
            self.resize(1200, 780)
            self.provider: OdinProvider | None = None
            self.session: JarvisConversation | None = None
            self.loader: ModelLoader | None = None
            self.reply_worker: ReplyWorker | None = None
            self.memory_db = Path(args.memory_db)
            self._build_ui()
            self._apply_theme()
            self._append(
                "SYSTEM",
                "JARVIS workspace initialized. Attach an ODIN checkpoint to "
                "start a local conversation. Model capability depends on the "
                "checkpoint's training and evaluation.",
            )
            if args.checkpoint:
                self.checkpoint_edit.setText(args.checkpoint)

        def _build_ui(self) -> None:
            root = QWidget()
            root.setObjectName("AppRoot")
            layout = QHBoxLayout(root)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)

            sidebar = QFrame()
            sidebar.setObjectName("Sidebar")
            sidebar.setFixedWidth(286)
            side = QVBoxLayout(sidebar)
            side.setContentsMargins(22, 24, 22, 22)
            side.setSpacing(12)

            brand_row = QHBoxLayout()
            brand_mark = QLabel("O")
            brand_mark.setObjectName("BrandMark")
            brand_mark.setFixedSize(40, 40)
            brand_mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
            brand_text = QVBoxLayout()
            brand = QLabel("ODIN")
            brand.setObjectName("Brand")
            brand_subtitle = QLabel("PERSONAL INTELLIGENCE")
            brand_subtitle.setObjectName("BrandSubtitle")
            brand_text.addWidget(brand)
            brand_text.addWidget(brand_subtitle)
            brand_row.addWidget(brand_mark)
            brand_row.addLayout(brand_text, 1)
            side.addLayout(brand_row)

            build_label = QLabel("LOCAL SYSTEM  /  JARVIS")
            build_label.setObjectName("BuildLabel")
            side.addWidget(build_label)
            side.addSpacing(22)

            side.addWidget(self._section_label("SESSION"))
            self.new_chat_button = QPushButton("＋   New conversation")
            self.new_chat_button.setObjectName("NewChatButton")
            self.new_chat_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.new_chat_button.clicked.connect(self._new_conversation)
            side.addWidget(self.new_chat_button)
            side.addSpacing(18)

            side.addWidget(self._section_label("MODEL SOURCE"))
            model_card = QFrame()
            model_card.setObjectName("ModelCard")
            model_layout = QVBoxLayout(model_card)
            model_layout.setContentsMargins(14, 14, 14, 14)
            model_layout.setSpacing(10)

            card_heading = QHBoxLayout()
            card_title = QLabel("ODIN CHECKPOINT")
            card_title.setObjectName("CardTitle")
            self.model_indicator = QLabel("●")
            self.model_indicator.setObjectName("ModelIndicator")
            card_heading.addWidget(card_title)
            card_heading.addStretch(1)
            card_heading.addWidget(self.model_indicator)
            model_layout.addLayout(card_heading)

            self.checkpoint_edit = QLineEdit()
            self.checkpoint_edit.setObjectName("CheckpointEdit")
            self.checkpoint_edit.setPlaceholderText("Path to a local .pt file")
            model_layout.addWidget(self.checkpoint_edit)

            self.browse_button = QPushButton("Browse files")
            self.browse_button.setObjectName("BrowseButton")
            self.browse_button.clicked.connect(self._browse_checkpoint)
            model_layout.addWidget(self.browse_button)

            self.load_button = QPushButton("LOAD MODEL")
            self.load_button.setObjectName("PrimaryButton")
            self.load_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.load_button.clicked.connect(self._load_checkpoint)
            model_layout.addWidget(self.load_button)

            self.model_status = QLabel("NO CHECKPOINT LOADED")
            self.model_status.setObjectName("ModelStatus")
            self.model_status.setWordWrap(True)
            model_layout.addWidget(self.model_status)
            side.addWidget(model_card)

            side.addStretch(1)

            policy_card = QFrame()
            policy_card.setObjectName("PolicyCard")
            policy_layout = QVBoxLayout(policy_card)
            policy_layout.setContentsMargins(14, 14, 14, 14)
            policy_layout.setSpacing(7)
            policy_heading = QLabel("EXECUTION POLICY")
            policy_heading.setObjectName("CardTitle")
            local_only = QLabel("LOCAL INFERENCE ONLY")
            local_only.setObjectName("LocalLabel")
            policy_note = QLabel(
                "No hosted model provider. No automatic checkpoint downloads."
            )
            policy_note.setObjectName("PolicyNote")
            policy_note.setWordWrap(True)
            policy_layout.addWidget(policy_heading)
            policy_layout.addWidget(local_only)
            policy_layout.addWidget(policy_note)
            side.addWidget(policy_card)

            layout.addWidget(sidebar)

            main_panel = QWidget()
            main_panel.setObjectName("MainPanel")
            main_layout = QVBoxLayout(main_panel)
            main_layout.setContentsMargins(30, 25, 30, 22)
            main_layout.setSpacing(16)

            header = QHBoxLayout()
            title_col = QVBoxLayout()
            eyebrow = QLabel("WORKSPACE  /  LOCAL ASSISTANT")
            eyebrow.setObjectName("Eyebrow")
            title = QLabel("JARVIS")
            title.setObjectName("PageTitle")
            self.subtitle_label = QLabel(
                "A private interface to your independently trained ODIN model."
            )
            self.subtitle_label.setObjectName("PageSubtitle")
            title_col.addWidget(eyebrow)
            title_col.addWidget(title)
            title_col.addWidget(self.subtitle_label)
            header.addLayout(title_col, 1)

            self.runtime_status = QLabel("●  MODEL OFFLINE")
            self.runtime_status.setObjectName("RuntimeBadge")
            self.runtime_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
            header.addWidget(self.runtime_status, 0, Qt.AlignmentFlag.AlignVCenter)
            main_layout.addLayout(header)

            transcript_panel = QFrame()
            transcript_panel.setObjectName("TranscriptPanel")
            transcript_layout = QVBoxLayout(transcript_panel)
            transcript_layout.setContentsMargins(3, 3, 3, 3)
            transcript_layout.setSpacing(0)

            transcript_header = QHBoxLayout()
            transcript_header.setContentsMargins(18, 12, 18, 10)
            transcript_title = QLabel("CONVERSATION")
            transcript_title.setObjectName("Section")
            transcript_hint = QLabel("PRIVATE SESSION")
            transcript_hint.setObjectName("TranscriptHint")
            transcript_header.addWidget(transcript_title)
            transcript_header.addStretch(1)
            transcript_header.addWidget(transcript_hint)
            transcript_layout.addLayout(transcript_header)

            self.transcript_scroll = QScrollArea()
            self.transcript_scroll.setObjectName("TranscriptScroll")
            self.transcript_scroll.setWidgetResizable(True)
            self.transcript_scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.messages_host = QWidget()
            self.messages_host.setObjectName("MessagesHost")
            self.messages_layout = QVBoxLayout(self.messages_host)
            self.messages_layout.setContentsMargins(14, 8, 14, 14)
            self.messages_layout.setSpacing(5)
            self.messages_layout.addStretch(1)
            self.transcript_scroll.setWidget(self.messages_host)
            transcript_layout.addWidget(self.transcript_scroll, 1)
            main_layout.addWidget(transcript_panel, 1)

            composer_panel = QFrame()
            composer_panel.setObjectName("ComposerPanel")
            composer_layout = QVBoxLayout(composer_panel)
            composer_layout.setContentsMargins(14, 12, 14, 12)
            composer_layout.setSpacing(8)
            composer_heading = QHBoxLayout()
            input_label = QLabel("MESSAGE")
            input_label.setObjectName("Section")
            input_hint = QLabel("ENTER TO SEND")
            input_hint.setObjectName("TranscriptHint")
            composer_heading.addWidget(input_label)
            composer_heading.addStretch(1)
            composer_heading.addWidget(input_hint)
            composer_layout.addLayout(composer_heading)

            composer = QHBoxLayout()
            composer.setSpacing(10)
            self.message_edit = QLineEdit()
            self.message_edit.setObjectName("Composer")
            self.message_edit.setPlaceholderText(
                "Attach a checkpoint to start messaging ODIN…"
            )
            self.message_edit.returnPressed.connect(self._send)
            self.message_edit.setEnabled(False)
            self.send_button = QPushButton("SEND  ↑")
            self.send_button.setObjectName("PrimaryButton")
            self.send_button.setMinimumWidth(112)
            self.send_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.send_button.setEnabled(False)
            self.send_button.clicked.connect(self._send)
            composer.addWidget(self.message_edit, 1)
            composer.addWidget(self.send_button)
            composer_layout.addLayout(composer)
            main_layout.addWidget(composer_panel)

            footer = QHBoxLayout()
            self.memory_toggle = QCheckBox(
                "Save conversation history on this device"
            )
            self.memory_toggle.setObjectName("MemoryToggle")
            self.memory_toggle.setEnabled(False)
            self.memory_toggle.toggled.connect(self._toggle_memory)
            footer.addWidget(self.memory_toggle)
            footer.addStretch(1)
            privacy = QLabel("LOCAL SQLITE  ·  OFF BY DEFAULT")
            privacy.setObjectName("FooterNote")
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
                QMainWindow, QWidget#AppRoot {
                    background: #0a1118;
                    color: #e4edf3;
                    font-family: "Segoe UI";
                    font-size: 10pt;
                }
                QFrame#Sidebar {
                    background: #0e1720;
                    border-right: 1px solid #233441;
                }
                QWidget#MainPanel { background: #0a1118; }
                QLabel#BrandMark {
                    color: #0d171d;
                    background: #70d1bb;
                    border-radius: 10px;
                    font-size: 23pt;
                    font-weight: 800;
                }
                QLabel#Brand {
                    color: #edf4f7;
                    font-size: 19pt;
                    font-weight: 750;
                    letter-spacing: 2px;
                }
                QLabel#BrandSubtitle {
                    color: #8193a1;
                    font-size: 7pt;
                    font-weight: 700;
                    letter-spacing: 1px;
                }
                QLabel#BuildLabel {
                    color: #708391;
                    font-size: 8pt;
                    font-weight: 600;
                    letter-spacing: 1px;
                    padding-left: 2px;
                }
                QLabel#Section {
                    color: #7e919f;
                    font-size: 8pt;
                    font-weight: 750;
                    letter-spacing: 1.2px;
                }
                QLabel#Eyebrow {
                    color: #70cdb8;
                    font-size: 8pt;
                    font-weight: 750;
                    letter-spacing: 1.4px;
                }
                QLabel#PageTitle {
                    color: #edf4f7;
                    font-size: 25pt;
                    font-weight: 700;
                }
                QLabel#PageSubtitle {
                    color: #8293a0;
                    font-size: 9pt;
                }
                QLabel#RuntimeBadge {
                    color: #9ab0bd;
                    background: #14212b;
                    border: 1px solid #2a3e4c;
                    border-radius: 12px;
                    padding: 9px 13px;
                    font-size: 8pt;
                    font-weight: 750;
                    letter-spacing: 0.5px;
                }
                QFrame#ModelCard, QFrame#PolicyCard {
                    background: #121e28;
                    border: 1px solid #263845;
                    border-radius: 11px;
                }
                QLabel#CardTitle {
                    color: #aab9c4;
                    font-size: 8pt;
                    font-weight: 750;
                    letter-spacing: 1px;
                }
                QLabel#ModelIndicator { color: #657783; font-size: 11pt; }
                QLabel#ModelStatus {
                    color: #9aabb6;
                    font-size: 8pt;
                    font-weight: 700;
                }
                QLabel#LocalLabel {
                    color: #73d0ba;
                    font-size: 8pt;
                    font-weight: 750;
                    letter-spacing: 0.7px;
                }
                QLabel#PolicyNote {
                    color: #80919e;
                    font-size: 8pt;
                }
                QFrame#TranscriptPanel, QFrame#ComposerPanel {
                    background: #0f1922;
                    border: 1px solid #253744;
                    border-radius: 13px;
                }
                QScrollArea#TranscriptScroll {
                    background: transparent;
                    border: none;
                }
                QWidget#MessagesHost { background: transparent; }
                QLabel#TranscriptHint, QLabel#FooterNote {
                    color: #71838f;
                    font-size: 8pt;
                    font-weight: 650;
                    letter-spacing: 0.5px;
                }
                QFrame#UserBubble {
                    background: #142a2a;
                    border: 1px solid #285047;
                    border-radius: 11px;
                }
                QFrame#AssistantBubble {
                    background: #152431;
                    border: 1px solid #304657;
                    border-radius: 11px;
                }
                QFrame#SystemBubble {
                    background: #171f27;
                    border: 1px solid #2a3640;
                    border-radius: 9px;
                }
                QFrame#ErrorBubble {
                    background: #2a1c1d;
                    border: 1px solid #5a3333;
                    border-radius: 9px;
                }
                QLabel#MessageRole {
                    color: #8496a5;
                    font-size: 8pt;
                    font-weight: 750;
                    letter-spacing: 1px;
                }
                QFrame#UserBubble QLabel#MessageRole { color: #72cdb8; }
                QFrame#AssistantBubble QLabel#MessageRole { color: #91b9d1; }
                QFrame#SystemBubble QLabel#MessageRole { color: #b6a879; }
                QFrame#ErrorBubble QLabel#MessageRole { color: #e19a8c; }
                QLabel#MessageBody {
                    color: #dce6ed;
                    font-size: 10pt;
                }
                QFrame#SystemBubble QLabel#MessageBody { color: #b9c5cd; }
                QFrame#ErrorBubble QLabel#MessageBody { color: #edc0b8; }
                QLineEdit {
                    color: #e4edf3;
                    background: #0c151d;
                    border: 1px solid #2a3d4a;
                    border-radius: 8px;
                    padding: 10px 11px;
                    selection-background-color: #285c56;
                }
                QLineEdit:focus {
                    border: 1px solid #529d8d;
                    background: #101c25;
                }
                QLineEdit:disabled {
                    color: #71818d;
                    background: #101820;
                    border-color: #202f39;
                }
                QPushButton {
                    color: #dce6ed;
                    background: #1b2a35;
                    border: 1px solid #304451;
                    border-radius: 8px;
                    padding: 10px 12px;
                    font-weight: 650;
                }
                QPushButton:hover {
                    background: #263b48;
                    border-color: #476475;
                }
                QPushButton:disabled {
                    color: #697984;
                    background: #17212a;
                    border-color: #26343d;
                }
                QPushButton#NewChatButton {
                    color: #dce6ed;
                    background: #17252f;
                    border-color: #2b3d49;
                    text-align: left;
                    padding: 11px 13px;
                }
                QPushButton#BrowseButton {
                    color: #9fb0bb;
                    background: #17242e;
                }
                QPushButton#PrimaryButton {
                    color: #071712;
                    background: #70d1bb;
                    border: 1px solid #70d1bb;
                    font-weight: 800;
                    letter-spacing: 0.4px;
                }
                QPushButton#PrimaryButton:hover {
                    background: #8be0cc;
                    border-color: #8be0cc;
                }
                QPushButton#PrimaryButton:disabled {
                    color: #71827e;
                    background: #263a38;
                    border-color: #304742;
                }
                QCheckBox#MemoryToggle {
                    color: #aab9c3;
                    spacing: 9px;
                    font-size: 9pt;
                }
                QCheckBox#MemoryToggle::indicator {
                    width: 15px;
                    height: 15px;
                    border: 1px solid #50616d;
                    border-radius: 4px;
                    background: #0d161e;
                }
                QCheckBox#MemoryToggle::indicator:checked {
                    background: #70d1bb;
                    border-color: #70d1bb;
                }
                """
            )

        def _clear_transcript(self) -> None:
            while self.messages_layout.count():
                item = self.messages_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
            self.messages_layout.addStretch(1)

        def _append(self, role: str, content: str) -> None:
            bubble_name, label_text = message_presentation(role)
            row = QWidget()
            row.setObjectName("MessageRow")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(4, 5, 4, 5)
            row_layout.setSpacing(0)

            bubble = QFrame()
            bubble.setObjectName(bubble_name)
            maximum_width = 760 if bubble_name == "UserBubble" else 860
            if bubble_name in {"SystemBubble", "ErrorBubble"}:
                maximum_width = 980
            bubble.setMaximumWidth(maximum_width)
            bubble.setSizePolicy(
                QSizePolicy.Policy.Preferred,
                QSizePolicy.Policy.Minimum,
            )
            bubble_layout = QVBoxLayout(bubble)
            bubble_layout.setContentsMargins(14, 10, 14, 11)
            bubble_layout.setSpacing(6)

            role_label = QLabel(label_text)
            role_label.setObjectName("MessageRole")
            body_label = QLabel(str(content).strip())
            body_label.setObjectName("MessageBody")
            body_label.setTextFormat(Qt.TextFormat.PlainText)
            body_label.setWordWrap(True)
            body_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            body_label.setMaximumWidth(maximum_width - 30)
            bubble_layout.addWidget(role_label)
            bubble_layout.addWidget(body_label)

            if bubble_name == "UserBubble":
                row_layout.addStretch(1)
                row_layout.addWidget(bubble, 0, Qt.AlignmentFlag.AlignRight)
            else:
                row_layout.addWidget(bubble, 0, Qt.AlignmentFlag.AlignLeft)
                row_layout.addStretch(1)

            if self.messages_layout.count():
                last = self.messages_layout.takeAt(self.messages_layout.count() - 1)
                del last
            self.messages_layout.addWidget(row)
            self.messages_layout.addStretch(1)
            scrollbar = self.transcript_scroll.verticalScrollBar()
            QTimer.singleShot(0, lambda bar=scrollbar: bar.setValue(bar.maximum()))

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
                self._append("ERROR", f"Checkpoint does not exist: {checkpoint}")
                return

            self.load_button.setEnabled(False)
            self.browse_button.setEnabled(False)
            self.model_status.setText("LOADING CHECKPOINT…")
            self.model_indicator.setStyleSheet("color: #d4b56d;")
            self.runtime_status.setText("●  INITIALIZING MODEL")
            loader = ModelLoader(checkpoint, args.device)
            self.loader = loader
            loader.loaded.connect(self._model_loaded)
            loader.failed.connect(self._model_failed)
            loader.finished.connect(self._loader_finished)
            loader.finished.connect(loader.deleteLater)
            loader.start()

        def _model_loaded(self, provider: OdinProvider) -> None:
            if self.session is not None:
                self.session.close()
                self.memory_toggle.blockSignals(True)
                self.memory_toggle.setChecked(False)
                self.memory_toggle.blockSignals(False)
            self._clear_transcript()
            self.provider = provider
            self.session = JarvisConversation(provider)
            self.model_status.setText(f"READY  ·  {provider.model_id}")
            self.model_indicator.setStyleSheet("color: #70d1bb;")
            self.runtime_status.setText("●  ODIN ONLINE")
            self.subtitle_label.setText(
                f"Connected to {provider.model_id}  ·  {provider.device}"
            )
            self.message_edit.setPlaceholderText("Message ODIN…")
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
                self.model_indicator.setStyleSheet("color: #d98b81;")
                self.runtime_status.setText("●  MODEL OFFLINE")
            else:
                self.model_status.setText("LOAD FAILED  ·  PREVIOUS MODEL READY")
                self.model_indicator.setStyleSheet("color: #70d1bb;")
                self.runtime_status.setText("●  ODIN ONLINE")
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
            self.runtime_status.setText("●  GENERATING")
            worker = ReplyWorker(self.session, prompt)
            self.reply_worker = worker
            worker.completed.connect(self._reply_completed)
            worker.failed.connect(self._reply_failed)
            worker.finished.connect(self._reply_finished)
            worker.finished.connect(worker.deleteLater)
            worker.start()

        def _reply_completed(self, reply: object) -> None:
            self._append("ODIN", reply.content)
            self.runtime_status.setText("●  ODIN ONLINE")

        def _reply_failed(self, error: str) -> None:
            self._append("ERROR", error)
            self.runtime_status.setText("●  REQUEST FAILED")

        def _reply_finished(self) -> None:
            self.reply_worker = None
            self._set_busy(False)

        def _set_busy(self, busy: bool) -> None:
            self.message_edit.setEnabled(not busy and self.session is not None)
            self.send_button.setEnabled(not busy and self.session is not None)
            self.new_chat_button.setEnabled(not busy)
            self.memory_toggle.setEnabled(not busy and self.session is not None)
            self.load_button.setEnabled(not busy and self.loader is None)
            self.browse_button.setEnabled(not busy and self.loader is None)

        def _new_conversation(self) -> None:
            if self.session is None or self.reply_worker is not None:
                return
            self.session.clear()
            self._clear_transcript()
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
                        f"Local history enabled  ·  {self.memory_db}",
                    )
                else:
                    self.session.disable_memory()
                    self._append(
                        "SYSTEM",
                        "Local history disabled. Previously saved chats remain.",
                    )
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
                self.runtime_status.setText("●  WAIT FOR CURRENT TASK")
                event.ignore()
                return
            if self.session is not None:
                self.session.close()
            event.accept()

    application = QApplication([])
    application.setApplicationName("ODIN JARVIS")
    application.setStyle("Fusion")
    window = JarvisWindow()
    window.show()
    return int(application.exec())


if __name__ == "__main__":
    raise SystemExit(main())
