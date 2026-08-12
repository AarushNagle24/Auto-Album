from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from image_sorter.config.settings import (
    DEVICE_AUTOMATIC,
    DEVICE_CPU,
    DEVICE_CUDA,
    NAMING_BALANCED,
    NAMING_DETAILED,
    NAMING_SIMPLE,
    SIMILARITY_HIGH,
    SIMILARITY_LOW,
    SIMILARITY_NORMAL,
    UNSORTED_CAUTION,
    UNSORTED_LENIENT,
    UNSORTED_NORMAL,
    AppSettings,
    torch_device_label,
)


class SettingsDialog(QDialog):
    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.settings = settings

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.model = QLineEdit(settings.model_name)
        self.device = QComboBox()
        self.device.addItems([DEVICE_AUTOMATIC, DEVICE_CPU, DEVICE_CUDA])
        self.device.setCurrentText(settings.device_mode)

        self.naming = QComboBox()
        self.naming.addItems([NAMING_SIMPLE, NAMING_BALANCED, NAMING_DETAILED])
        self.naming.setCurrentText(settings.naming_detail)

        self.similarity = QComboBox()
        self.similarity.addItems([SIMILARITY_LOW, SIMILARITY_NORMAL, SIMILARITY_HIGH])
        self.similarity.setCurrentText(settings.similarity_sensitivity)

        self.unsorted = QComboBox()
        self.unsorted.addItems([UNSORTED_LENIENT, UNSORTED_NORMAL, UNSORTED_CAUTION])
        self.unsorted.setCurrentText(settings.unsorted_sensitivity)

        form.addRow("AI Model", self.model)
        form.addRow("Device", self.device)
        form.addRow("Detected Device", QLabel(torch_device_label(settings.device_mode)))
        form.addRow("Naming Detail", self.naming)
        form.addRow("Similarity Sensitivity", self.similarity)
        form.addRow("Unsorted Sensitivity", self.unsorted)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout.addLayout(form)
        layout.addWidget(buttons)

    def updated_settings(self) -> AppSettings:
        return AppSettings(
            model_name=self.model.text().strip() or self.settings.model_name,
            device_mode=self.device.currentText(),
            naming_detail=self.naming.currentText(),
            similarity_sensitivity=self.similarity.currentText(),
            unsorted_sensitivity=self.unsorted.currentText(),
        )

