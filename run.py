import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
import download
import scan
import charts

print("Готово. Таблицы и графики находятся в results, примеры — в examples.")
