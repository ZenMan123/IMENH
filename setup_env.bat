@echo off
rem Создание окружения: Python 3.10 и версии библиотек как в курсе.
rem Запуск:  setup_env.bat
rem Затем:   .venv\Scripts\python test.py     (тест готовых весов nafnet.pt)
rem          .venv\Scripts\python train.py    (обучение заново)
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
