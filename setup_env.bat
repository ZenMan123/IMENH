@echo off
rem Creates the .venv environment: Python 3.10 and the course library versions.
rem Run:   setup_env.bat
rem Then:  .venv\Scripts\python test.py     (test the trained weights nafnet.pt)
rem        .venv\Scripts\python train.py    (train again)
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
