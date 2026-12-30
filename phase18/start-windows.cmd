@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto installed
where py >nul 2>&1
if errorlevel 1 goto usepython
py -3.12 -m venv .venv
if not errorlevel 1 goto installed
:usepython
python -c "import sys; assert sys.version_info[:2]==(3,12) and sys.maxsize>2**32"
if errorlevel 1 goto needpython
python -m venv .venv
if errorlevel 1 goto fail
:installed
".venv\Scripts\python.exe" -c "import sys; assert sys.version_info[:2]==(3,12) and sys.maxsize>2**32"
if errorlevel 1 goto needpython
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --timeout 25 --retries 1 -r requirements.txt
if errorlevel 1 goto fail
set "dest=runs\demo-%RANDOM%-%RANDOM%"
".venv\Scripts\python.exe" -I run.py --out "%dest%"
if errorlevel 1 goto fail
start "" "%dest%\replay.html"
echo GO2_MINUTE_PASS   %dest%
popd
pause
exit /b 0
:needpython
echo Please install Python 3.12 x64 from python.org and try again.
:fail
echo Demo could not finish. Review the error above.
popd
pause
exit /b 1
