@echo off
mode con: cols=140
chcp 65001 >nul
cd /d "%~dp0"

:: 1. Проверка наличия Python в системе
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ОШИБКА] Python не найден в системе! Установите Python и поставьте галочку "Add to PATH".
    pause
    exit /b 1
)

:: 2. Создаём рабочие папки, если их ещё нет
if not exist "temp\dumps" mkdir "temp\dumps"
if not exist "temp\downloaded_images" mkdir "temp\downloaded_images"

:: 3. Первичная настройка окружения (только если нет папки venv)
if not exist "venv\Scripts\python.exe" (
    echo Первый запуск: настраиваю окружение и устанавливаю библиотеки...
    python -m venv venv
    call venv\Scripts\activate.bat
    python -m pip install --upgrade pip -q
    set "TORCH_URL=https://pytorch.org"
    set "TORCH_URL=%TORCH_URL%/whl/cpu"
    pip install torch --index-url %TORCH_URL%
    pip install -r src\requirements.txt -q
    echo Настройка завершена!
    echo.
) else (
    call venv\Scripts\activate.bat
    pip install -r src\requirements.txt -q >nul 2>&1
)

:: 4. Запуск главной программы из папки src (Chrome запустится автоматически из Python)
python src\main_checker.py
echo.
pause
