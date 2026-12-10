@echo off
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
    pip install -r src\requirements.txt -q
    echo Настройка завершена!
    echo.
) else (
    call venv\Scripts\activate.bat
    pip install -r src\requirements.txt -q >nul 2>&1
)

:: 4. Читаем настройки браузера из config.ini
set "CHROME_PATH=C:\Program Files\Google\Chrome\Application\chrome.exe"
set "PROFILE_DIR=C:\ChromeBotProfile"
set "DEBUG_PORT=9222"

if exist "config.ini" (
    for /f "usebackq tokens=1,* delims==" %%A in ("config.ini") do (
        if /i "%%A"=="chrome_path" set "CHROME_PATH=%%B"
        if /i "%%A"=="profile_dir" set "PROFILE_DIR=%%B"
        if /i "%%A"=="debug_port" set "DEBUG_PORT=%%B"
    )
)

:: 5. Проверка и запуск Chrome с профилем бота
netstat -ano | findstr ":%DEBUG_PORT% " >nul
if %errorlevel% neq 0 (
    if not exist "%PROFILE_DIR%" (
        echo Открываю Chrome — авторизуйтесь в Битрикс24, затем закройте окно и перезапустите start.bat.
        start "" "%CHROME_PATH%" --remote-debugging-port=%DEBUG_PORT% --user-data-dir="%PROFILE_DIR%"
        pause
        exit /b 0
    )
    start "" "%CHROME_PATH%" --headless=new --remote-debugging-port=%DEBUG_PORT% --user-data-dir="%PROFILE_DIR%"
    timeout /t 3 /nobreak >nul
)

:: 6. Запуск главной программы из папки src
python src\main_checker.py
echo.
pause
