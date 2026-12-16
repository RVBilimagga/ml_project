@echo off
rem Open the PCB defect detection project in VS Code with its main files.
cd /d "%~dp0"
where code >nul 2>nul || (echo VS Code "code" command not found. In VS Code run: Shell Command: Install 'code' command in PATH & exit /b 1)
code . README.md rishith.md flowchart.md torch_fpn\train.py torch_fpn\evaluate.py torch_fpn\predict.py
