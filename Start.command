#!/bin/bash
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python3 jobscroll.py
echo
read -p "Press Return to close this window..."
