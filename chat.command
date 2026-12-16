#!/bin/zsh
cd "$(dirname "$0")"
printf '\033]0;muri chat\007'
exec .venv/bin/python scripts/chat.py
