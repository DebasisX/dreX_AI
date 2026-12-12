#!/usr/bin/env bash
# Alias for chat_linux.bat (standard Linux .sh extension)
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/chat_linux.bat" "$@"
