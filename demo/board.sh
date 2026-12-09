#!/usr/bin/env bash
# Manage the demonstrator on the board over the USB cable (ADB), from the laptop.
#
#   bash demo/board.sh start      # start the server (if it is not running); then open http://localhost:8000
#   bash demo/board.sh stop       # stop it
#   bash demo/board.sh restart
#   bash demo/board.sh status     # server, models in memory, free memory, time since the board started
#   bash demo/board.sh log        # last lines of server.log; `log -f` follows it (Ctrl+C to leave)
#   bash demo/board.sh shell      # a shell on the board (exit to leave)
#
# The server does not start by itself when the board is powered on: after unplugging it, run `start` again.
# ADB is the binary in $ADB, else `adb`, else ~/.local/opt/platform-tools/adb.
set -euo pipefail
adb=${ADB:-$(command -v adb || echo "$HOME/.local/opt/platform-tools/adb")}
"$adb" get-state > /dev/null 2>&1 || {
  echo "la placa no aparece por USB: desenchufa el cable, espera 10 s y vuelve a enchufarlo"; exit 1; }
on_board() { "$adb" shell "cd ~/nutrition-demo && $1"; }
running='pgrep -f "^python3 server.py"'
forward() { "$adb" forward tcp:8000 tcp:8000 > /dev/null; }

case ${1:-status} in
  start)
    on_board "$running > /dev/null && echo 'ya estaba arrancado' || { setsid nohup ./run.sh > server.log 2>&1 < /dev/null &
      for i in \$(seq 90); do grep -q 'Uvicorn running' server.log && break; sleep 1; done; tail -1 server.log; }"
    forward
    echo "abre http://localhost:8000 en el portátil, o http://192.168.4.1:8000 en la WiFi uno-q";;
  stop)
    on_board "kill \$($running) 2>/dev/null && echo parado || echo 'no estaba arrancado'";;
  restart)
    bash "$0" stop; sleep 2; bash "$0" start;;
  status)
    on_board "echo \"placa encendida desde hace \$(uptime -p | sed 's/up //')\"; free -m | awk '/Mem/ {print \"memoria libre: \" \$7 \" MB de \" \$2}'
      $running > /dev/null && echo 'servidor: arrancado' || echo 'servidor: parado'"
    forward
    curl -s --max-time 5 localhost:8000/api/info | python3 -c '
import json, sys
models = json.load(sys.stdin)["models"]
print("modelos en memoria:", ", ".join(m["name"] for m in models if m["loaded"]) or "ninguno")' 2>/dev/null || true;;
  log)
    on_board "tail -n 30 ${2:-} server.log";;
  shell)
    "$adb" shell;;
  *)
    echo "uso: bash demo/board.sh start | stop | restart | status | log [-f] | shell"; exit 1;;
esac
