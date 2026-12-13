#!/bin/bash
# Watcher (runs on the Mac): wait until the remote run ends, download its result archive,
# then stop the Colab session whatever happened. Follows HANDOVER_colab.pdf, step 5.
# Usage: finish_and_stop.sh <session> <local run log> <remote archive> <local archive> <max minutes>
SESSION="$1"; LOG="$2"; REMOTE="$3"; LOCAL="$4"; MAXMIN="${5:-120}"
export SSL_CERT_FILE=$(python3 -m certifi)
start=$(date +%s)
while true; do
  if grep -q "ALL DONE" "$LOG" 2>/dev/null; then echo "[watcher] run finished"; break; fi
  if ! pgrep -f "colab exec -s $SESSION" >/dev/null; then echo "[watcher] run process ended"; break; fi
  if [ $(( ($(date +%s) - start) / 60 )) -ge "$MAXMIN" ]; then echo "[watcher] time limit reached"; break; fi
  sleep 30
done
sleep 5
echo "[watcher] downloading $REMOTE"
colab download -s "$SESSION" "$REMOTE" "$LOCAL" || echo "[watcher] download FAILED"
echo "[watcher] stopping session $SESSION"
colab stop -s "$SESSION"
colab sessions
colab usage
echo "[watcher] WATCHER DONE"
