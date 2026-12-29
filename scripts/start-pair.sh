#!/bin/bash
# Starts GLM-5.4 on two Macs with mlx-serve (--dist tensor over Thunderbolt RDMA) and waits until it answers.
# Run it on the first Mac. Both Macs need the same mlx-serve folder, with the add-on installed under its home/, and their part of the pack.
#
#   WORKER=me@10.0.1.2 HOST_IP=10.0.1.1 DEV=rdma_en4 ./start-pair.sh        start
#   WORKER=me@10.0.1.2 ./start-pair.sh stop                                 stop both
#
# Exit codes: 0 answering, 1 failed three times, 2 already running, 3 an RDMA driver is stuck and that Mac needs a reboot.
#
# What we learned the hard way, with mlx-serve 26.11 and 26.12 on two M5 Ultras:
#  1. The host opens its side of the link on the first chat request, and tries once. If that fails, restart the host.
#  2. Launch the worker after that request, not before.
#  3. Never kill a worker that is still joining. It leaves a dead connection and the host's one try fails. It gives up by itself after
#     about 15 seconds; launch it again then.
#  4. Keep the ssh session that launched the worker open. Workers started detached could not reach the host. We don't know why.
#  5. Stop with SIGTERM, the host first. It tells the worker to leave. A worker stopped first leaves the host spinning.
#     SIGKILL during RDMA traffic can leave the driver unable to allocate anything until a reboot.
#  6. For two cables, join the devices with a plus: DEV=rdma_en4+rdma_en13. `ibv_devinfo` lists them.
set -u
ROOT=$HOME
: "${WORKER:?set WORKER to user@address of the second Mac, on the Thunderbolt link}"
HOST_IP=${HOST_IP:-10.0.1.1}                  # this Mac's address on the Thunderbolt link
DEV=${DEV:-rdma_en4}                          # the RDMA device, the same on both Macs
SERVER=${SERVER:-ai/mlx-serve-glm54}          # the mlx-serve folder, under the home folder of both Macs
MODELS=${MODELS:-ai/glm54}                    # the folder that holds the pack, the same way
MODEL=${MODEL:-GLM-5.4-Q4K-mlx}
LISTEN=${LISTEN:-127.0.0.1}                   # 0.0.0.0 lets other machines in; change API_KEY then
PORT=${PORT:-8093}
API_KEY=${API_KEY:-local}
LOG=${LOG:-$HOME/glm54-pair.log}
CTX=${CTX:-307200}                            # what two 256 GB Macs hold
FLAGS=${FLAGS:---ctx-size $CTX --timeout 900 --max-concurrent 1 --prefix-cache-entries 32 --wired-margin-gib 2 --os-reserve-gib 2 --prefill-chunk ${CHUNK:-8192}}   # wide passes read faster
export MLX_SERVE_TP_PREFILL_OVERLAP=${MLX_SERVE_TP_PREFILL_OVERLAP:-1}   # compute half of a pass while the other half's sum travels
WLOG=glm54-pair-worker.log
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=10"

log() { echo "$(date '+%F %T') $*"; }
host_up() { pgrep -f "mlx-serve --serve" > /dev/null; }
worker_up() { $SSH "$WORKER" 'pgrep -f "mlx-serve worker" > /dev/null'; }
stuck() { grep -q "protection domain" "$LOG" 2>/dev/null || $SSH "$WORKER" "grep -q 'protection domain' $WLOG 2>/dev/null"; }
ask() {
  curl -s -m "$1" -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" "http://127.0.0.1:$PORT/v1/chat/completions" \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":8,\"enable_thinking\":false}"
}
stop_all() {
  pkill -TERM -f "mlx-serve --serve"
  for _ in $(seq 1 20); do host_up || break; sleep 1; done
  for _ in $(seq 1 15); do worker_up || break; sleep 1; done
  worker_up && $SSH "$WORKER" 'pkill -TERM -f "mlx-serve worker"'
  for _ in $(seq 1 15); do host_up || worker_up || return 0; sleep 1; done
  log "still running after 50 s; forcing"
  pkill -KILL -f "mlx-serve --serve"; $SSH "$WORKER" 'pkill -KILL -f "mlx-serve worker"'; sleep 3
}
reboot_needed() { log "an RDMA driver is stuck (\"Couldn't allocate protection domain\"): reboot the Mac that reports it"; stop_all; exit 3; }

[ "${1:-}" = stop ] && { stop_all; log "stopped"; exit 0; }
if host_up || worker_up; then log "mlx-serve already runs on one of the Macs; stop it first"; exit 2; fi

for try in 1 2 3; do
  log "try $try: starting the host on $LISTEN:$PORT"
  : > "$LOG"
  cd "$ROOT/$SERVER" || exit 1
  # shellcheck disable=SC2086
  (HOME=$PWD/home nohup ./mlx-serve --serve --model-dir "$ROOT/$MODELS" --dist tensor --dist-model "$ROOT/$MODELS/$MODEL" \
    --dist-coordinator "$HOST_IP:18000" --dist-device "$DEV" --host "$LISTEN" --port "$PORT" --api-key "$API_KEY" $FLAGS > "$LOG" 2>&1 < /dev/null &)
  for _ in $(seq 1 60); do curl -fsS -m 3 -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break; sleep 1; done
  ask 30 > /dev/null   # opens the host's side of the link; the answer is an error, as expected
  sleep 5

  joined=0
  for launch in 1 2 3 4 5; do
    log "try $try: worker launch $launch"
    (nohup $SSH "$WORKER" "M=\$HOME/$MODELS; W=\$HOME/$WLOG; cd ~/$SERVER && HOME=\$PWD/home exec nohup ./mlx-serve worker \
      --coordinator $HOST_IP:18000 --device $DEV --model-dir \$M > \$W 2>&1 < /dev/null" > /dev/null 2>&1 < /dev/null &)
    for _ in $(seq 1 45); do
      grep -qE "workers? joined" "$LOG" && { joined=1; break 2; }
      grep -qE "did not open|Recv failed" "$LOG" && break 2
      host_up || break 2
      sleep 2
      worker_up || break   # it gave up by itself
    done
    stuck && reboot_needed
    worker_up && break
  done

  if [ $joined = 1 ]; then
    log "try $try: joined; loading $MODEL"
    from=$(date +%s); reply=$(ask 1200)
    if echo "$reply" | grep -q '"content"' && host_up; then log "answering after $(($(date +%s) - from)) s"; exit 0; fi
    log "try $try: the load failed: $(echo "$reply" | head -c 200)"
  else
    log "try $try: the link did not open"
  fi
  stuck && reboot_needed
  stop_all
done
log "gave up; see $LOG here and ~/$WLOG on the second Mac"
exit 1
