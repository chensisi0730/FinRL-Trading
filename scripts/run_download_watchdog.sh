#!/usr/bin/env bash
# 20年1小时线下载的看门狗：监控日志中的“完成”计数，卡住自动重启会话
# 用法：bash scripts/run_download_watchdog.sh
set -u
cd "$(dirname "$0")/.." || exit 1

PY=/Users/css/miniconda3/bin/python3
LOG=logs/top500_1h_download.log
CHECK_INTERVAL=60     # 每 60 秒检查一次
STALL_SECONDS=600     # 10 分钟没有任何“完成”判定为卡住（单只正常约 6 分钟）
START_GRACE=900       # 每次启动后 15 分钟内不做卡住判定（首只含连接预热，留足余量）
MAX_STALL=3           # 连续 3 次重启都没产出，认为网关僵死

count_done() { grep -cE " 完成 \(\+|未获取到更早数据" "$LOG" 2>/dev/null || true; }

wait_gateway() {
  # 先尝试自动重启+登录网关；失败则等人工登录
  bash scripts/ensure_ib_gateway.sh >/dev/null 2>&1
  while ! lsof -nP -iTCP:4002 -sTCP:LISTEN >/dev/null 2>&1; do
    echo "[watchdog] $(date '+%H:%M:%S') 等待 IB Gateway 登录(4002)..." >>"$LOG"
    sleep 60
  done
}

stall_count=0
while true; do
  wait_gateway
  echo "[watchdog] $(date '+%H:%M:%S') 启动下载会话" >>"$LOG"
  HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890 \
    "$PY" -u scripts/download_top500_1h_20y.py --pace-sleep 6.0 >>"$LOG" 2>&1 &
  pid=$!

  prev=$(count_done)
  run_start=$prev
  started=$(date +%s)
  last_change=$started
  stalled=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$CHECK_INTERVAL"
    now=$(date +%s)
    cur=$(count_done)
    if [ "$cur" != "$prev" ]; then
      prev=$cur
      last_change=$now
    elif [ $((now - last_change)) -ge $STALL_SECONDS ] && [ $((now - started)) -ge $START_GRACE ]; then
      echo "[watchdog] $(date '+%H:%M:%S') 超过 $((STALL_SECONDS / 60)) 分钟无产出，重启会话" >>"$LOG"
      stalled=1
      kill "$pid" 2>/dev/null
      sleep 3
      kill -9 "$pid" 2>/dev/null
      break
    fi
  done
  wait "$pid" 2>/dev/null
  code=$?

  if [ "$code" -eq 0 ]; then
    echo "[watchdog] $(date '+%H:%M:%S') 下载任务正常结束" >>"$LOG"
    exit 0
  fi
  if [ "$stalled" -eq 1 ]; then
    if [ "$(count_done)" -gt "$run_start" ]; then
      stall_count=0          # 本会话有产出，不算僵死
    else
      stall_count=$((stall_count + 1))
    fi
    if [ "$stall_count" -ge "$MAX_STALL" ]; then
      echo "[watchdog] $(date '+%H:%M:%S') 连续 $stall_count 次重启无产出，网关疑似僵死，请人工重启 IB Gateway（仍在等待，10 分钟后重试）" >>"$LOG"
      sleep 600
      stall_count=0
    fi
  fi
  sleep 30
done
