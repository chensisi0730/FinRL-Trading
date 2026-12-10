#!/usr/bin/env bash
# 确保 IB Gateway 已登录且历史数据可用；不可用时自动重启并登录
# 凭据读取自 ~/ibgateway_login.json（chmod 600）
set -u
cd "$(dirname "$0")/.." || exit 1

CRED="$HOME/ibgateway_login.json"
APP="/Users/css/Applications/IB Gateway 10.51/IB Gateway 10.51.app"
PY=/Users/css/miniconda3/bin/python3
LOG=logs/top500_1h_download.log

log() { echo "[autologin] $(date '+%H:%M:%S') $*" >>"$LOG"; }

# 互斥锁：避免看门狗和手动调用同时重启网关
LOCK=/tmp/ib_gateway_ensure.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  old=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    log "已有登录流程(PID $old)在跑，跳过"
    exit 0
  fi
  rm -rf "$LOCK"
  mkdir "$LOCK" 2>/dev/null || exit 0
fi
echo $$ >"$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

# 端口可用且一次真实历史数据请求成功
api_ok() {
  lsof -nP -iTCP:4002 -sTCP:LISTEN >/dev/null 2>&1 || return 1
  "$PY" - <<'PY' >/dev/null 2>&1
import sys
from ib_insync import IB, Stock
ib = IB()
try:
    ib.connect("127.0.0.1", 4002, clientId=100, timeout=15, readonly=True)
    q = ib.qualifyContracts(Stock("AAPL", "SMART", "USD"))[0]
    bars = ib.reqHistoricalData(q, endDateTime="20200105 23:59:59 US/Eastern",
        durationStr="1 M", barSizeSetting="1 hour", whatToShow="TRADES",
        useRTH=True, formatDate=1, timeout=40)
    sys.exit(0 if bars else 1)
except Exception:
    sys.exit(1)
finally:
    try: ib.disconnect()
    except Exception: pass
PY
}

kill_gateway() {
  local pid
  pid=$(pgrep -f "IB Gateway 10.51.app" | head -1)
  if [ -n "$pid" ]; then
    kill -TERM "$pid" 2>/dev/null
    sleep 6
    kill -9 "$pid" 2>/dev/null
  fi
}

login_once() {
  local user pass
  user=$("$PY" -c "import json,os;print(json.load(open(os.path.expanduser('$CRED')))['username'])" 2>/dev/null)
  pass=$("$PY" -c "import json,os;print(json.load(open(os.path.expanduser('$CRED')))['password'])" 2>/dev/null)
  if [ -z "$user" ] || [ -z "$pass" ]; then
    log "凭据文件缺失或格式错误: $CRED"
    return 1
  fi
  open -a "$APP"
  for _ in $(seq 1 30); do
    if osascript -e 'tell application "System Events" to (count of windows of process "JavaApplicationStub") > 0' 2>/dev/null | grep -q true; then
      break
    fi
    sleep 2
  done
  sleep 3
  "$PY" scripts/ib_gateway_login.py >/dev/null 2>&1 || return 1
  for _ in $(seq 1 40); do
    lsof -nP -iTCP:4002 -sTCP:LISTEN >/dev/null 2>&1 && return 0
    sleep 3
  done
  return 1
}

if api_ok; then
  exit 0
fi

log "网关无响应，开始自动重启并登录"
kill_gateway
for attempt in 1 2; do
  if login_once && api_ok; then
    log "自动登录成功（第 $attempt 次）"
    exit 0
  fi
  log "第 $attempt 次自动登录失败（可能有 2FA 弹窗需手机确认）"
  kill_gateway
done
log "自动登录失败，请手动登录 IB Gateway"
exit 1
