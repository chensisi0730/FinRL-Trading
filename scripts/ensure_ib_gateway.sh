#!/usr/bin/env bash
# 确保 IB Gateway 已登录且历史数据可用；不可用时自动重启并登录
# 凭据读取自 ~/ibgateway_login.json（chmod 600）
set -u
cd "$(dirname "$0")/.." || exit 1

CRED="$HOME/ibgateway_login.json"
APP="/Users/css/Applications/IB Gateway 10.51/IB Gateway 10.51.app"
PY=/Users/css/miniconda3/bin/python3
IBC_START="$HOME/ibc/gatewaystartmacos.sh"
IBC_LOG="$HOME/ibc/logs/ibc_stdout.log"
LOG=logs/top500_1h_download.log

log() { echo "[autologin] $(date '+%H:%M:%S') $*" >>"$LOG"; }

# 互斥锁：避免看门狗和手动调用同时重启网关（锁超过 10 分钟视为僵死可抢占）
LOCK=/tmp/ib_gateway_ensure.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  old=$(cat "$LOCK/pid" 2>/dev/null)
  started=$(cat "$LOCK/ts" 2>/dev/null)
  now=$(date +%s)
  stale=0
  if [ -n "$started" ] && [ $((now - started)) -gt 600 ]; then stale=1; fi
  if [ "$stale" -eq 0 ] && [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    log "已有登录流程(PID $old)在跑，跳过"
    exit 0
  fi
  rm -rf "$LOCK"
  mkdir "$LOCK" 2>/dev/null || exit 0
fi
echo $$ >"$LOCK/pid"
date +%s >"$LOCK/ts"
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
  local pids
  # Gateway 实际是 java 进程，命令行不含 app 名称，pgrep 匹配不到，必须先按端口占用者定位
  pids=$(lsof -nP -iTCP:4002 -sTCP:LISTEN -t 2>/dev/null)
  [ -z "$pids" ] && pids=$(pgrep -f "IB Gateway 10.51.app" 2>/dev/null)
  if [ -n "$pids" ]; then
    kill -TERM $pids 2>/dev/null
    sleep 6
    kill -9 $pids 2>/dev/null
    sleep 2
  fi
}

# 轻量探活：能连上且拿到账户才算真正登录完成（端口监听不代表已登录）
api_ping() {
  "$PY" - <<'PY' >/dev/null 2>&1
import sys
from ib_insync import IB
ib = IB()
ok = False
try:
    ib.connect("127.0.0.1", 4002, clientId=101, timeout=10, readonly=True)
    ok = bool(ib.managedAccounts())
finally:
    try: ib.disconnect()
    except Exception: pass
sys.exit(0 if ok else 1)
PY
}

# 用 IBC 无人值守启动并登录（复用 Gateway 自带 JRE，凭据来自 ~/ibc/config.ini）
ibc_login() {
  [ -x "$IBC_START" ] || return 1
  mkdir -p "$(dirname "$IBC_LOG")"
  # macOS 无 setsid，nohup 在无 TTY 的后台会报 ioctl 错误，改用 python 的 start_new_session 脱离终端
  "$PY" -c "
import subprocess, sys
subprocess.Popen([sys.argv[1], '-inline'], stdin=subprocess.DEVNULL,
    stdout=open(sys.argv[2], 'a'), stderr=subprocess.STDOUT, start_new_session=True)
" "$IBC_START" "$IBC_LOG" || return 1
  for _ in $(seq 1 30); do
    sleep 6
    api_ping && return 0
  done
  return 1
}

# 回退方案：直接开 GUI 窗口 + 脚本填表单
login_gui() {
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

# 优先 IBC 无人值守启动，失败才回退到 GUI 方式
login_once() {
  if ibc_login; then
    log "IBC 已拉起 Gateway"
    return 0
  fi
  log "IBC 启动失败，回退到 GUI 登录方式"
  login_gui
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
