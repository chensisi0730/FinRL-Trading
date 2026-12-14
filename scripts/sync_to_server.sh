#!/usr/bin/env bash
# 用途：把本仓库同步（rsync，远程增量同步）到远程服务器
# 默认目标：dmin@172.16.200.184:/home/dmin/gen-ego-world/ib/FinRL-Trading
# 注意：远端目标必须是仓库根目录，不能带 /data 后缀。
#       因为 --only 分支用 rsync -R（保留相对路径），若远端是 .../FinRL-Trading/data，
#       再传 data/top500_20y_daily 就会拼成 .../FinRL-Trading/data/data/top500_20y_daily。
# 用法：
#   ./scripts/sync_to_server.sh                 # 全量同步（不含 data/）
#   ./scripts/sync_to_server.sh -n              # 预演（dry-run），只打印将变更的文件
#   ./scripts/sync_to_server.sh --with-data     # 连 data/ 一起传（体积大，谨慎）
#   ./scripts/sync_to_server.sh --only src/stock_former   # 只传指定文件/目录，可重复
#   ./scripts/sync_to_server.sh --delete        # 删除远端多余文件（危险，默认关闭）
# 环境变量：HOST / SSH_USER / REMOTE_DIR / SSH_PORT 可覆盖默认值

#  事例: 
# ./scripts/sync_to_server.sh --only data/top500_20y_daily 
# ./scripts/sync_to_server.sh --only data/top500_20y_1h
# ./scripts/sync_to_server.sh --only dog1.zip
set -euo pipefail

HOST="${HOST:-172.16.200.184}"
SSH_USER="${SSH_USER:-dmin}"
REMOTE_DIR="${REMOTE_DIR:-/home/dmin/gen-ego-world/ib/FinRL-Trading}"
SSH_PORT="${SSH_PORT:-22}"

# 防御：REMOTE_DIR 若指向 .../data，--only 分支的 rsync -R 会拼出 data/data/ 双层目录
if [[ "$REMOTE_DIR" == */data || "$REMOTE_DIR" == */data/ ]]; then
    echo "警告：REMOTE_DIR=$REMOTE_DIR 以 /data 结尾，--only 同步会出现双层 data/data；建议设为仓库根目录" >&2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DRY_RUN=()
DELETE=()
WITH_DATA=0
ONLY=()

usage() {
    # 按标记行截取，避免头部注释增删后 help 输出错位
    sed -n '/^# 用法：/,/^# 环境变量/p' "${BASH_SOURCE[0]}" | sed -e 's/^# \{0,1\}//' -e '$d'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--dry-run) DRY_RUN=(-n) ;;
        --delete)     DELETE=(--delete) ;;
        --with-data)  WITH_DATA=1 ;;
        --only)       [[ $# -ge 2 ]] || { echo "--only 需要跟一个路径" >&2; exit 2; }
                      ONLY+=("$2"); shift ;;
        -h|--help)    usage; exit 0 ;;
        *) echo "未知参数: $1（用 -h 查看用法）" >&2; exit 2 ;;
    esac
    shift
done

# 复用同一条 SSH 连接，避免 mkdir 和 rsync 各要一次密码
SSH_OPTS=(-p "$SSH_PORT" -o StrictHostKeyChecking=accept-new
          -o ControlMaster=auto -o ControlPath="/tmp/ssh-sync-%r@%h:%p" -o ControlPersist=120)

# 两个分支（全量 / --only）都要生效的"碎片 / 缓存"排除项。
# --only 分支原来不带任何排除，导致 --only data/xxx 会把 ._* 一起传过去。
COMMON_EXCLUDES=(
    --exclude='._*'          # macOS AppleDouble 隐藏碎片（U 盘 / exFAT 拷贝常见）
    --exclude='.DS_Store'
    --exclude='__pycache__/'
    --exclude='*.pyc'
    --exclude='*.log'
)

EXCLUDES=(
    "${COMMON_EXCLUDES[@]}"
    --exclude='.git/'
    --exclude='.env'
    --exclude='.venv/'
    --exclude='venv/'
    --exclude='.idea/'
    --exclude='.vscode/'
    --exclude='logs/'
    --exclude='.pytest_cache/'
    --exclude='node_modules/'
    --exclude='src/strategies/output/'
)
# data/ 体积很大（本仓库约 2G），默认不传；需要时加 --with-data
[[ $WITH_DATA -eq 0 ]] && EXCLUDES+=(--exclude='data/')

echo "本地: $LOCAL_DIR/"
echo "远端: $SSH_USER@$HOST:$REMOTE_DIR/"

# 远端目录不存在时先创建
ssh "${SSH_OPTS[@]}" "$SSH_USER@$HOST" "mkdir -p '$REMOTE_DIR'"

if [[ ${#ONLY[@]} -eq 0 ]]; then
    # 全量同步：按 EXCLUDES 排除大目录与敏感文件
    rsync -az --human-readable --partial --info=progress2 \
        "${DRY_RUN[@]}" "${DELETE[@]}" "${EXCLUDES[@]}" \
        -e "ssh ${SSH_OPTS[*]}" \
        "$LOCAL_DIR/" "$SSH_USER@$HOST:$REMOTE_DIR/"
else
    # 指定路径同步：保持仓库内相对结构（-R / --relative），不做默认排除
    for p in "${ONLY[@]}"; do
        p="${p#./}"
        p="${p%/}"
        if [[ ! -e "$LOCAL_DIR/$p" ]]; then
            echo "本地不存在: $p" >&2
            exit 2
        fi
        echo "→ $p"
        rsync -azR --human-readable --partial --info=progress2 \
            "${DRY_RUN[@]}" "${DELETE[@]}" "${COMMON_EXCLUDES[@]}" \
            -e "ssh ${SSH_OPTS[*]}" \
            "$LOCAL_DIR/./$p" "$SSH_USER@$HOST:$REMOTE_DIR/"
    done
fi

# 关闭复用的连接
ssh "${SSH_OPTS[@]}" -O exit "$SSH_USER@$HOST" 2>/dev/null || true

echo "完成：$REMOTE_DIR/"
