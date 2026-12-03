#!/usr/bin/env bash
# nas_put.sh — NAS(WebDAV) 路径工具库 + 回传 CLI：字幕直接落回视频同目录，不搬视频
#
# 作为库 source 进来后可用：
#   nas_load_creds                  # 从 ~/.env 读 WEBDAV_URL/USER/PASS（已设则跳过）
#   nas_parse <src>                 # 解析 dav://h:p/path | http(s)://… | /sata11-…/x.mkv | h:p/path
#                                   # 导出 HOSTPORT RPATH EPATH PLAIN AUTH
#   nas_dir_epath                   # 当前 EPATH 的目录部分（保留结尾 /）
#   nas_name_raw / nas_ext          # 当前 RPATH 的去扩展名基名 / 扩展名（含点）
#   nas_put <本地文件> [NAS目标] [远程文件名]   # PUT 回写，打印 HTTP 码
#
# 作为命令：
#   bash nas_put.sh 字幕.ass /sata11-…/S01/E01.mkv        # → 同目录 E01.ass
#   bash nas_put.sh 字幕.ass dav://192.168.1.53:5005/dir/ # → dir/字幕.ass
#   bash nas_put.sh 字幕.ass /dir/视频.mkv --name=x.zh.ass
#   bash nas_put.sh 字幕.ass <目标> --dry-run             # 只打印 URL（密码打码）
#
# 约束：只传字幕这类小文件；视频本体一律走 HTTP Range 流式读取，不下载、不复制。
set -uo pipefail

# ---------- 凭据 ----------
nas_load_creds() {
  if [ -z "${WEBDAV_PASS:-}" ]; then
    local f="${LITE_ENV_FILE:-$HOME/.env}"
    if [ -f "$f" ]; then set -a; . "$f"; set +a; fi
  fi
  : "${WEBDAV_URL:?缺少 WEBDAV_URL（见 ~/.env）}"
  : "${WEBDAV_USER:?缺少 WEBDAV_USER（见 ~/.env）}"
  : "${WEBDAV_PASS:?缺少 WEBDAV_PASS（见 ~/.env）}"
}

# ---------- URL 百分号编码（纯 bash，按字节处理多字节 UTF-8） ----------
# $1=字符串 $2=额外保留字符
urlenc() {
  local s=$1 keep=${2-} out= c i
  local LC_ALL=C
  for (( i = 0; i < ${#s}; i++ )); do
    c=${s:i:1}
    case $c in
      [A-Za-z0-9.~_-]) out+=$c ;;
      *) case $keep in
           *"$c"*) out+=$c ;;
           *) printf -v c '%%%02X' "'$c"; out+=$c ;;
         esac ;;
    esac
  done
  printf '%s' "$out"
}
enc()      { urlenc "$1" ""; }        # 用户名/密码：斜杠也转义
enc_path() { urlenc "$1" "/"; }       # 路径：保留目录分隔符

# ---------- 解析 ----------
nas_parse() {
  local src=$1 rest
  rest="${src#dav://}"; rest="${rest#http://}"; rest="${rest#https://}"
  if [ "${rest#/}" = "$rest" ]; then          # host:port/path
    HOSTPORT="${rest%%/*}"; RPATH="/${rest#*/}"
  else                                        # 纯路径或 /path
    HOSTPORT="${WEBDAV_URL:-}"; HOSTPORT="${HOSTPORT#http://}"; HOSTPORT="${HOSTPORT#https://}"
    HOSTPORT="${HOSTPORT%%/*}"; RPATH="$rest"
  fi
  EPATH="$(enc_path "$RPATH")"
  PLAIN="http://${HOSTPORT}${EPATH}"
  AUTH="http://$(enc "${WEBDAV_USER:-}"):$(enc "${WEBDAV_PASS:-}")@${HOSTPORT}${EPATH}"
}

nas_dir_epath() {
  case "$EPATH" in
    */)   printf '%s' "$EPATH" ;;
    */*)  printf '%s/' "${EPATH%/*}" ;;
    *)    printf '/' ;;
  esac
}

nas_name_raw() { local b; b="$(basename "$RPATH")"; printf '%s' "${b%.*}"; }
nas_ext()      { local b; b="$(basename "$RPATH")"; case "$b" in *.*) printf '.%s' "${b##*.}" ;; *) printf '' ;; esac; }

# ---------- 脱敏 ----------
# 媒体 URL 带凭据，ffmpeg/curl 的报错会把整条 URL 回显出来 → 流出前把 user:pass@ 打码
nas_redact() { sed -E 's#(//)[^/@:]+:[^@]*@#\1***:***@#g'; }

# ---------- 回传 ----------
# $1=本地文件  $2=NAS 目标（视频路径 / 目录 URL / 省略=复用当前 nas_parse 结果）
# $3=远程文件名（覆盖默认：目录目标用本地名，文件目标用 <基名>.ass）
nas_put() {
  local f=$1 target=${2-} rname=${3-} url code
  [ -s "$f" ] || { echo "nas_put: 本地文件不存在或为空: $f" >&2; return 1; }
  nas_load_creds
  if [ -n "$target" ]; then
    nas_parse "$target"
    case "$target" in
      */) url="http://${HOSTPORT}$(nas_dir_epath)${rname:-$(basename "$f")}" ;;
      *)  url="http://${HOSTPORT}$(nas_dir_epath)${rname:-$(nas_name_raw).ass}" ;;
    esac
  else
    url="http://${HOSTPORT}$(nas_dir_epath)${rname:-$(nas_name_raw).ass}"
  fi
  code="$(curl -s -T "$f" -u "$WEBDAV_USER:$WEBDAV_PASS" "$url" -o /dev/null -w '%{http_code}')"
  printf 'PUT %s -> HTTP %s\n' "${url#http://${HOSTPORT}}" "$code"
  case "$code" in 200|201|204) return 0 ;; *) return 1 ;; esac
}

# ---------- CLI ----------
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  f=""; target=""; rname=""; dry=0
  args=("$@")
  for (( i = 0; i < ${#args[@]}; i++ )); do
    case "${args[i]}" in
      --name=*)   rname="${args[i]#--name=}" ;;
      --dry-run)  dry=1 ;;
      -*)         echo "未知参数: ${args[i]}" >&2; exit 2 ;;
      *)          if [ -z "$f" ]; then f="${args[i]}"; else target="${args[i]}"; fi ;;
    esac
  done
  [ -n "$f" ] || { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
  [ -n "$target" ] || { echo "需要 NAS 目标（视频路径或目录）" >&2; exit 2; }
  nas_load_creds
  nas_parse "$target"
  case "$target" in
    */) url="http://${HOSTPORT}$(nas_dir_epath)${rname:-$(basename "$f")}" ;;
    *)  url="http://${HOSTPORT}$(nas_dir_epath)${rname:-$(nas_name_raw).ass}" ;;
  esac
  if [ "$dry" = 1 ]; then
    printf '源   : %s (%s)\n' "$f" "$(du -h "$f" | cut -f1)"
    printf '目标 : %s\n' "${url#http://${HOSTPORT}}"   # 不含凭据
    exit 0
  fi
  nas_put "$f" "$target" "$rname"
fi
