#!/usr/bin/env bash
# 回听/消声 API 的可运行 curl 示例。
#
# 示例录音的真实转法是 [1,2,1,1,2,1]，其中间隔 1、4 漏了脉冲（各为 2 转）。
# 这里在创建核定时显式提交这两个漏脉冲锁定；随后用安静间隔 [0,2,3,5]
# 平均出一圈底声，并在所有转数确定的间隔上扣除周期底声。
#
# 前置：
#   docker compose up --build
# 或：
#   DATA_DIR=/tmp/order-audit-data .venv/bin/uvicorn app.main:app --port 8000
#
# 用法：
#   bash examples/playback_example.sh [BASE_URL]
set -euo pipefail

BASE_URL="${1:-${BASE_URL:-http://127.0.0.1:8000}}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="python3"
GEN_DIR="$HERE/generated"
mkdir -p "$GEN_DIR"

echo "==[1/4] 生成/确认示例 WAV =="
"$PYTHON_BIN" "$HERE/make_fixtures.py" >/dev/null
PULSES="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["pulse_samples"])' "$GEN_DIR/fixture_meta.json")"
echo "pulse_samples = $PULSES"

CREATE_JSON="$GEN_DIR/resp_playback_create.json"
PLAYBACK_WAV="$GEN_DIR/playback_case.wav"
PLAYBACK_HEADERS="$GEN_DIR/playback_headers.txt"
OLD_PLAYBACK_WAV="$GEN_DIR/playback_revision1_after_lock.wav"

echo
echo "==[2/4] 创建含漏脉冲锁定的核定报告 =="
curl -fsS -X POST "$BASE_URL/api/v1/assessments" \
  -F "audio=@$GEN_DIR/case_order3.wav;type=audio/wav" \
  -F "pulse_samples=$PULSES" \
  -F "total_revolutions=8" \
  -F "speed_diff_limit_rpm=30" \
  -F "order=3" \
  -F "threshold=0.5" \
  -F 'locks=[{"interval":1,"missed_pulse":true},{"interval":4,"revolutions":2}]' \
  -o "$CREATE_JSON"

AID="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["assessment_id"])' "$CREATE_JSON")"
echo "assessment_id = $AID (revision 1，漏脉冲锁定 [1,4])"

echo
echo "==[3/4] 用安静间隔 [0,2,3,5] 回听/消声 =="
curl -fsS -X POST \
  "$BASE_URL/api/v1/assessments/$AID/revisions/1/playback" \
  -F "audio=@$GEN_DIR/case_order3.wav;type=audio/wav" \
  -F 'quiet_intervals=[0,2,3,5]' \
  -D "$PLAYBACK_HEADERS" \
  -o "$PLAYBACK_WAV"
grep -i '^X-' "$PLAYBACK_HEADERS" || true

"$PYTHON_BIN" - "$GEN_DIR/case_order3.wav" "$PLAYBACK_WAV" <<'PY'
import sys, wave
import numpy as np

def read(path):
    with wave.open(path, 'rb') as wf:
        rate, n = wf.getframerate(), wf.getnframes()
        x = np.frombuffer(wf.readframes(n), dtype='<i2')
        return rate, n, x

r1, n1, before = read(sys.argv[1])
r2, n2, after = read(sys.argv[2])
assert (r1, n1) == (r2, n2), ((r1, n1), (r2, n2))
print(f'输出 WAV 校验通过：{r2} Hz, mono, PCM16, {n2} samples')
print(f'整体 RMS：{np.sqrt(np.mean(before.astype(float)**2)):.1f} '
      f'-> {np.sqrt(np.mean(after.astype(float)**2)):.1f}')
PY

echo
echo "==[4/4] 改锁到 revision=2 后，仍按旧 revision=1 回听 =="
curl -fsS -X PUT "$BASE_URL/api/v1/assessments/$AID/locks" \
  -H 'Content-Type: application/json' \
  -d '{"locks":{"0":1,"1":2,"4":2}}' \
  -o "$GEN_DIR/resp_playback_relock.json"
curl -fsS -X POST \
  "$BASE_URL/api/v1/assessments/$AID/revisions/1/playback" \
  -F "audio=@$GEN_DIR/case_order3.wav;type=audio/wav" \
  -F 'quiet_intervals=[0,2,3,5]' \
  -o "$OLD_PLAYBACK_WAV"
echo "旧版本回听已保存: $OLD_PLAYBACK_WAV"
echo "完成。可播放 $PLAYBACK_WAV 对比原录音。"
