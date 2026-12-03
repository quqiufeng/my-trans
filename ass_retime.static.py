# ass_retime.static.py — StaticPy 版 ass_retime.py
# 用音频能量把 ASS 每段的起止重新对齐到真实发声点（Whisper 段边界有 ±0.5s 抖动）。
# 用法: ass_retime <字幕.ass> <音轨.wav> [--dry-run] [--stats]
# WAV 采样访问走 C ABI（libasswav.so），算法全在这里。
extern fn aw_open(path: str) -> ptr from "asswav"
extern fn aw_len(h: ptr) -> int from "asswav"
extern fn aw_rate(h: ptr) -> int from "asswav"
extern fn aw_rms(h: ptr, start: int, n: int) -> double from "asswav"
extern fn aw_close(h: ptr) -> int from "asswav"
extern fn aw_bom(path: str) -> int from "asswav"

HOP: float = 0.01      # 10ms/帧
MIN_GAP: float = 0.30  # 静音超过 300ms 算换句
LEAD: float = 0.06     # 字幕比开口早一点点
TAIL: float = 0.12     # 说完留一点尾巴
SNAP: float = 0.40     # 吸附上限
REACH: float = 2.5     # 边界落在静音里时，向前/向后找最近发声点的最大距离
MINRUN: int = 8        # 短于 8 帧(0.08s)的发声段不参与吸附
BINS: int = 4096


# ---------- 时间戳 ----------
def parse_ts(s: str) -> float:
    p = list_to_py_list(str_split(s, ":"))
    if py_list_length(p) < 3:
        return 0.0
    h: float = string_to_float(py_list_ref(p, 0))
    m: float = string_to_float(py_list_ref(p, 1))
    r: float = string_to_float(py_list_ref(p, 2))
    return h * 3600.0 + m * 60.0 + r


def pad2(v: int) -> str:
    if v < 10:
        return "0" + string_of_int(v)
    return string_of_int(v)


def fmt_ts(t: float) -> str:
    x: float = t
    if x < 0.0:
        x = 0.0
    h: int = int(x / 3600.0)
    m: int = int((x - float(h) * 3600.0) / 60.0)
    s: float = x - float(h) * 3600.0 - float(m) * 60.0
    ss: str = float_fixed(s, 2)
    n: int = str_length(ss)
    if n < 5:
        ss = str_slice("00000", n, 5) + ss
    return string_of_int(h) + ":" + pad2(m) + ":" + ss


# ---------- 能量 / 分辨率无关的分位数 ----------
def order_stat(e2: list[float], nfr: int, k: int) -> float:
    "第 k 小的每帧能量：6 轮桶细分，精度足够复现 np.percentile"
    lo: float = 0.0
    hi: float = 1.0
    it: int = 0
    while it < 6:
        step: float = (hi - lo) / float(BINS)
        if step <= 0.0:
            return lo
        cnts: list[int] = make_int_array(BINS)
        below: int = 0
        i: int = 0
        while i < nfr:
            v: float = float_array_ref(e2, i)
            if v < lo:
                below = below + 1
            else:
                if v < hi:
                    b: int = int((v - lo) / step)
                    if b < 0:
                        b = 0
                    if b >= BINS:
                        b = BINS - 1
                    int_array_set(cnts, b, int_array_ref(cnts, b) + 1)
            i = i + 1
        want: int = k - below
        acc: int = 0
        hit: int = BINS - 1
        b2: int = 0
        while b2 < BINS:
            c: int = int_array_ref(cnts, b2)
            if acc + c > want:
                hit = b2
                b2 = BINS
            else:
                acc = acc + c
                b2 = b2 + 1
        lo = lo + float(hit) * step
        hi = lo + step
        it = it + 1
    return lo


def percentile30(e2: list[float], nfr: int) -> float:
    tgt: float = 0.30 * float(nfr - 1)
    r1: int = int(tgt)
    fr: float = tgt - float(r1)
    a: float = order_stat(e2, nfr, r1)
    if fr <= 0.000001 or r1 + 1 >= nfr:
        return a
    b: float = order_stat(e2, nfr, r1 + 1)
    return a + fr * (b - a)


def frames_rms(h: ptr, nsm: int, hh: int) -> list[float]:
    "逐帧均方能量"
    nfr: int = int(nsm / hh)
    e2: list[float] = make_float_array(nfr)
    i: int = 0
    while i < nfr:
        r: float = aw_rms(h, i * hh, hh)
        float_array_set(e2, i, r * r)
        i = i + 1
    return e2


def build_mask(e2: list[float], nfr: int, thr2: float) -> list[int]:
    m: list[int] = make_int_array(nfr)
    i: int = 0
    while i < nfr:
        if float_array_ref(e2, i) > thr2:
            int_array_set(m, i, 1)
        i = i + 1
    return m


def merge_runs(m: list[int], nfr: int) -> list[int]:
    "原始发声帧 -> 合并短静音后的段；段数*2 存在末尾槽 nfr+1"
    gaps: int = int(MIN_GAP / HOP)
    o: list[int] = make_int_array(nfr + 2)
    k: int = 0
    i: int = 0
    cur_a: int = -1
    cur_b: int = -1
    while i < nfr:
        if int_array_ref(m, i) == 1:
            if cur_a < 0:
                cur_a = i
                cur_b = i
            else:
                if i - cur_b <= gaps:
                    cur_b = i
                else:
                    int_array_set(o, k, cur_a)
                    int_array_set(o, k + 1, cur_b)
                    k = k + 2
                    cur_a = i
                    cur_b = i
        i = i + 1
    if cur_a >= 0:
        int_array_set(o, k, cur_a)
        int_array_set(o, k + 1, cur_b)
        k = k + 2
    int_array_set(o, nfr + 1, k)
    return o


def mask_from_runs(o: list[int], nfr: int) -> list[int]:
    "合并后的发声掩码（短静音也算发声）"
    m2: list[int] = make_int_array(nfr)
    k: int = int_array_ref(o, nfr + 1)
    i: int = 0
    while i < k:
        a: int = int_array_ref(o, i)
        b: int = int_array_ref(o, i + 1)
        f: int = a
        while f <= b:
            if f >= 0 and f < nfr:
                int_array_set(m2, f, 1)
            f = f + 1
        i = i + 2
    return m2


def voice_runs(o: list[int], cnt: int) -> int:
    "参与吸附的发声段数（滤掉 <MINRUN 帧的碎段）"
    n: int = 0
    i: int = 0
    while i < cnt:
        if int_array_ref(o, i * 2 + 1) - int_array_ref(o, i * 2) >= MINRUN:
            n = n + 1
        i = i + 1
    return n


def nearest_voice(m: list[int], nfr: int, t: float, reach: float) -> float:
    "t 处无声时，前后 reach 秒内找最近发声帧；找不到返回 -1"
    i: int = int(round(t / HOP))
    if i < 0 or i >= nfr:
        return -1.0
    if int_array_ref(m, i) == 1:
        return t
    kmax: int = int(reach / HOP)
    best: float = -1.0
    k: int = 1
    while k < kmax:
        if i + k < nfr and int_array_ref(m, i + k) == 1:
            best = float(i + k) * HOP
            k = kmax
        else:
            k = k + 1
    k = 1
    while k < kmax:
        if i - k >= 0 and int_array_ref(m, i - k) == 1:
            cand: float = float(i - k) * HOP
            if best < 0.0 or abs(cand - t) < abs(best - t):
                best = cand
            k = kmax
        else:
            k = k + 1
    return best


def snap_run(o: list[int], cnt: int, t: float, side: int, limit: float) -> float:
    "side=1 找最近的段起点；side=0 找最近的段终点。找不到返回 -1"
    best: float = -1.0
    bd: float = limit
    i: int = 0
    while i < cnt:
        a: int = int_array_ref(o, i * 2)
        b: int = int_array_ref(o, i * 2 + 1)
        if b - a >= MINRUN:
            v: float = 0.0
            if side == 1:
                v = float(a) * HOP
            else:
                v = float(b + 1) * HOP
            d: float = abs(v - t)
            if d < bd:
                best = v
                bd = d
        i = i + 1
    return best


def next_onset(o: list[int], cnt: int, t: float, limit: float) -> float:
    "t 之后（-0.05 容差）最近的一个发声段起点；超出 limit 返回 -1"
    best: float = -1.0
    i: int = 0
    while i < cnt:
        a: int = int_array_ref(o, i * 2)
        b: int = int_array_ref(o, i * 2 + 1)
        if b - a >= MINRUN:
            v: float = float(a) * HOP
            if v >= t - 0.05 and v - t <= limit:
                if best < 0.0 or v < best:
                    best = v
        i = i + 1
    return best


def prev_offset(o: list[int], cnt: int, t: float, limit: float) -> float:
    "t 之前（+0.05 容差）最近的一个发声段终点；超出 limit 返回 -1"
    best: float = -1.0
    i: int = 0
    while i < cnt:
        a: int = int_array_ref(o, i * 2)
        b: int = int_array_ref(o, i * 2 + 1)
        if b - a >= MINRUN:
            v: float = float(b + 1) * HOP
            if v <= t + 0.05 and t - v <= limit:
                if v > best:
                    best = v
        i = i + 1
    return best


def median_of(v: list[float], n: int) -> float:
    "近似中位数（桶细分够用）"
    mn: float = float_array_ref(v, 0)
    mx: float = mn
    i: int = 0
    while i < n:
        x: float = float_array_ref(v, i)
        if x < mn:
            mn = x
        if x > mx:
            mx = x
        i = i + 1
    # 直接在原区间上做 6 轮桶选择
    lo: float = mn
    hi: float = mx + 0.000001
    k: int = int((n - 1) / 2)
    it: int = 0
    while it < 6:
        step: float = (hi - lo) / float(BINS)
        if step <= 0.0:
            return lo
        cnts: list[int] = make_int_array(BINS)
        below: int = 0
        i = 0
        while i < n:
            x = float_array_ref(v, i)
            if x < lo:
                below = below + 1
            else:
                if x < hi:
                    b: int = int((x - lo) / step)
                    if b < 0:
                        b = 0
                    if b >= BINS:
                        b = BINS - 1
                    int_array_set(cnts, b, int_array_ref(cnts, b) + 1)
            i = i + 1
        want: int = k - below
        acc: int = 0
        hit: int = BINS - 1
        b2: int = 0
        while b2 < BINS:
            c: int = int_array_ref(cnts, b2)
            if acc + c > want:
                hit = b2
                b2 = BINS
            else:
                acc = acc + c
                b2 = b2 + 1
        lo = lo + float(hit) * step
        hi = lo + step
        it = it + 1
    return lo


# ---------- 主流程 ----------
# ---------- 长段拆分 ----------
# 能量校正后仍很长的段（连续对白没停顿，Whisper 会吐 10~25s 单段）：
# 一段挂十几秒、文本挤成三行。按句读把段内字数等分成 k 份（<=SPLIT_MAX 秒）。
# 只在标点后断：主行（原话那行）必须每份都断在句读上，译文行按同一份数、
# 同一 cells 比例就近断（汉字没有空格，退到最近字界），多行同步拆，保证
# 每份的译文跟着自己那半句走；句子里根本没有标点（"Fuck." 挂 18s 这种）
# 就不拆——那是时间轴该管的事，硬拆只会把话切碎。
SPLIT_MAX: float = 7.0     # 单段时长上限（秒）
SPLIT_PIECES: int = 3      # 一段最多拆几份
CUT_MIN: int = 8           # 每份至少多少 cells（汉字 2 / ASCII 1）


def cp_cells(c: int) -> int:
    "显示宽度：ASCII 1，其余（汉字/全角）2"
    if c < 128:
        return 1
    return 2


def is_word_char(c: int) -> int:
    if c >= 65 and c <= 90:
        return 1
    if c >= 97 and c <= 122:
        return 1
    if c >= 48 and c <= 57:
        return 1
    return 0


def brk_score(t: str, i: int, n: int) -> int:
    "在 t[i] 之后断开的优先级：3=句末 2=句读 1=空格 0=不可断"
    c: int = str_code_at(t, i)
    nxt: int = 32
    if i + 1 < n:
        nxt = str_code_at(t, i + 1)
    if c == 46:                                  # '.'
        if nxt != 32:
            return 0
        run: int = 0
        kk: int = i - 1
        while kk >= 0:
            if is_word_char(str_code_at(t, kk)) == 1:
                run = run + 1
                kk = kk - 1
            else:
                kk = -1
        if run > 0 and run <= 2:                 # Mr. Dr. 之类缩写
            return 0
        return 3
    if c == 33 or c == 63:                       # ! ?
        return 3
    if c == 12290 or c == 65281 or c == 65311 or c == 8230:   # 。！？…
        return 3
    if c == 44 or c == 59 or c == 58:            # , ; :
        return 2
    if c == 65292 or c == 12289 or c == 65307 or c == 65306:  # ，、；：
        return 2
    if c == 32:
        return 1
    return 0


def word_inside(t: str, i: int, n: int) -> int:
    "在 t[i] 之前断开会不会切开英文单词"
    if i <= 0 or i >= n:
        return 0
    if is_word_char(str_code_at(t, i - 1)) == 1 and is_word_char(str_code_at(t, i)) == 1:
        return 1
    return 0


def mid_nl(t: str, i: int, n: int) -> int:
    "t[i] 是不是 \\N 的后半个（不能从这两个字符中间切）"
    if i <= 0 or i >= n:
        return 0
    if str_code_at(t, i) == 78 and str_code_at(t, i - 1) == 92:
        return 1
    return 0


def line_cells(t: str, a: int, b: int) -> int:
    "t[a:b] 的显示宽度（汉字 2 / ASCII 1）"
    cc: int = 0
    i: int = a
    while i < b:
        cc = cc + cp_cells(str_code_at(t, i))
        i = i + 1
    return cc


def cut_points(t: str, a: int, b: int, k: int, minc: int, punct_only: int) -> list[int]:
    "在 t[a:b] 这一行里找 k-1 个断点，按 cells 等分；拆不开则 res[0] = -1"
    res: list[int] = make_int_array(k + 1)
    int_array_set(res, 0, a)
    int_array_set(res, k, b)
    nn: int = b - a
    pref: list[int] = make_int_array(nn + 1)
    int_array_set(pref, 0, 0)
    j: int = 0
    while j < nn:
        int_array_set(pref, j + 1, int_array_ref(pref, j) + cp_cells(str_code_at(t, a + j)))
        j = j + 1
    nc: int = int_array_ref(pref, nn)
    if nc < minc * k:
        int_array_set(res, 0, -1)
        return res
    m: int = 1
    prev: int = 0
    while m < k:
        tgt: float = float(nc) * float(m) / float(k)
        best: int = -1
        bestc: float = 0.0
        j = prev + 1
        while j < nn:
            f: int = int_array_ref(pref, j)
            if f - int_array_ref(pref, prev) >= minc and nc - f >= minc * (k - m):
                if mid_nl(t, a + j, b) == 0 and word_inside(t, a + j, b) == 0:
                    sc: int = brk_score(t, a + j - 1, b)
                    cost: float = 0.0
                    if sc >= 2:
                        cost = abs(float(f) - tgt) - float(sc * 8)
                    elif punct_only == 1:
                        cost = 9999.0                # 主行只认标点
                    else:
                        cost = abs(float(f) - tgt) + 40.0    # 译文行退到最近字界
                    if cost < 9000.0 and (best < 0 or cost < bestc):
                        best = j
                        bestc = cost
            j = j + 1
        if best < 0:
            int_array_set(res, 0, -1)
            return res
        int_array_set(res, m, a + best)
        prev = best
        m = m + 1
    return res


def build_cuts(t: str, seps: list[int], nl: int, dom: int, k: int) -> list:
    "每行按同一份数拆；主行（原话那行）只按标点断，译文行就近字界断"
    cuts = py_list()
    i: int = 0
    while i < nl:
        a: int = int_array_ref(seps, i * 2)
        b: int = int_array_ref(seps, i * 2 + 1)
        cp: list[int] = cut_points(t, a, b, k, CUT_MIN, 0)
        if i == dom:
            cp = cut_points(t, a, b, k, CUT_MIN, 1)
        if int_array_ref(cp, 0) < 0:
            return cuts
        cuts = py_list_append(cuts, cp)
        i = i + 1
    return cuts


def piece_text(t: str, a: int, b: int) -> str:
    "取 t[a:b] 这一片文本，去掉首尾空格"
    i: int = a
    j: int = b
    while i < j:
        c: int = str_code_at(t, i)
        if c != 32 and c != 9:
            break
        i = i + 1
    while j > i:
        c = str_code_at(t, j - 1)
        if c != 32 and c != 9:
            break
        j = j - 1
    if j <= i:
        return ""
    return str_slice(t, i, j)


def emit_one(p, s: float, e: float, out):
    "写回一条 Dialogue（时间已校正）：长段按标点拆成多段，各语言行同步拆"
    np_: int = py_list_length(p)
    t: str = py_list_ref(p, 9)
    q: int = 10
    while q < np_:
        t = t + "," + py_list_ref(p, q)
        q = q + 1
    dur: float = e - s
    # 分行：\N（反斜杠 + N）切行，记录每行 [a,b)
    n: int = str_length(t)
    nl: int = 0
    seps: list[int] = make_int_array(64)
    cells: list[int] = make_int_array(32)
    st: int = 0
    i: int = 0
    while i < n:
        if str_code_at(t, i) == 92 and i + 1 < n and str_code_at(t, i + 1) == 78:
            int_array_set(seps, nl * 2, st)
            int_array_set(seps, nl * 2 + 1, i)
            int_array_set(cells, nl, line_cells(t, st, i))
            nl = nl + 1
            i = i + 2
            st = i
        else:
            i = i + 1
    int_array_set(seps, nl * 2, st)
    int_array_set(seps, nl * 2 + 1, n)
    int_array_set(cells, nl, line_cells(t, st, n))
    nl = nl + 1
    ref: int = int_array_ref(cells, 0)
    k: int = 1
    if dur > SPLIT_MAX:
        while float(k) * SPLIT_MAX < dur and k < SPLIT_PIECES:
            k = k + 1
        while k > 1 and ref < CUT_MIN * k:
            k = k - 1
    if k < 2:
        out = py_list_append(out, dialogue_line(p, s, e, t))
        return out
    dom: int = 0
    i = 1
    while i < nl:
        if int_array_ref(cells, i) > int_array_ref(cells, dom):
            dom = i
        i = i + 1
    kk: int = k
    cuts = py_list()
    got: int = 1
    while kk > 1:
        cuts = build_cuts(t, seps, nl, dom, kk)
        if py_list_length(cuts) == nl:
            got = kk
            kk = 0
        else:
            kk = kk - 1
    if got < 2:
        out = py_list_append(out, dialogue_line(p, s, e, t))
        return out
    # 按主行的 cells 比例分配时长
    refc: list[int] = py_list_ref(cuts, dom)
    tot: int = int_array_ref(refc, got) - int_array_ref(refc, 0)
    m: int = 0
    cur: float = s
    while m < got:
        w: int = int_array_ref(refc, m + 1) - int_array_ref(refc, m)
        share: float = 0.0
        if tot > 0:
            share = dur * float(w) / float(tot)
        s0: float = cur
        e0: float = e
        if m < got - 1:
            e0 = s0 + share
            if e0 > e - 0.3:
                e0 = e - 0.3
            if e0 < s0 + 0.3:
                e0 = s0 + 0.3
            cur = e0 + 0.02
        piece: str = ""
        li: int = 0
        while li < nl:
            cp: list[int] = py_list_ref(cuts, li)
            sub: str = piece_text(t, int_array_ref(cp, m), int_array_ref(cp, m + 1))
            if str_length(sub) > 0:
                if str_length(piece) > 0:
                    piece = piece + "\\N"
                piece = piece + sub
            li = li + 1
        out = py_list_append(out, dialogue_line(p, s0, e0, piece))
        m = m + 1
    return out


def dialogue_line(p, s: float, e: float, text: str) -> str:
    "拼一条 Dialogue：p[0..8] + 起止 + 文本"
    head: str = py_list_ref(p, 0) + "," + fmt_ts(s) + "," + fmt_ts(e)
    q: int = 3
    while q < 9:
        head = head + "," + py_list_ref(p, q)
        q = q + 1
    return head + "," + text


def retime(ass: str, wav: str, dry: int) -> int:
    h: ptr = aw_open(wav)
    nsm: int = aw_len(h)
    if nsm <= 0:
        print("读不了音轨: " + wav)
        return 1
    sr: int = aw_rate(h)
    hh: int = int(HOP * float(sr))
    if hh < 1:
        hh = 1
    nfr: int = int(nsm / hh)

    e2: list[float] = frames_rms(h, nsm, hh)
    aw_close(h)
    fl: float = percentile30(e2, nfr)
    thr2: float = fl * 9.0
    if thr2 < 0.000036:
        thr2 = 0.000036
    o: list[int] = merge_runs(build_mask(e2, nfr, thr2), nfr)
    cnt: int = int(int_array_ref(o, nfr + 1) / 2)
    m: list[int] = mask_from_runs(o, nfr)

    thr: float = sqrt(thr2)
    print("音轨 " + float_fixed(float(nsm) / float(sr), 1) + "s  发声段 " +
          string_of_int(voice_runs(o, cnt)) + " 段  阈值 " + float_fixed(thr, 4))

    text: str = read_text_file(ass)
    lines = list_to_py_list(str_split(text, "\n"))
    nline: int = list_length(lines)

    # 第一遍：抽原始起止
    raw_s: list[float] = make_float_array(nline)
    raw_e: list[float] = make_float_array(nline)
    fs: list[float] = make_float_array(nline)
    fe: list[float] = make_float_array(nline)
    nraw: int = 0
    i: int = 0
    while i < nline:
        l: str = list_ref(lines, i)
        if str_starts_with(l, "Dialogue:"):
            p = list_to_py_list(str_split(l, ","))
            if py_list_length(p) >= 3:
                float_array_set(raw_s, nraw, parse_ts(py_list_ref(p, 1)))
                float_array_set(raw_e, nraw, parse_ts(py_list_ref(p, 2)))
                nraw = nraw + 1
        i = i + 1

    na: int = 0
    nb: int = 0
    nh: int = 0
    nt: int = 0
    j: int = 0
    while j < nraw:
        st: float = float_array_ref(raw_s, j)
        en: float = float_array_ref(raw_e, j)
        ns: float = snap_run(o, cnt, st, 1, SNAP)
        if ns < 0.0:
            ns = st
        else:
            ns = ns - LEAD
        prev: float = -1.0
        if j > 0:
            prev = float_array_ref(fe, j - 1)
        if ns < prev + 0.02:
            ns = prev + 0.02
        ne: float = snap_run(o, cnt, en, 0, SNAP)
        if ne < 0.0:
            ne = en
        else:
            ne = ne + TAIL
        if j + 1 < nraw:
            lim: float = float_array_ref(raw_s, j + 1) - 0.02
            if ne > lim:
                ne = lim
        if ne < ns + 0.5:
            ne = ns + 0.5
        # 兜底：起点不能落在静音里 —— 优先向前找真正的开口点（Whisper 常把句首
        # 静音一并算进段时间，导致字幕提前几百毫秒蹦出来），找不到再用就近发声帧
        ii: int = int(round(ns / HOP))
        if ii >= 0 and ii < nfr and int_array_ref(m, ii) == 0:
            lim_s: float = 0.0
            if j + 1 < nraw:
                lim_s = float_array_ref(raw_s, j + 1) - 0.05
            vn: float = next_onset(o, cnt, ns, REACH)
            if vn >= 0.0 and (lim_s <= 0.0 or vn <= lim_s):
                ns = vn - LEAD
            else:
                v: float = nearest_voice(m, nfr, ns, 0.8)
                if v >= 0.0 and abs(v - ns) <= 0.6:
                    ns = v - LEAD
            if ns < prev + 0.02:
                ns = prev + 0.02
        ie: int = int(round(ne / HOP))
        if ie > nfr - 1:
            ie = nfr - 1
        if ie >= 0 and int_array_ref(m, ie) == 0:
            vp: float = prev_offset(o, cnt, ne, REACH)
            if vp >= 0.0 and vp > ns + 0.2:
                ne = vp + TAIL
            else:
                v2: float = nearest_voice(m, nfr, ne, 0.8)
                if v2 >= 0.0 and abs(v2 - ne) <= 0.6:
                    ne = v2 + TAIL
        if ne < ns + 0.5:
            ne = ns + 0.5
        if ns < st - 0.65:
            ns = st - 0.65
        if ns > st + REACH + 0.2:
            ns = st + REACH + 0.2
        if ne < en - REACH - 0.2:
            ne = en - REACH - 0.2
        if ne > en + 0.65:
            ne = en + 0.65
        if ne < ns + 0.4:
            ne = ns + 0.4
        # 段内首末发声点修剪：Whisper 常把大段静音/配乐并进同一段（见过 18~24s 的段），
        # 字幕就会提前好几秒蹦出来；尾部也会拖很久。按段内真正的发声区间再裁一遍。
        i0: int = int(round(ns / HOP))
        if i0 < 0:
            i0 = 0
        i1: int = int(round(ne / HOP))
        if i1 > nfr - 1:
            i1 = nfr - 1
        # 段内相对门限：环境声/配乐常常刚过全局阈值，光看全局阈值切不干净（实测
        # 有整段提前 3 秒以上的），这里再用段内峰值 -18dB 复查一遍，并要求连续 50ms。
        pk: float = 0.0
        kk = i0
        while kk <= i1:
            x: float = float_array_ref(e2, kk)
            if x > pk:
                pk = x
            kk = kk + 1
        tin: float = pk / 64.0
        if tin < thr2:
            tin = thr2
        f0: int = -1
        f1: int = -1
        kk = i0
        while kk <= i1:
            ok: int = 1
            kx: int = kk
            while kx < kk + 5:
                if kx > i1 or float_array_ref(e2, kx) < tin:
                    ok = 0
                    kx = kk + 5
                else:
                    kx = kx + 1
            if ok == 1:
                if f0 < 0:
                    f0 = kk
                break
            kk = kk + 1
        # 收声点要求更长的连续发声（150ms）：段尾常有一个孤立的噪声尖峰/气口，
        # 按 50ms 判会把段尾一直拖到它上面（长段挂屏十几秒的元凶）。
        kk = i1
        while kk >= i0:
            ok = 1
            kx = kk
            while kx < kk + 15:
                if kx > i1 or float_array_ref(e2, kx) < tin:
                    ok = 0
                    kx = kk + 15
                else:
                    kx = kx + 1
            if ok == 1:
                f1 = kk + 14
                if f1 > i1:
                    f1 = i1
                break
            kk = kk - 1
        if f0 >= 0:
            hs: float = float(f0) * HOP - LEAD
            he2: float = float(f1) * HOP + TAIL
            if hs > ns + 0.12:
                ns = hs
                nh = nh + 1
            if he2 < ne - 0.30:
                ne = he2
                nt = nt + 1
            lim_n: float = 1.0e9
            if j + 1 < nraw:
                lim_n = float_array_ref(raw_s, j + 1) - 0.02
            if ne - ns < 0.70:
                ne = ns + 0.70
                if ne > lim_n:
                    ne = lim_n
                    if ne - ns < 0.50 and ns > st - 0.30:
                        ns = ne - 0.50
                        if ns < st - 0.30:
                            ns = st - 0.30
        float_array_set(fs, j, ns)
        float_array_set(fe, j, ne)
        if abs(ns - st) > 0.1:
            na = na + 1
        if abs(ne - en) > 0.1:
            nb = nb + 1
        j = j + 1

    # clamp 可能把相邻段挤重叠，统一压一遍
    j = 0
    while j + 1 < nraw:
        a0: float = float_array_ref(fs, j)
        b0: float = float_array_ref(fe, j)
        a1: float = float_array_ref(fs, j + 1)
        b1: float = float_array_ref(fe, j + 1)
        lim2: float = a0 + 0.3
        if a1 < lim2 + 0.02:
            a1 = lim2 + 0.02
            if b1 < lim2 + 0.42:
                b1 = lim2 + 0.42
            float_array_set(fs, j + 1, a1)
            float_array_set(fe, j + 1, b1)
        if b0 > a1 - 0.02:
            b0 = a1 - 0.02
            float_array_set(fe, j, b0)
        j = j + 1

    # 统计
    ds: list[float] = make_float_array(nraw)
    sm: float = 0.0
    se: float = 0.0
    dmin: float = 999.0
    dmax: float = -999.0
    ov: int = 0
    j = 0
    while j < nraw:
        dsv: float = float_array_ref(fs, j) - float_array_ref(raw_s, j)
        dev: float = float_array_ref(fe, j) - float_array_ref(raw_e, j)
        float_array_set(ds, j, dsv)
        sm = sm + dsv
        se = se + dev
        if dsv < dmin:
            dmin = dsv
        if dsv > dmax:
            dmax = dsv
        if j + 1 < nraw and float_array_ref(fe, j) > float_array_ref(fs, j + 1) + 0.001:
            ov = ov + 1
        j = j + 1
    if nraw > 0:
        print("段数 " + string_of_int(nraw) + "  起点位移 " + float_fixed(sm / float(nraw), 3) +
              " 中位 " + float_fixed(median_of(ds, nraw), 3) +
              " [" + float_fixed(dmin, 2) + "," + float_fixed(dmax, 2) + "]  终点位移 " +
              float_fixed(se / float(nraw), 3))
        print("  起点挪动 >0.1s: " + string_of_int(na) + " 段   终点 >0.1s: " +
              string_of_int(nb) + " 段   起点内裁 " + string_of_int(nh) + " 段   终点内裁 " +
              string_of_int(nt) + " 段   段间重叠 " + string_of_int(ov) + " 处")

    if dry == 1:
        print("dry-run：未写回")
        return 0

    # 第二遍：改写 Dialogue 行
    out = py_list()
    nsp: int = 0
    k: int = 0
    i = 0
    while i < nline:
        l: str = list_ref(lines, i)
        if not str_starts_with(l, "Dialogue:"):
            out = py_list_append(out, l)
        else:
            p = list_to_py_list(str_split(l, ","))
            np_: int = py_list_length(p)
            if np_ < 10 or k >= nraw:
                out = py_list_append(out, l)
            else:
                n0: int = py_list_length(out)
                out = emit_one(p, float_array_ref(fs, k), float_array_ref(fe, k), out)
                nsp = nsp + py_list_length(out) - n0 - 1
                k = k + 1
        i = i + 1

    res: str = str_join(out, "\n")
    if not str_ends_with(res, "\n"):
        res = res + "\n"
    if aw_bom(ass) == 1:        # read_text_file 吃掉 BOM，写回时补上
        res = "\ufeff" + res
    fp = file_open(ass, "w")
    file_write(fp, res)
    file_close(fp)
    if nsp > 0:
        print("  长段拆分 +" + string_of_int(nsp) + " 段")
    print("已写回 " + ass + "（" + string_of_int(py_list_length(out)) + " 行）")
    return 0


def main():
    args = list_to_py_list(argv())
    n: int = py_list_length(args)
    if n < 3:
        print("用法: ass_retime <字幕.ass> <音轨.wav> [--dry-run|--stats]")
        return
    ass: str = py_list_ref(args, 1)
    wav: str = py_list_ref(args, 2)
    dry: int = 0
    i: int = 3
    while i < n:
        a: str = py_list_ref(args, i)
        if a == "--dry-run" or a == "--stats":
            dry = 1
        i = i + 1
    if not os_file_exists(ass):
        print("字幕不存在: " + ass)
        return
    if not os_file_exists(wav):
        print("音轨不存在: " + wav)
        return
    retime(ass, wav, dry)
