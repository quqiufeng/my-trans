// llm_capi.cpp — Hunyuan-MT (llama.cpp 服务) 的 C ABI 封装
//
// 自写最小 HTTP/1.1 POST 客户端（POSIX socket），无 libcurl 依赖；
// JSON 用 nlohmann/json 构造与解析。
//
// 翻译策略（借鉴 BaoCut 字幕管线）：
//   1) 整句翻译：把连续字幕条按「句末标点 / 停顿 / 说话人切换」聚合成完整句子，
//      整句送模型，避免逐条碎片翻译导致的断句错误与上下文缺失。
//   2) 确定性回切：按各条原文字数比例，把整句译文用「目标语切分器」切回同样的
//      条数，时间轴不变；只在合法缝（不在词内、不悬标点）切。
//   3) 顺句驱动：可选（SUB_ORDER_HINT=1）提示模型尽量贴近源语小句顺序，
//      使每条译文与当时说的话对得上。
//
// 整句聚合默认按源语文字自动选择：拉丁字母等「以空格分词」的语言（英/法/德…）
// Whisper 常把一句切成多条，聚合收益大；中日韩等「不分词」语言的 Whisper 分段
// 往往已是短语级，强行聚合再回切会拆散专名、错位时间轴，因此默认逐条翻译。
//
// 可用环境变量（都有默认值）：
//   SUB_GROUP      -1|0|1   整句翻译：-1 自动（默认），0 关，1 强开
//   SUB_PAUSE      秒        句间停顿阈值，默认 0.7
//   SUB_MAX_LINES  条        单句最多聚合几条字幕，默认 8
//   SUB_MAX_CHARS  字        单句最多聚合多少字，默认 400
//   SUB_ORDER_HINT 1|0       是否加「贴近源语顺序」提示，默认 0
//   SUB_MARK       1|0       组内加 [n] 行号标记，整组一次翻译并逐行对齐，默认 1
#include "llm.h"

#include <nlohmann/json.hpp>

#include <sys/socket.h>
#include <netdb.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>
#include <algorithm>

using json = nlohmann::json;

namespace {

std::mutex g_mutex;

struct Url {
  std::string host = "127.0.0.1";
  int port = 8080;
  std::string base = "/v1";
};

Url ParseUrl(const std::string& url) {
  Url u;
  std::string s = url;
  if (s.rfind("http://", 0) == 0) s = s.substr(7);
  else if (s.rfind("https://", 0) == 0) s = s.substr(8);
  size_t slash = s.find('/');
  std::string hostport = (slash == std::string::npos) ? s : s.substr(0, slash);
  u.base = (slash == std::string::npos) ? "" : s.substr(slash);
  size_t colon = hostport.find(':');
  if (colon == std::string::npos) {
    u.host = hostport;
  } else {
    u.host = hostport.substr(0, colon);
    u.port = std::atoi(hostport.c_str() + colon + 1);
  }
  if (u.base.empty()) u.base = "/v1";
  return u;
}

Url BaseUrl() {
  const char* e = std::getenv("LLM_HOST");
  return ParseUrl(e ? e : "http://127.0.0.1:8080/v1");
}

std::string Model() {
  const char* e = std::getenv("LLM_MODEL");
  return e ? e : "hunyuan-mt";
}

int EnvInt(const char* name, int def) {
  const char* e = std::getenv(name);
  if (!e || !e[0]) return def;
  return std::atoi(e);
}

double EnvDouble(const char* name, double def) {
  const char* e = std::getenv(name);
  if (!e || !e[0]) return def;
  return std::atof(e);
}

bool SendAll(int fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, 0);
    if (n <= 0) return false;
    sent += (size_t)n;
  }
  return true;
}

// 解析 chunked 传输编码
std::string Dechunk(const std::string& body) {
  std::string out;
  size_t i = 0;
  while (i < body.size()) {
    size_t eol = body.find("\r\n", i);
    if (eol == std::string::npos) break;
    std::string szline = body.substr(i, eol - i);
    size_t sc = szline.find(';');
    if (sc != std::string::npos) szline = szline.substr(0, sc);
    long sz = std::strtol(szline.c_str(), nullptr, 16);
    if (sz <= 0) break;
    size_t start = eol + 2;
    out.append(body, start, (size_t)sz);
    i = start + (size_t)sz + 2;  // skip data + CRLF
  }
  return out;
}

std::string Lower(std::string s) {
  for (char& c : s) c = (char)tolower((unsigned char)c);
  return s;
}

bool HttpPost(const std::string& path, const std::string& body, std::string& out) {
  Url u = BaseUrl();
  struct addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(u.host.c_str(), std::to_string(u.port).c_str(), &hints, &res) != 0)
    return false;
  int fd = -1;
  for (auto* p = res; p; p = p->ai_next) {
    fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (fd < 0) continue;
    if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
    ::close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  if (fd < 0) return false;

  std::string req = "POST " + path + " HTTP/1.1\r\n";
  req += "Host: " + u.host + ":" + std::to_string(u.port) + "\r\n";
  req += "Content-Type: application/json\r\n";
  req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  req += "Connection: close\r\n\r\n";
  req += body;
  bool ok = SendAll(fd, req.data(), req.size());

  std::string resp;
  if (ok) {
    char buf[16384];
    ssize_t n;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, (size_t)n);
  }
  ::close(fd);
  if (!ok || resp.empty()) return false;

  size_t hdr_end = resp.find("\r\n\r\n");
  if (hdr_end == std::string::npos) return false;
  std::string headers = Lower(resp.substr(0, hdr_end));
  std::string raw = resp.substr(hdr_end + 4);

  if (headers.find("transfer-encoding: chunked") != std::string::npos) {
    out = Dechunk(raw);
  } else {
    out = raw;
  }
  return true;
}

std::string Trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

std::string StripTags(const std::string& s) {
  std::string o;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '{') {
      while (i < s.size() && s[i] != '}') ++i;
      continue;
    }
    o += s[i];
  }
  return o;
}

std::string CleanAssText(std::string t) {
  std::string o;
  for (size_t i = 0; i < t.size(); ++i) {
    if (t[i] == '\\' && i + 1 < t.size() && (t[i + 1] == 'N' || t[i + 1] == 'n')) {
      o += ' ';
      ++i;
    } else {
      o += t[i];
    }
  }
  return Trim(StripTags(o));
}

// 把译文放回 ASS 文本域：去掉换行/大括号覆盖标记，保留字符本身。
std::string SanitizeAssText(std::string t) {
  std::string o;
  for (size_t i = 0; i < t.size(); ++i) {
    char c = t[i];
    if (c == '\r' || c == '\n') { o += ' '; continue; }
    if (c == '{') { while (i < t.size() && t[i] != '}') ++i; continue; }
    if (c == '\\' && i + 1 < t.size() && (t[i + 1] == 'N' || t[i + 1] == 'n')) { o += ' '; ++i; continue; }
    o += c;
  }
  return Trim(o);
}

std::vector<std::string> SplitN(const std::string& s, char sep, size_t n) {
  std::vector<std::string> out;
  size_t start = 0;
  while (out.size() + 1 < n) {
    size_t p = s.find(sep, start);
    if (p == std::string::npos) break;
    out.push_back(s.substr(start, p - start));
    start = p + 1;
  }
  out.push_back(s.substr(start));
  return out;
}

std::string LangName(const std::string& code) {
  static const std::vector<std::pair<std::string, std::string>> m = {
      {"zh", "Chinese"},   {"en", "English"},    {"ja", "Japanese"},
      {"ko", "Korean"},    {"fr", "French"},     {"de", "German"},
      {"es", "Spanish"},   {"ru", "Russian"},    {"it", "Italian"},
      {"pt", "Portuguese"},{"ar", "Arabic"},     {"th", "Thai"},
      {"vi", "Vietnamese"},{"id", "Indonesian"}};
  for (auto& p : m)
    if (p.first == code) return p.second;
  return code;
}

// ---------------------- UTF-8 与目标语切分器 ----------------------

std::vector<std::string> Utf8Split(const std::string& s) {
  std::vector<std::string> out;
  for (size_t i = 0; i < s.size();) {
    unsigned char c = (unsigned char)s[i];
    size_t len = 1;
    if (c >= 0xF0) len = 4;
    else if (c >= 0xE0) len = 3;
    else if (c >= 0xC0) len = 2;
    if (i + len > s.size()) len = 1;
    out.push_back(s.substr(i, len));
    i += len;
  }
  return out;
}

unsigned int Utf8Decode(const std::string& ch) {
  unsigned char c = (unsigned char)ch[0];
  if (c < 0x80) return c;
  if ((c >> 5) == 0x6 && ch.size() >= 2)
    return ((unsigned int)(c & 0x1F) << 6) | ((unsigned char)ch[1] & 0x3F);
  if ((c >> 4) == 0xE && ch.size() >= 3)
    return ((unsigned int)(c & 0x0F) << 12) | (((unsigned char)ch[1] & 0x3F) << 6) |
           ((unsigned char)ch[2] & 0x3F);
  if ((c >> 3) == 0x1E && ch.size() >= 4)
    return ((unsigned int)(c & 0x07) << 18) | (((unsigned char)ch[1] & 0x3F) << 12) |
           (((unsigned char)ch[2] & 0x3F) << 6) | ((unsigned char)ch[3] & 0x3F);
  return c;
}

bool IsSpace(unsigned int c) { return c == ' ' || c == '\t' || c == 0x3000; }

bool IsCjk(unsigned int c) {
  return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF) ||
         (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) ||
         (c >= 0xFF00 && c <= 0xFFEF) || (c >= 0xAC00 && c <= 0xD7AF) ||
         (c >= 0x3000 && c <= 0x303F);
}

// 「字」：汉字/假名/谚文（全角标点、※、… 之类不算）
bool IsCjkWord(unsigned int c) {
  return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF) ||
         (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) ||
         (c >= 0xAC00 && c <= 0xD7AF);
}

bool IsOpening(unsigned int c) {
  switch (c) {
    case '(': case '[': case '{': case '<': case '"': case '\'':
    case 0x2018: case 0x201C: case 0x300C: case 0x300E: case 0x3010:
    case 0xFF08: case 0x300A: case 0x3008: case 0xFF5B: case 0x3014:
      return true;
  }
  return false;
}

bool IsClosing(unsigned int c) {
  switch (c) {
    case ')': case ']': case '}': case '>': case '"': case '\'':
    case '.': case ',': case '!': case '?': case ';': case ':':
    case 0x2019: case 0x201D: case 0x300D: case 0x300F: case 0x3011:
    case 0xFF09: case 0x300B: case 0x3009: case 0xFF5D: case 0x3015:
    case 0x3002: case 0xFF0C: case 0xFF01: case 0xFF1F: case 0xFF1B:
    case 0xFF1A: case 0x3001: case 0x2026:
      return true;
  }
  return false;
}

bool IsWordChar(unsigned int c) {
  return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
         (c >= 'a' && c <= 'z') || c == '_' || c == '\'';
}

bool IsTrailCloser(unsigned int c) {
  switch (c) {
    case ')': case ']': case '}': case '>': case '"': case '\'':
    case 0x2019: case 0x201D: case 0x300D: case 0x300F: case 0x3011:
    case 0xFF09: case 0x300B: case 0x3009: case 0xFF5D: case 0x3015:
      return true;
  }
  return false;
}

bool IsTerminal(unsigned int c) {
  return c == '.' || c == '!' || c == '?' || c == 0x3002 || c == 0xFF01 ||
         c == 0xFF1F || c == 0x2026;
}

bool IsClausePunct(unsigned int c) {
  switch (c) {
    case ',': case ';': case ':':
    case 0xFF0C: case 0x3001: case 0xFF1B: case 0xFF1A:
      return true;
  }
  return false;
}

// 两个码点之间能否断行（不切断词、不悬标点）。
bool AllowedBreak(unsigned int a, unsigned int b) {
  if (IsSpace(a) || IsSpace(b)) return true;         // 空白处总能切
  if (IsOpening(a)) return false;                    // 开括号/引号后不切
  if (IsClosing(b)) return false;                    // 闭标点/句读前不切
  if (IsWordChar(a) && IsWordChar(b)) return false;  // 词内、数字内不切
  if ((a >= '0' && a <= '9') && (b == '%' || b == 0xFF05)) return false;
  return true;
}

// 判定一行原文是否以句末标点收尾（忽略尾随引号/括号）。
bool EndsSentence(const std::string& s) {
  std::vector<std::string> ch = Utf8Split(s);
  for (int i = (int)ch.size() - 1; i >= 0; --i) {
    unsigned int c = Utf8Decode(ch[i]);
    if (IsSpace(c) || IsTrailCloser(c)) continue;
    return IsTerminal(c);
  }
  return false;
}

// "0:00:04.19" -> 秒
double ParseAssTime(const std::string& t) {
  int h = 0, m = 0;
  double s = 0;
  if (std::sscanf(t.c_str(), "%d:%d:%lf", &h, &m, &s) != 3) return 0;
  return h * 3600.0 + m * 60.0 + s;
}

// 把整句译文按 weights 比例切成等量片；只在合法缝切，尽量贴标点。
std::vector<std::string> SplitByWeights(const std::string& text,
                                        const std::vector<size_t>& weights) {
  std::vector<std::string> chars = Utf8Split(text);
  int L = (int)chars.size();
  int k = (int)weights.size();
  std::vector<std::string> out;
  if (k <= 1 || L == 0) { out.push_back(Trim(text)); return out; }

  if (L <= k) {  // 字太少：逐字分配，其余为空
    for (int i = 0; i < k; ++i) out.push_back(i < L ? chars[i] : std::string());
    return out;
  }

  std::vector<int> cand;
  for (int p = 1; p < L; ++p) {
    if (AllowedBreak(Utf8Decode(chars[p - 1]), Utf8Decode(chars[p]))) cand.push_back(p);
  }

  long W = 0;
  for (size_t w : weights) W += (long)std::max<size_t>(w, 1);

  std::vector<int> cuts;
  long cum = 0;
  for (int i = 0; i < k - 1; ++i) {
    cum += (long)std::max<size_t>(weights[i], 1);
    double target = (double)L * (double)cum / (double)W;
    int lo = cuts.empty() ? 1 : cuts.back() + 1;
    int hi = L - (k - 1 - i);
    if (hi < lo) hi = lo;
    int best = -1;
    double best_cost = 1e18;
    for (int c : cand) {
      if (c < lo) continue;
      if (c > hi) break;
      unsigned int prev = Utf8Decode(chars[c - 1]);
      double cost = std::fabs((double)c - target);
      if (IsTerminal(prev)) cost -= 6.0;       // 优先在句末标点后切
      else if (IsClausePunct(prev)) cost -= 3.0;  // 其次从句标点
      if (cost < best_cost) { best_cost = cost; best = c; }
    }
    if (best < 0) {
      best = (int)std::lround(target);
      if (best < lo) best = lo;
      if (best > hi) best = hi;
    }
    cuts.push_back(best);
  }

  int prev = 0;
  for (int i = 0; i < k; ++i) {
    int end = (i < k - 1) ? cuts[i] : L;
    std::string piece;
    for (int j = prev; j < end; ++j) piece += chars[j];
    out.push_back(Trim(piece));
    prev = end;
  }
  return out;
}

std::string ReadFile(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return "";
  std::string s;
  char buf[8192];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
  std::fclose(f);
  if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB &&
      (unsigned char)s[2] == 0xBF)
    s = s.substr(3);
  return s;
}

std::vector<std::string> SplitLines(const std::string& s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    size_t p = s.find('\n', start);
    if (p == std::string::npos) {
      out.push_back(s.substr(start));
      break;
    }
    out.push_back(s.substr(start, p - start));
    start = p + 1;
  }
  return out;
}

std::string BuildPrompt(const std::string& target_name, const std::string& text) {
  std::string p = "Translate the following segment into " + target_name +
                  ", without additional explanation.";
  if (EnvInt("SUB_ORDER_HINT", 0) != 0)
    p += " Keep the clause order close to the source.";
  p += "\n\n" + text;
  return p;
}

std::string CleanTranslation(std::string t);

std::string TranslateOne(const std::string& text, const std::string& target_name,
                           double temperature = 0.0) {
  json payload;
  payload["model"] = Model();
  payload["messages"] = json::array(
      {{{"role", "user"}, {"content", BuildPrompt(target_name, text)}}});
  payload["max_tokens"] = 2048;
  payload["temperature"] = temperature;

  std::string resp;
  if (!HttpPost(BaseUrl().base + "/chat/completions", payload.dump(), resp)) return "";
  try {
    json j = json::parse(resp);
    if (!j.contains("choices") || j["choices"].empty()) return "";
    return CleanTranslation(
        SanitizeAssText(j["choices"][0]["message"]["content"].get<std::string>()));
  } catch (const std::exception&) {
    return "";
  }
}

struct DialogueRow {
  std::string prefix;    // 字段 0..8 + ","
  std::string original;  // 原始文本域（含 \N 等）
  std::string src;       // CleanAssText 后的纯文本
  std::string actor;     // Name 字段
  double start = 0;
  double end = 0;
};


// 标记组的提示词：这些行是**同一个句子被切开的片段**，
// 必须整句连贯地译，再按片段边界切成同样条数，
// 否则模型会给每行各译出一个完整句子（意思重复、逐行不对应）。
// 归一化（只留字母数字与 CJK、转小写）用于判断「译文其实还是原文」或「两行译重了」
std::string NormKey(const std::string& s) {
  std::string o;
  for (size_t i = 0; i < s.size();) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80) {
      if (isalnum(c)) o += (char)tolower(c);
      ++i;
    } else {
      size_t n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
      // 只保留真正的字：全角逗号/句号/问号不参与比较，
      // 否则 "1,070." → "1,070。" 会被当成「已翻译」而漏过回显检查。
      if (IsCjkWord(Utf8Decode(s.substr(i, n)))) o += s.substr(i, n);
      i += n;
    }
  }
  return o;
}

bool HasAsciiAlpha(const std::string& s) {
  for (unsigned char c : s)
    if (c < 0x80 && isalpha(c)) return true;
  return false;
}

// 真正的「字」：汉字/假名/谚文。不含 0x3000 段与 0xFF00 段的全角标点，
// 否则 "Akron Capital？" 这种只把问号换成全角的也会被当成已译成中文。
bool HasCjk(const std::string& s) {
  for (const auto& ch : Utf8Split(s))
    if (IsCjkWord(Utf8Decode(ch))) return true;
  return false;
}

// ---------------- 折行：长句按显示宽度折行 ----------------
// 1920 宽、字号 46 时一行理论上放得下约 40 个汉字，但贴满屏很难读，
// 惯例是每行控制在 20 出头；超出就折行，最多 3 行（再多宁可略挤）。
// 阈值可用 SUB_WRAP_CN / SUB_WRAP_EN 调（cells：汉字 2、ASCII 1）。
int CellOf(const std::string& ch) { return Utf8Decode(ch) < 0x80 ? 1 : 2; }

// 按字面 "\N" 切成多行（原文里可能有 Whisper 自带的换行）
std::vector<std::string> SplitLiteralN(const std::string& text) {
  std::vector<std::string> out;
  size_t p = 0;
  for (;;) {
    size_t q = text.find("\\N", p);
    if (q == std::string::npos) { out.push_back(text.substr(p)); break; }
    out.push_back(text.substr(p, q - p));
    p = q + 2;
  }
  return out;
}

int CellsOfStr(const std::string& s) {
  int c = 0;
  for (const auto& ch : Utf8Split(s)) c += CellOf(ch);
  return c;
}

// 折行：等分成 k 片，且每片的显示宽度不越过 max_cells。
// 切点偏好与 SplitByWeights 一致（按字序位置贴近目标、句末标点优先），
// 只多加两条硬约束：不超宽、尽量不在括号/引号里开刀。
// 原来的毛病是「贴标点」会把某行撑到 66 cells（cn_max=60 也照出），
// 以及在 “Levian Satanist”（一 | 种特定的…） 这种括号中间断开。
std::vector<std::string> SplitCapped(const std::string& text, int k, int max_cells,
                                    int max_lines) {
  std::vector<std::string> chars = Utf8Split(text), out;
  int L = (int)chars.size();
  if (k <= 1 || L == 0) { out.push_back(Trim(text)); return out; }
  std::vector<int> cum((size_t)L + 1, 0);   // cum[i] = 前 i 个字占的 cells
  for (int i = 0; i < L; ++i) cum[i + 1] = cum[i] + CellOf(chars[i]);

  std::vector<int> cand, depth_at;          // 合法缝 + 该处括号深度
  int depth = 0;
  for (int p = 1; p < L; ++p) {
    unsigned int a = Utf8Decode(chars[p - 1]), b = Utf8Decode(chars[p]);
    if (IsOpening(a) && !IsClosing(a)) ++depth;
    else if (IsClosing(a) && depth > 0) --depth;
    if (AllowedBreak(a, b)) { cand.push_back(p); depth_at.push_back(depth); }
  }

  std::vector<int> cuts;
  for (int i = 0; i < k - 1; ++i) {
    double target = (double)L * (double)(i + 1) / (double)k;
    int lo = cuts.empty() ? 1 : cuts.back() + 1;
    int hi = L - (k - 1 - i);
    if (hi < lo) hi = lo;
    int width_hi = lo;                      // 本行最多装到这儿（宽度上限）
    while (width_hi < L && cum[width_hi + 1] - cum[lo] <= max_cells) ++width_hi;
    int limit = std::min(hi, width_hi);
    // 剩下那截也得塞得进后面几行，否则最后一行照样超宽
    int tail_min = lo;
    while (tail_min < L && cum[L] - cum[tail_min] > max_cells * (k - 1 - i)) ++tail_min;
    int floor_pos = std::min(tail_min, limit);   // 实在挤不下就以 limit 为准
    if (floor_pos > lo) lo = floor_pos;
    int best = -1;
    for (int pass = 0; pass < 3 && best < 0; ++pass) {
      double best_cost = 1e18;
      for (size_t ci = 0; ci < cand.size(); ++ci) {
        int c = cand[ci];
        if (c < lo) continue;
        if (c > limit) break;
        if (pass == 0 && depth_at[ci] > 0) continue;   // 先躲开括号内部
        unsigned int prev = Utf8Decode(chars[c - 1]);
        double cost = std::fabs((double)c - target);
        if (IsTerminal(prev)) cost -= 6.0;             // 优先句末标点
        else if (IsClausePunct(prev)) cost -= 3.0;
        if (pass == 2) cost = (double)(limit - c);     // 兜底：越靠后越好
        if (cost < best_cost) { best_cost = cost; best = c; }
      }
    }
    if (best < 0) best = std::max(lo, limit);          // 一个合法缝都没有：硬切
    cuts.push_back(best);
  }
  int prev = 0;
  for (int i = 0; i < k; ++i) {
    int end = (i < k - 1) ? cuts[i] : L;
    std::string piece;
    for (int j = prev; j < end; ++j) piece += chars[j];
    out.push_back(Trim(piece));
    prev = end;
  }
  (void)max_lines;
  return out;
}

// 单行 → 若干行：行数按总宽度算（最多 max_lines 行，再多宁可略挤），
// 每行宽度不越过 max_cells。行数够但仍有行超宽（被括号/长词卡住）时，
// 加一行再试，最多到 max_lines。
std::vector<std::string> WrapOneLine(const std::string& line, int max_cells,
                                     int max_lines) {
  if (max_cells < 8) max_cells = 8;
  if (max_lines < 1) max_lines = 1;
  int cells = CellsOfStr(line);
  if (cells <= max_cells) return std::vector<std::string>(1, line);
  int k = (cells + max_cells - 1) / max_cells;
  if (k < 1) k = 1;
  if (k > max_lines) k = max_lines;   // 再多宁可略挤，别再往上堆
  for (int t = k; t <= max_lines; ++t) {
    std::vector<std::string> v = SplitCapped(line, t, max_cells, max_lines);
    bool ok = true;
    for (const auto& p : v) if (CellsOfStr(p) > max_cells) ok = false;
    if (ok) return v;
  }
  return SplitCapped(line, k, max_cells, max_lines);
}

// 拼接两行：拉丁字母/数字之间补一个空格，中日韩直接贴。
std::string JoinTwo(const std::string& a, const std::string& b) {
  if (a.empty()) return b;
  if (b.empty()) return a;
  std::vector<std::string> ca = Utf8Split(a), cb = Utf8Split(b);
  unsigned int la = Utf8Decode(ca.back()), fb = Utf8Decode(cb.front());
  bool space = IsWordChar(la) && IsWordChar(fb);
  return space ? a + " " + b : a + b;
}

// 合并两条字幕时用：吃掉前一条尾部的字面 \\N / 空白、后一条头部的空白，
// 否则中缝会留下 "\\N " 变成渲染时的空行和行首空格。
std::string JoinCueText(const std::string& a, const std::string& b) {
  std::string x = a, y = b;
  for (;;) {
    if (x.size() >= 2 && (x.compare(x.size() - 2, 2, "\\N") == 0 ||
                          x.compare(x.size() - 2, 2, "\\n") == 0)) {
      x.erase(x.size() - 2);
      continue;
    }
    std::vector<std::string> ch = Utf8Split(x);
    if (ch.empty()) break;
    if (IsSpace(Utf8Decode(ch.back()))) {
      x.erase(x.size() - ch.back().size());
      continue;
    }
    break;
  }
  for (;;) {
    if (y.size() >= 2 && (y.compare(0, 2, "\\N") == 0 || y.compare(0, 2, "\\n") == 0)) {
      y.erase(0, 2);
      continue;
    }
    std::vector<std::string> ch = Utf8Split(y);
    if (ch.empty()) break;
    if (IsSpace(Utf8Decode(ch.front()))) {
      y.erase(0, ch.front().size());
      continue;
    }
    break;
  }
  return JoinTwo(x, y);
}

// 合并两条字幕时，输出用的 prefix 也要跟着改：时间取 a 的起、b 的止，
// 其余字段（层/样式/边距）用 b 的。只改 r.start/r.end 是不够的 —— 真正写进
// ASS 的是 prefix 里那份时间。
std::string MergePrefix(const std::string& pa, const std::string& pb) {
  std::vector<std::string> fa = SplitN(pa, ',', 12), fb = SplitN(pb, ',', 12);
  if (fa.size() < 4 || fb.size() < 4) return pb;
  std::string out = fa[0] + "," + fa[1] + "," + fb[2];
  for (size_t i = 3; i < fb.size(); ++i) out += "," + fb[i];
  return out;
}

std::string JoinAll(const std::vector<std::string>& v) {
  std::string r;
  for (size_t i = 0; i < v.size(); ++i) r = i ? JoinTwo(r, v[i]) : v[i];
  return r;
}

// 折完再并：一行只剩五六个字，既浪费屏又断气，能并回邻行就并。
// 条件：至少一侧低于 min_cells，且并起来不超过 max_cells。
std::vector<std::string> MergeShortLines(std::vector<std::string> v,
                                         int max_cells, int min_cells,
                                         int max_lines) {
  if (min_cells > 0 && max_lines > 1) {
    bool changed = true;
    while (changed && (int)v.size() > 1) {
      changed = false;
      for (size_t i = 0; i + 1 < v.size(); ++i) {
        int a = CellsOfStr(v[i]), b = CellsOfStr(v[i + 1]);
        if (a >= min_cells && b >= min_cells) continue;
        std::string j = JoinTwo(v[i], v[i + 1]);
        if (CellsOfStr(j) > max_cells) continue;
        v[i] = j;
        v.erase(v.begin() + (long)i + 1);
        changed = true;
        break;
      }
    }
  }
  // 行数仍超上限（Whisper 自带 \N 会叠）：整段合起来重新均分，而不是硬并成一条。
  if (max_lines > 0 && (int)v.size() > max_lines) {
    std::string all = JoinAll(v);
    int total = CellsOfStr(all);
    int per = (total + max_lines - 1) / max_lines;
    if (per < max_cells) per = max_cells;
    return WrapOneLine(all, per, max_lines);
  }
  return v;
}

// 中文行按「cells」算（一个汉字 2）；英文行按字符算。
// SUB_WRAP_MIN_* 是「太短」的门槛，默认取上限的 45%，折完并回邻行。
std::string WrapAssText(const std::string& text, int max_lines = 0) {
  int cn_max = EnvInt("SUB_WRAP_CN", 60);   // 30 个汉字，约占屏 73%
  int en_max = EnvInt("SUB_WRAP_EN", 66);   // 66 个字符，约占屏 80%
  int cn_min = EnvInt("SUB_WRAP_MIN_CN", cn_max * 45 / 100);
  int en_min = EnvInt("SUB_WRAP_MIN_EN", en_max * 45 / 100);
  if (max_lines <= 0) max_lines = EnvInt("SUB_WRAP_MAXLINES", 3);   // 单语上限
  std::vector<std::string> lines = SplitLiteralN(text);
  std::vector<std::string> out;
  for (size_t i = 0; i < lines.size(); ++i) {
    if (lines[i].empty()) continue;
    std::vector<std::string> w = WrapOneLine(lines[i], cn_max, max_lines);
    for (size_t j = 0; j < w.size(); ++j)
      if (!w[j].empty()) out.push_back(w[j]);
  }
  bool cjk = HasCjk(text);
  out = MergeShortLines(out, cjk ? cn_max : en_max, cjk ? cn_min : en_min,
                        max_lines);
  std::string r;
  for (size_t i = 0; i < out.size(); ++i) {
    if (i) r += "\\N";
    r += out[i];
  }
  return r;
}

void EmitRow(const DialogueRow& r, const std::string& trans, std::string& events) {
  bool dual = !(trans.empty() || trans == r.src);
  // 双语时原文只是参照，压到 2 行（最多 2+3=5 行里中文占大头），
  // 单语才有资格吃满 3 行。
  int orig_lines = dual ? EnvInt("SUB_WRAP_MAXLINES_ORIG", 2)
                        : EnvInt("SUB_WRAP_MAXLINES", 3);
  std::string orig = WrapAssText(r.original, orig_lines);
  if (!dual)
    events += r.prefix + orig + "\n";
  else
    events += r.prefix + orig + "\\N" + WrapAssText(trans) + "\n";
}

// 目标语言是不是中文（决定「译文里必须出现汉字」这条硬检查）
bool WantsCjkTarget(const std::string& target) {
  std::string t;
  for (char c : target) t += (char)tolower((unsigned char)c);
  return t.find("chinese") != std::string::npos ||
         t.find("zh") != std::string::npos || t.find("中") != std::string::npos;
}

// 原文没有括号，译文里却冒出的括注 —— 模型自己加的，不是原文有的。
// 两种都该剪：英文原名回显（Kid Rock（Kid Rock）是我见过最穷的人）、
// 以及备注（（此处“that’s…”后内容似乎被省略了））。括号里若有中文解释
// （（一种特定的撒旦主义派别））就先留着，删了会丢信息。
bool HasParenChar(const std::string& s) {
  return s.find("（") != std::string::npos || s.find('(') != std::string::npos ||
         s.find("【") != std::string::npos || s.find('[') != std::string::npos;
}

bool NoteBracketInner(const std::string& inner) {
  if (!HasCjk(inner)) return true;          // 纯英文回显，删
  static const char* marks[] = {"此处", "原文", "似乎", "省略", "截断", "无法确定",
                                "注：", "译注", "抱歉", "不确定", "漏掉", "缺失",
                                "难以判断", "内容不全"};
  for (const char* m : marks)
    if (inner.find(m) != std::string::npos) return true;
  return false;
}

std::string StripStrayNotes(const std::string& src, std::string t) {
  if (t.empty() || HasParenChar(src)) return t;     // 原文自有括号 → 不碰
  std::vector<std::string> ch = Utf8Split(t);
  std::vector<std::string> keep;
  bool cut = false;
  for (size_t i = 0; i < ch.size(); ++i) {
    unsigned int c = Utf8Decode(ch[i]);
    bool open_full = (c == 0xFF08), open_ascii = (c == '(');
    if (!open_full && !open_ascii) { keep.push_back(ch[i]); continue; }
    unsigned int close_c = open_full ? 0xFF09 : ')';
    size_t j = i + 1;
    for (; j < ch.size(); ++j)
      if (Utf8Decode(ch[j]) == close_c) break;
    if (j >= ch.size()) { keep.push_back(ch[i]); continue; }   // 没有配对，原样留
    std::string inner;
    for (size_t k = i + 1; k < j; ++k) inner += ch[k];
    if (!NoteBracketInner(inner)) {                            // 有信息量：留着
      for (size_t k = i; k <= j; ++k) keep.push_back(ch[k]);
    } else {
      cut = true;                                              // 备注/回显：连括号一起剪
    }
    i = j;
  }
  if (!cut) return t;
  std::string r;
  for (const auto& x : keep) r += x;
  for (auto& pair : {std::pair<const char*, const char*>("，，", "，"),
                     {"。。", "。"}, {"，。", "。"}, {"、，", "，"},
                     {"  ", " "}, {"，,", "，"}}) {
    for (;;) {
      size_t p = r.find(pair.first);
      if (p == std::string::npos) break;
      r.replace(p, std::strlen(pair.first), pair.second);
    }
  }
  return Trim(r);
}

// 译文质量兜底：空、只有标点、原文回显、源文有英文却译出零汉字 —— 都算没译好。
// 这些行以前会原样带译文（如 "now!" → "！"、"Repeat that in English." →
// "Please repeat that in English."），现在退回重译，仍不行就只保留原文。
bool BadTranslation(const std::string& src, const std::string& trans,
                    const std::string& target) {
  std::string k = NormKey(trans);
  if (k.empty()) return true;                     // 译空 / 只剩标点
  if (k == NormKey(src)) return true;             // 原文回显
  if (WantsCjkTarget(target) && HasAsciiAlpha(src) && !HasCjk(trans))
    return true;                                  // 英文原文却没译出中文
  return false;
}

std::string TranslateOneChecked(const std::string& text, const std::string& target_name);

// ---------------- 逐行对齐翻译（id 一一对应）----------------
// 旧做法：整段拼成一句 → 按原文字数比例回切。回切只在字/标点缝上动手，
// 却不知道译文里哪一截对应原文哪一行，一遇语序调换就整组错位（这正是
// 「译文串行/半句留白」的根源）。现在改成：原文以 [{id,text}] 送模型，
// 用 llama-server 的 JSON Schema 约束解码强制输出同 id 的译文数组，
// 回来按 id 查表即可，任何错位都不可能发生（合了/漏了会直接过不了校验）。

// 去掉模型可能加的 ```json 围栏
std::string StripCodeFence(std::string s) {
  std::string t = Trim(s);
  if (t.rfind("```", 0) != 0) return t;
  size_t nl = t.find('\n');
  if (nl == std::string::npos) return t;
  t = t.substr(nl + 1);
  size_t f = t.rfind("```");
  if (f != std::string::npos) t = t.substr(0, f);
  return Trim(t);
}

std::string BuildBatchPrompt(const std::vector<std::string>& srcs,
                             const std::vector<std::string>& context,
                             const std::string& target_name) {
  std::string p =
      "You are a professional subtitle translator. Translate every subtitle "
      "line below into " + target_name + ".\n"
      "Rules:\n"
      "1. Each item is one subtitle shown on screen. Translate each item exactly "
      "once; never merge two items, never split one item into two, never drop or "
      "reorder items. Some items are only a fragment of a sentence that "
      "continues in the next item: translate the fragment as that fragment, do "
      "not pull the next item's words into it.\n"
      "2. Give exactly one translation per item. Never write alternatives, "
      "explanations, notes, brackets such as (or ...) or （或……）, and never "
      "repeat or quote the source text.\n"
      "3. Prefer the natural wording whose clause order follows the source, so "
      "each line matches what is being spoken at that moment.\n"
      "4. Each translation should be about as short as the source line, so it "
      "can be read in the same screen time; meaning still comes before "
      "length.\n"
      "5. Use the punctuation of the target language and no line breaks inside "
      "one item.\n"
      "6. Answer with JSON only: {\"translations\":[{\"id\":<id>,\"text\":<text>}]} "
      "keeping every id.\n";
  if (!context.empty()) {
    p += "\n<context>\nThe lines before this batch, for reference only. "
         "Do not translate or output them.\n";
    for (size_t i = 0; i < context.size(); ++i)
      p += "- " + context[i] + "\n";
    p += "</context>\n";
  }
  p += "\n<material>\n";
  json arr = json::array();
  for (size_t i = 0; i < srcs.size(); ++i)
    arr.push_back({{"id", (int)(i + 1)}, {"text", srcs[i]}});
  p += arr.dump();
  p += "\n</material>\n";
  return p;
}

json BatchSchema(int n) {
  json ids = json::array();
  for (int i = 1; i <= n; ++i) ids.push_back(i);
  json item = {
      {"type", "object"},
      {"properties", {{"id", {{"type", "integer"}, {"enum", ids}}},
                      {"text", {{"type", "string"}, {"minLength", 1}}}}},
      {"required", json::array({"id", "text"})},
      {"additionalProperties", false}};
  json arr = {{"type", "array"},
              {"minItems", n},
              {"maxItems", n},
              {"items", item}};
  json schema = {{"type", "object"},
                 {"properties", {{"translations", arr}}},
                 {"required", json::array({"translations"})},
                 {"additionalProperties", false}};
  return {{"type", "json_schema"},
          {"json_schema",
           {{"name", "subtitle_translations"}, {"strict", true}, {"schema", schema}}}};
}

// 服务器不支持 response_format（老版本）时降级成「纯提示要 JSON」，只试一次。
bool g_schema_ok = true;

std::string Chat(std::string prompt, double temperature, json schema) {
  json payload;
  payload["model"] = Model();
  payload["messages"] = json::array({{{"role", "user"}, {"content", prompt}}});
  payload["max_tokens"] = 2048;
  payload["temperature"] = temperature;
  if (g_schema_ok && !schema.is_null()) payload["response_format"] = schema;

  std::string resp;
  if (!HttpPost(BaseUrl().base + "/chat/completions", payload.dump(), resp)) return "";
  if (EnvInt("SUB_DEBUG", 0) != 0) {
    FILE* df = std::fopen("/tmp/llm_raw.log", "ab");
    if (df) {
      std::fprintf(df, "--- PROMPT\n%s\n--- RESP\n%s\n", prompt.c_str(), resp.c_str());
      std::fclose(df);
    }
  }
  try {
    json j = json::parse(resp);
    if (j.contains("error")) {
      if (payload.contains("response_format")) {
        g_schema_ok = false;   // 老服务器：关掉 schema 再来一次
        return Chat(prompt, temperature, json());
      }
      return "";
    }
    if (!j.contains("choices") || j["choices"].empty()) return "";
    return j["choices"][0]["message"]["content"].get<std::string>();
  } catch (const std::exception&) {
    return "";
  }
}

std::string ReplaceAll(std::string s, const std::string& from, const std::string& to) {
  size_t p = 0;
  while ((p = s.find(from, p)) != std::string::npos) {
    s.replace(p, from.size(), to);
    p += to.size();
  }
  return s;
}


// 模型偶尔把 JSON 片段漏进译文字符串里（…，id":2 / …，id”:2），剪掉尾巴
static bool QuoteBytes(const std::string& s, size_t i, size_t* len) {
  unsigned char c = (unsigned char)s[i];
  if (c == '"' || c == '\'' || c == ' ' || c == '\t') { *len = 1; return true; }
  if (c == 0xE2 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x80 &&
      ((unsigned char)s[i + 2] == 0x9C || (unsigned char)s[i + 2] == 0x9D)) {
    *len = 3;
    return true;
  }
  if (c == 0xEF && i + 2 < s.size() && (unsigned char)s[i + 1] == 0xBC &&
      ((unsigned char)s[i + 2] == 0x82 || (unsigned char)s[i + 2] == 0x9B)) {
    *len = 3;
    return true;
  }
  return false;
}

std::string StripJsonTail(std::string t) {
  size_t cut = std::string::npos;
  for (size_t i = 0; i + 1 < t.size(); ++i) {
    if (!((t[i] == 'i' || t[i] == 'I') && (t[i + 1] == 'd' || t[i + 1] == 'D'))) continue;
    size_t j = i + 2, l;
    while (j < t.size() && QuoteBytes(t, j, &l)) j += l;
    if (j >= t.size() || t[j] != ':') continue;
    ++j;
    while (j < t.size() && (t[j] == ' ' || QuoteBytes(t, j, &l))) j += (t[j] == ' ' ? 1 : l);
    if (j < t.size() && t[j] >= '0' && t[j] <= '9') cut = i;
  }
  if (cut == std::string::npos) return t;
  t = t.substr(0, cut);
  std::vector<std::string> ch = Utf8Split(t);
  while (!ch.empty()) {
    unsigned int c = Utf8Decode(ch.back());
    if (c == ',' || c == 0xFF0C || c == '"' || c == 0x201D || c == 0x201C || c == ':' ||
        c == 0xFF1A || c == '{' || c == '}' || c == ' ')
      ch.pop_back();
    else
      break;
  }
  t.clear();
  for (auto& c : ch) t += c;
  return Trim(t);
}

// 去掉译文中任何位置的解释性括注：（即…）（也就是…）
std::string StripExplainParen(std::string t) {
  for (size_t p = 0; p < t.size();) {
    size_t b = t.find("（即", p);
    size_t b2 = t.find("（也就是", p);
    size_t b3 = t.find("(即", p);
    size_t open = std::min(b == std::string::npos ? t.size() : b,
                           std::min(b2 == std::string::npos ? t.size() : b2,
                                    b3 == std::string::npos ? t.size() : b3));
    if (open >= t.size()) break;
    size_t e = t.find("）", open);
    if (e == std::string::npos) e = t.find(")", open);
    if (e == std::string::npos || e - open > 240) { p = open + 3; continue; }
    t.erase(open, e - open + 3);
    p = open;
  }
  return Trim(t);
}

// 译文清洗：模型常附赠「（或：…）」这类并列译法、行首「译文：」、整句引号。
// 这些留在屏幕上就是噪声，统一在这里剥掉；剥完为空的由 BadTranslation 兜底。
std::string CleanTranslation(std::string t) {
  // 1) 括号内的并列译法：（或……）(or …)（亦可……）
  static const char* brackets[][2] = {
      {"（或", "）"}, {"(or ", ")"}, {"（也可", "）"}, {"（亦可", "）"},
      {"（另一种", "）"}, {"(or,", ")"},
  };
  for (auto& bp : brackets) {
    for (;;) {
      size_t p = t.find(bp[0]);
      if (p == std::string::npos) break;
      size_t q = t.find(bp[1], p);
      if (q == std::string::npos) break;
      t.erase(p, q - p + std::strlen(bp[1]));
    }
  }
  // 2) 行内「或：」/「也可译作：」之后的部分直接砍掉
  static const char* cuts[] = {"（或：", "或：", "也可以译", "另一种译法", "译文："};
  for (const char* c : cuts) {
    size_t p = t.find(c);
    if (p != std::string::npos && p > 0) t = t.substr(0, p);
    else if (p == 0) t = t.substr(std::strlen(c));
  }
  t = StripJsonTail(t);
  t = StripExplainParen(t);
  // 2.6) 模型偶尔给译文加解释性括注：……（即让股价暴跌）→ 只留正文
  for (int guard = 0; guard < 3; ++guard) {
    size_t e = t.find_last_of("）)");
    if (e == std::string::npos || e + ((t[e] & 0x80) ? 3 : 1) < t.size()) break;
    size_t b = t.find_last_of("（(");
    if (b == std::string::npos || b >= e) break;
    std::string inner = t.substr(b + ((t[b] & 0x80) ? 3 : 1), e - b);
    if (inner.find("即") == std::string::npos && inner.find("也就是") == std::string::npos &&
        inner.find("意为") == std::string::npos && inner.find("意思是") == std::string::npos &&
        inner.find("表示") == std::string::npos && inner.find("指的是") == std::string::npos)
      break;
    t = Trim(t.substr(0, b));
    std::vector<std::string> ch = Utf8Split(t);
    if (!ch.empty()) {
      unsigned int c = Utf8Decode(ch.back());
      if (c == ',' || c == 0xFF0C || c == 0x3001 || c == ';' || c == 0xFF1B)
        t = Trim(t.substr(0, t.size() - ch.back().size()));
    }
  }
  // 3) 模型爱在句尾/句中乱甩日式引号（「」「」），字幕里是纯噪声
  //    「」「 这种反向成对，或句尾孤零零一个 」”，一律剪掉。
  t = ReplaceAll(t, "」「", "");
  t = ReplaceAll(t, "』『", "");
  for (;;) {   // 句尾多余的收引号
    std::vector<std::string> ch = Utf8Split(t);
    if (ch.empty()) break;
    unsigned int c = Utf8Decode(ch.back());
    if (c == 0x300D || c == 0x300F || c == 0x201D || c == '"' || c == '}' ||
        c == ']' || c == '{' || c == '[' || c == ',' || c == ';' || c == ':') {
      t = Trim(t.substr(0, t.size() - ch.back().size()));
      continue;
    }
    break;
  }
  for (;;) {   // 句首没有配对的起引号
    std::vector<std::string> ch = Utf8Split(t);
    if (ch.empty()) break;
    unsigned int c = Utf8Decode(ch.front());
    if (c == 0x300C || c == 0x300E || c == 0x201C || c == '"' || c == '{' ||
        c == '[' || c == ',') {
      t = Trim(t.substr(ch.front().size()));
      continue;
    }
    break;
  }
  // 4) 收尾的孤立括号
  t = Trim(t);
  while (!t.empty()) {
    unsigned int c = Utf8Decode(Utf8Split(t).back());
    if (c == '(' || c == 0xFF08 || c == ',' || c == 0xFF0C || c == ' ') {
      t = Trim(t.substr(0, t.size() - Utf8Split(t).back().size()));
    } else break;
  }
  return Trim(t);
}

// 一次带 id 的批量翻译；成功返回 true 且 got 与 srcs 一一对应。
bool TranslateBatchOnce(const std::vector<std::string>& srcs,
                        const std::vector<std::string>& context,
                        const std::string& target_name, double temperature,
                        std::vector<std::string>& got) {
  int n = (int)srcs.size();
  std::string raw = Chat(BuildBatchPrompt(srcs, context, target_name), temperature,
                         BatchSchema(n));
  if (raw.empty()) return false;
  std::string body = StripCodeFence(raw);

  std::map<int, std::string> by_id;
  bool parsed = false;
  try {
    json j = json::parse(body);
    if (j.contains("translations") && j["translations"].is_array()) {
      for (const auto& it : j["translations"]) {
        if (!it.contains("id") || !it.contains("text")) continue;
        int id = it["id"].is_number() ? it["id"].get<int>()
                                      : std::atoi(it["id"].get<std::string>().c_str());
        std::string t = it["text"].is_string() ? it["text"].get<std::string>() : "";
        by_id[id] = CleanTranslation(SanitizeAssText(t));
      }
      parsed = true;
    }
  } catch (const std::exception&) {
    parsed = false;
  }
  // 解析不出来就认输（返回 false → 重发/退化逐行）。
  // 绝不做「正则抠 id」的抢救：模型偶尔会吐出裸引号把 JSON 撑破，
  // 硬抠出来的半截文本会把相邻行的话串到这一行上，比空着更糟。
  if (!parsed) return false;

  // 校验：条数、id 齐不齐、重复、空、原文回显
  got.assign(n, std::string());
  std::set<std::string> seen;
  for (int i = 0; i < n; ++i) {
    auto it = by_id.find(i + 1);
    if (it == by_id.end()) return false;
    std::string t = StripStrayNotes(srcs[i], it->second);
    if (BadTranslation(srcs[i], t, target_name)) return false;
    if (t.find("}]}") != std::string::npos || t.find("{\"id\"") != std::string::npos ||
        t.find("\"text\"") != std::string::npos || t.find("\"translations\"") != std::string::npos)
      return false;                            // JSON 骨架漏进译文
    std::string k = NormKey(t);
    if (k.empty()) return false;
    if (!seen.insert(k).second && NormKey(srcs[i]) != k) return false;  // 两行译重了
    got[i] = t;
  }
  return true;
}

// 前几句原文只作上下文参考（不译、不输出）。字幕是顺时的，
// 翻译第 N 批时带着前 SUB_CONTEXT 句，代词指代/省略主语才不会译飞。
std::vector<std::string> g_context;
void PushContext(const std::string& s) {
  g_context.push_back(s);
  int keep = EnvInt("SUB_CONTEXT", 3);
  while ((int)g_context.size() > keep) g_context.erase(g_context.begin());
}

// 单行翻译 + 质量兜底：不合格就换温度重试一次，仍不合格返回空
// （EmitRow 对空译文只输出原文，不会留下半截鬼话）。
std::string TranslateOneChecked(const std::string& text, const std::string& target_name) {
  if (text.empty()) return "";
  std::string t = StripStrayNotes(text, TranslateOne(text, target_name, 0.0));
  if (!BadTranslation(text, t, target_name)) return t;
  std::string t2 = StripStrayNotes(text, TranslateOne(text, target_name, 0.3));
  if (!BadTranslation(text, t2, target_name)) return t2;
  return "";
}

// 把一组连续字幕条当作一个句子翻译，再按原文字数比例回切。
void ProcessGroup(const std::vector<DialogueRow>& g, const std::string& target_name,
                  std::string& events, int& count, int depth = 0);

// 逐行对应地译一段连续字幕：整段带 [i] 一次性送模型（上下文完整、逐行不错位）。
// 返回 false 表示这批没译好，交给上层兜底。
// 组内逐行对齐：srcs 走 id 批量，失败换温度再来一次，再不行交给上层逐行退化。
bool TranslateBatchGroup(const std::vector<std::string>& srcs,
                         const std::vector<std::string>& context,
                         const std::string& target_name,
                         std::vector<std::string>& got) {
  if (srcs.empty()) return false;
  if (TranslateBatchOnce(srcs, context, target_name, 0.0, got)) return true;
  return TranslateBatchOnce(srcs, context, target_name, 0.3, got);
}

void EmitGroup(const std::vector<DialogueRow>& g, const std::string& target_name,
               std::string& events, int& count, int depth) {
  size_t idx = 0;
  // 只处理有原文的行；空行原样输出
  while (idx < g.size()) {
    while (idx < g.size() && g[idx].src.empty()) {
      EmitRow(g[idx], "", events);
      ++count;
      ++idx;
    }
    size_t end = idx;
    while (end < g.size() && !g[end].src.empty()) ++end;
    if (idx >= end) break;
    std::vector<DialogueRow> run(g.begin() + idx, g.begin() + end);
    ProcessGroup(run, target_name, events, count, depth);
    idx = end;
  }
}

void ProcessGroup(const std::vector<DialogueRow>& g, const std::string& target_name,
                  std::string& events, int& count, int depth) {
  if (g.empty()) return;

  std::vector<std::string> srcs;
  for (const auto& r : g)
    if (!r.src.empty()) srcs.push_back(r.src);

  auto push_ctx = [&]() {
    for (const auto& s : srcs) PushContext(s);
  };

  // ① 一次性 id 对齐批译
  if (srcs.size() >= 2 && EnvInt("SUB_MARK", 1) != 0) {
    std::vector<std::string> got;
    if (TranslateBatchGroup(srcs, std::vector<std::string>(), target_name, got)) {
      size_t k = 0;
      for (const auto& r : g) {
        std::string t;
        if (!r.src.empty()) t = got[k++];
        EmitRow(r, t, events);
        ++count;
      }
      push_ctx();
      return;
    }
    // ② 整批不合格（条数不对/回显/JSON 破掉）：对半拆开各自再试。
    //    半批更短，模型几乎不会再出错，而且两半仍各自带着上下文，
    //    比「整组降级成逐行单译」稳得多。
    if (depth < 3 && g.size() >= 3) {
      size_t mid = g.size() / 2;
      std::vector<DialogueRow> a(g.begin(), g.begin() + (long)mid);
      std::vector<DialogueRow> b(g.begin() + (long)mid, g.end());
      ProcessGroup(a, target_name, events, count, depth + 1);
      ProcessGroup(b, target_name, events, count, depth + 1);
      return;
    }
  }

  // ③ 单行（或已拆到底）：带上下文单译，不合格就只留原文
  for (const auto& r : g) {
    EmitRow(r, r.src.empty() ? "" : TranslateOneChecked(r.src, target_name), events);
    ++count;
  }
  push_ctx();
}

}  // namespace

// =============================== C ABI ======================================

const char* llm_host(void) {
  static std::string h = [] { return BaseUrl().host + ":" + std::to_string(BaseUrl().port); }();
  return h.c_str();
}

const char* llm_translate(const char* text, const char* target_name) {
  std::lock_guard<std::mutex> lk(g_mutex);
  static thread_local std::string out;
  out = TranslateOne(text ? text : "", target_name ? target_name : "Chinese");
  return out.c_str();
}

int llm_translate_ass(const char* in_ass, const char* out_ass, const char* target_lang) {
  std::lock_guard<std::mutex> lk(g_mutex);
  std::string content = ReadFile(in_ass);
  if (content.empty()) return -1;

  std::vector<std::string> lines = SplitLines(content);
  size_t events_start = std::string::npos;
  for (size_t i = 0; i < lines.size(); ++i) {
    if (lines[i].rfind("[Events]", 0) == 0) { events_start = i; break; }
  }
  if (events_start == std::string::npos) return -1;

  std::string header;
  for (size_t i = 0; i <= events_start + 1 && i < lines.size(); ++i)
    header += lines[i] + "\n";

  const std::string target_name = LangName(target_lang ? target_lang : "zh");
  g_context.clear();

  // 预扫描源语用字：中日韩等不分词语言默认关闭整句聚合
  int script_cjk = 0, script_latin = 0;
  for (size_t i = events_start + 2; i < lines.size(); ++i) {
    if (lines[i].rfind("Dialogue:", 0) != 0) continue;
    std::vector<std::string> parts = SplitN(lines[i], ',', 10);
    if (parts.size() < 10) continue;
    for (const auto& ch : Utf8Split(CleanAssText(parts[9]))) {
      unsigned int c = Utf8Decode(ch);
      if (IsCjk(c)) ++script_cjk;
      else if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) ++script_latin;
    }
  }
  int grp_env = EnvInt("SUB_GROUP", -1);
  bool grouping = (grp_env < 0) ? (script_cjk <= script_latin) : (grp_env != 0);

  const double pause_sec = EnvDouble("SUB_PAUSE", 0.7);
  const int max_lines = grouping ? EnvInt("SUB_MAX_LINES", 8) : 1;
  const int max_chars = EnvInt("SUB_MAX_CHARS", 400);

  std::string events;
  int count = 0;
  std::vector<DialogueRow> group;

  // ---- 短条合并：一条字幕只有几个字，闪一下就没了，也没信息量。
  // 相邻、同角色、间隔很小、并起来仍放得下的两条短条，合成一条（时间取并集）。
  const bool cue_merge = EnvInt("SUB_CUE_MERGE", 1) != 0;
  const int cue_min = EnvInt("SUB_CUE_MIN", 20);            // 20 cells ≈ 10 汉字
  const double cue_gap = EnvDouble("SUB_CUE_MERGE_GAP", 0.25);
  const int cue_cap_cn = EnvInt("SUB_WRAP_CN", 60);
  const int cue_cap_en = EnvInt("SUB_WRAP_EN", 66);
  auto cue_cap = [&](const std::string& s) {
    return HasCjk(s) ? cue_cap_cn : cue_cap_en;
  };

  auto merge_rows = [&](DialogueRow& a, const DialogueRow& b) {
    a.src = JoinCueText(a.src, b.src);
    a.original = JoinCueText(a.original, b.original);
    a.prefix = MergePrefix(a.prefix, b.prefix);
    a.end = b.end;
  };

  // 「句子没说完」的条也要并：Whisper 常把一句话劈成两三条，
  // 分开译就会前一条把整句译完、后一条再重复半截（屏幕上结巴一次）。
  // 并起来不超过两行宽就合，时间取并集。
  const double cue_gap_cont = EnvDouble("SUB_CUE_MERGE_GAP_CONT", 0.5);

  auto merge_ok = [&](const DialogueRow& a, const DialogueRow& b) {
    if (!cue_merge || a.actor != b.actor) return false;
    bool tail = CellsOfStr(a.src) < cue_min;                 // 太短
    bool open = !EndsSentence(a.src);                        // 句子没说完
    if (!tail && !open) return false;
    double gap = b.start - a.end;
    if (gap >= (open ? std::max(cue_gap, cue_gap_cont) : cue_gap)) return false;
    // 只并「一又二分之一行」以内：整句话最多占到两条原文行，
    // 再多就说明这是好几句话拼在一起，不该抢字幕的节奏。
    return CellsOfStr(JoinTwo(a.src, b.src)) <= cue_cap(a.src) * 3 / 2;
  };

  // 值得押一手看下一条的：太短、或句子没说完（且还有合并余地）
  auto open_row = [&](const DialogueRow& r) {
    if (!cue_merge) return false;
    if (CellsOfStr(r.src) >= cue_cap(r.src) * 3 / 2) return false;
    return CellsOfStr(r.src) < cue_min || !EndsSentence(r.src);
  };

  bool has_pend = false;
  DialogueRow pend;

  auto flush = [&]() {
    if (has_pend) {
      DialogueRow p = pend;
      has_pend = false;
      group.push_back(p);
    }
    if (group.empty()) return;
    // 收尾的短条/断句没有下家可并，就并回上一条
    if (group.size() >= 2) {
      DialogueRow& last = group.back();
      DialogueRow& prev = group[group.size() - 2];
      if (merge_ok(prev, last)) {
        merge_rows(prev, last);
        group.pop_back();
      }
    }
    ProcessGroup(group, target_name, events, count, 0);
    group.clear();
  };

  auto push_row = [&](const DialogueRow& r) {
    if (!group.empty()) {
      const DialogueRow& p = group.back();
      bool boundary = p.actor != r.actor || (r.start - p.end) >= pause_sec ||
                      EndsSentence(p.src) || (int)group.size() >= max_lines;
      if (boundary) flush();
    }
    group.push_back(r);
    size_t gl = 0;
    for (const auto& x : group) gl += Utf8Split(x.src).size();
    if ((int)gl >= max_chars) flush();
  };

  for (size_t i = events_start + 2; i < lines.size(); ++i) {
    const std::string& line = lines[i];
    if (line.rfind("Dialogue:", 0) != 0) {
      flush();
      events += line + "\n";
      continue;
    }
    std::vector<std::string> parts = SplitN(line, ',', 10);
    if (parts.size() < 10) {
      flush();
      events += line + "\n";
      continue;
    }

    DialogueRow r;
    for (int k = 0; k < 9; ++k) r.prefix += parts[k] + ",";
    r.original = parts[9];
    r.src = CleanAssText(r.original);
    r.actor = parts[4];
    r.start = ParseAssTime(parts[1]);
    r.end = ParseAssTime(parts[2]);

    if (r.src.empty()) {  // 无文本：原样输出，不与相邻聚合
      flush();
      events += r.prefix + r.original + "\n";
      ++count;
      continue;
    }

    // 上一条（短条或句子没说完）还押着：能并就并进来（时间取并集），
    // 并完仍然「没说完」就接着押，不能并就先放走
    if (has_pend) {
      DialogueRow p = pend;
      has_pend = false;
      if (merge_ok(p, r)) {
        r.start = p.start;
        r.src = JoinCueText(p.src, r.src);
        r.original = JoinCueText(p.original, r.original);
        r.prefix = MergePrefix(p.prefix, r.prefix);
        push_row(r);            // 只并一条，别把整段话都吞进来
        continue;
      }
      push_row(p);
    }

    if (open_row(r)) {  // 太短或句子未完：押一手，看下一条
      pend = r;
      has_pend = true;
      continue;
    }
    push_row(r);
  }
  flush();

  std::string result = header + events;
  FILE* f = std::fopen(out_ass, "wb");
  if (!f) return -1;
  const unsigned char bom[3] = {0xEF, 0xBB, 0xBF};
  std::fwrite(bom, 1, 3, f);
  std::fwrite(result.data(), 1, result.size(), f);
  std::fclose(f);
  return count;
}
