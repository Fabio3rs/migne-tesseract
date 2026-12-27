#pragma once
#include "render.hpp"
string normalize(const string &raw) {
    if (raw.find('\0') != string::npos ||
        !g_utf8_validate(raw.c_str(), raw.size(), nullptr))
        throw runtime_error("UTF-8 inválido ou NUL");
    string text;
    bool space = false;
    for (auto p = raw.c_str(); *p; p = g_utf8_next_char(p)) {
        auto c = g_utf8_get_char(p);
        if (g_unichar_isspace(c) || c == 0x85 || (c >= 28 && c <= 31)) {
            space = true;
            continue;
        }
        if (space && !text.empty())
            text += ' ';
        space = false;
        text.append(p, g_utf8_next_char(p) - p);
    }
    Handle<char, g_free> normalized(
        g_utf8_normalize(text.c_str(), text.size(), G_NORMALIZE_NFC), g_free);
    if (!normalized)
        throw runtime_error("falha normalizando texto");
    return normalized.get();
}
struct Corpus {
    ifstream input;
    int limit, id = 0;
    explicit Corpus(const Options &o)
        : input(*o.training_text), limit(o.limit->value_or(INT_MAX)) {
        if (!input)
            throw runtime_error("não foi possível abrir " + *o.training_text);
    }
    bool next(Line &line) {
        string raw;
        while (id < limit && getline(input, raw)) {
            ++id;
            if (id == 1 && raw.starts_with("\xef\xbb\xbf"))
                raw.erase(0, 3);
            try {
                line = {id, normalize(raw)};
            } catch (const exception &e) {
                throw runtime_error(format("linha {}: {}", id, e.what()));
            }
            if (!line.text.empty())
                return true;
        }
        if (input.bad())
            throw runtime_error("erro de leitura do corpus");
        return false;
    }
};
// Segmentação em unidades de um ou mais caracteres, inclusive quando
// uma unidade válida também é prefixo de outra.
class Alphabet {
    unordered_set<string> tokens;
    size_t longest = 0;

  public:
    explicit Alphabet(const fs::path &path) {
        ifstream in(path);
        int expected = 0, n = 0;
        if (!(in >> expected) || expected <= 0)
            throw runtime_error("unicharset inválido: " + path.string());
        string row;
        getline(in, row);
        while (getline(in, row)) {
            string token;
            if (!(istringstream(row) >> token))
                continue;
            token = token == "NULL" ? " " : normalize(token);
            longest = max(longest, token.size());
            tokens.insert(token);
            n++;
        }
        if (n != expected)
            throw runtime_error("contagem inválida no unicharset");
    }
    bool covers(const string &s) const {
        vector<char> reachable(s.size() + 1);
        reachable[0] = 1;
        for (size_t i = 0; i < s.size(); ++i)
            if (reachable[i]) {
                size_t end = min(s.size(), i + longest);
                for (size_t j = i + 1; j <= end; ++j) {
                    if (j < s.size() && (s[j] & 0xc0) == 0x80)
                        continue;
                    if (tokens.contains(s.substr(i, j - i)))
                        reachable[j] = 1;
                }
            }
        return reachable.back();
    }
};
