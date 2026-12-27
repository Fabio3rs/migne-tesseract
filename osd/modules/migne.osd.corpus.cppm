// Vocabulário por escrita e sorteio reproduzível de linhas.
module;
#include <unicode/locid.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/normalizer2.h>
#include <unicode/uscript.h>
export module migne.osd.corpus;

import std;

namespace migne::osd {

export struct Vocabulary {
    std::vector<std::string> words;                       // em ordem de frequência
    std::vector<double> cumulative;
    std::map<char32_t, std::vector<std::uint32_t>> index; // letra -> palavras
};

export struct TextRules {
    std::string script;         // nome Unicode longo, como no unicharset
    double strip_marks = 0;     // fração de palavras sem sinais combinantes
    double capitals = 0;        // fração em versal ou versalete
    double numbers = 0;         // fração de números intercalados
};

UScriptCode script_code(const std::string &name) {
    UScriptCode codes[4];
    UErrorCode status = U_ZERO_ERROR;
    const int count = uscript_getCode(name.c_str(), codes, 4, &status);
    if (U_FAILURE(status) || count != 1) {
        throw std::invalid_argument("escrita desconhecida: " + name);
    }
    return codes[0];
}

// Escrita única das letras de um texto. Vazio se houver mistura.
export std::string label_script(const std::string &text) {
    const auto value = icu::UnicodeString::fromUTF8(text);
    UScriptCode found = USCRIPT_COMMON;
    for (int i = 0; i < value.length();) {
        const UChar32 c = value.char32At(i);
        i += U16_LENGTH(c);
        UErrorCode status = U_ZERO_ERROR;
        const UScriptCode code = uscript_getScript(c, &status);
        if (code == USCRIPT_COMMON) {
            if (value.countChar32() > 1 && u_isalnum(c) && found != USCRIPT_COMMON) {
                return {};
            }
            continue;
        }
        if (code == USCRIPT_INHERITED) {
            continue;
        }
        if (found != USCRIPT_COMMON && found != code) {
            return {};
        }
        found = code;
    }
    return uscript_getName(found);
}

std::string to_utf8(const icu::UnicodeString &value) {
    std::string result;
    value.toUTF8String(result);
    return result;
}

export std::string strip_marks(const std::string &text) {
    UErrorCode status = U_ZERO_ERROR;
    const auto *nfd = icu::Normalizer2::getNFDInstance(status);
    const auto *nfc = icu::Normalizer2::getNFCInstance(status);
    const auto value = nfd->normalize(icu::UnicodeString::fromUTF8(text), status);
    icu::UnicodeString kept;
    for (int i = 0; i < value.length();) {
        const UChar32 c = value.char32At(i);
        i += U16_LENGTH(c);
        if (u_charType(c) != U_NON_SPACING_MARK) {
            kept.append(c);
        }
    }
    return to_utf8(nfc->normalize(kept, status));
}

export Vocabulary load_vocabulary(const std::vector<std::filesystem::path> &files,
                                  const std::string &script, std::size_t limit) {
    const UScriptCode wanted = script_code(script);
    UErrorCode status = U_ZERO_ERROR;
    const auto *nfc = icu::Normalizer2::getNFCInstance(status);
    Vocabulary result;
    std::set<std::string> seen;
    for (const auto &path : files) {
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("vocabulário ausente: " + path.string());
        }
        std::string line;
        std::size_t taken = 0;
        while (taken < limit && std::getline(in, line)) {
            const auto word = nfc->normalize(icu::UnicodeString::fromUTF8(line), status);
            bool valid = !word.isEmpty() && word.countChar32() <= 24;
            for (int i = 0; valid && i < word.length();) {
                const UChar32 c = word.char32At(i);
                i += U16_LENGTH(c);
                const UScriptCode code = uscript_getScript(c, &status);
                valid = code == wanted || code == USCRIPT_INHERITED;
            }
            if (!valid) {
                continue;
            }
            std::string text = to_utf8(word);
            if (seen.insert(text).second) {
                result.words.push_back(std::move(text));
                ++taken;
            }
        }
    }
    if (result.words.empty()) {
        throw std::runtime_error("vocabulário vazio para " + script);
    }
    double total = 0;
    for (std::uint32_t i = 0; i < result.words.size(); ++i) {
        // Zipf achatado. Dá peso a palavras raras sem perder as frequentes.
        total += std::pow(i % limit + 50., -.7);
        result.cumulative.push_back(total);
        const auto value = icu::UnicodeString::fromUTF8(result.words[i]);
        std::set<char32_t> letters;
        for (int k = 0; k < value.length();) {
            const UChar32 c = value.char32At(k);
            k += U16_LENGTH(c);
            letters.insert(char32_t(c));
        }
        for (const char32_t c : letters) {
            result.index[c].push_back(i);
        }
    }
    return result;
}

// Ordem pseudoaleatória estável entre execuções (FNV-1a com mistura final).
export std::uint64_t order_key(std::string_view text) {
    std::uint64_t value = 0xcbf29ce484222325ULL;
    for (const unsigned char c : text) {
        value = (value ^ c) * 0x100000001b3ULL;
    }
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

export class LineSampler {
    const Vocabulary &vocabulary;
    TextRules rules;
    std::mt19937_64 random;
    std::map<char32_t, int> used;

    double uniform() { return std::generate_canonical<double, 53>(random); }

    std::string pick() {
        // Um terço das palavras cobre a letra menos usada até o momento.
        if (uniform() < .35) {
            char32_t rare = 0;
            int lowest = std::numeric_limits<int>::max();
            for (const auto &[c, words] : vocabulary.index) {
                const auto found = used.find(c);
                const int count = found == used.end() ? 0 : found->second;
                if (count < lowest) {
                    lowest = count;
                    rare = c;
                }
            }
            ++used[rare];
            const auto &words = vocabulary.index.at(rare);
            return vocabulary.words[words[random() % words.size()]];
        }
        const auto it = std::ranges::lower_bound(vocabulary.cumulative,
                                                 uniform() * vocabulary.cumulative.back());
        return vocabulary.words[std::min<std::size_t>(it - vocabulary.cumulative.begin(),
                                                      vocabulary.words.size() - 1)];
    }

  public:
    LineSampler(const Vocabulary &source, TextRules options, std::uint64_t seed)
        : vocabulary(source), rules(std::move(options)), random(seed) {}

    std::string next(int letters) {
        std::string line;
        const bool upper_line = uniform() < rules.capitals / 2;
        for (int length = 0; length < letters;) {
            std::string word;
            if (uniform() < rules.numbers) {
                word = std::to_string(1 + random() % (random() % 2 ? 99 : 1999));
            } else {
                word = pick();
                for (const char32_t c : icu_letters(word)) {
                    ++used[c];
                }
                if (rules.strip_marks > 0 && uniform() < rules.strip_marks) {
                    word = strip_marks(word);
                }
                if (upper_line || uniform() < rules.capitals) {
                    auto value = icu::UnicodeString::fromUTF8(word);
                    if (upper_line || uniform() < .2) {
                        value.toUpper(icu::Locale::getRoot());
                    } else {
                        const int first = U16_LENGTH(value.char32At(0));
                        icu::UnicodeString head(value, 0, first);
                        value.replace(0, first, head.toUpper(icu::Locale::getRoot()));
                    }
                    word = to_utf8(value);
                }
            }
            length += int(icu_letters(word).size()) + 1;
            line += (line.empty() ? "" : " ") + word;
        }
        return line;
    }

    static std::u32string icu_letters(const std::string &text) {
        const auto value = icu::UnicodeString::fromUTF8(text);
        std::u32string result;
        for (int i = 0; i < value.length();) {
            const UChar32 c = value.char32At(i);
            i += U16_LENGTH(c);
            result.push_back(char32_t(c));
        }
        return result;
    }
};
} // namespace migne::osd
