#include <httplib.h>

#include "translator.hpp"
#include "math_nlp_qc.hpp"
#include "../util/image_ops.hpp"
#include "../utils.hpp"

#include <winhttp.h>
#include <wincrypt.h>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100 4244 4456 4996)
#endif
#include <stb_image.h>
#include <stb_image_write.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace mangaflow::pipeline {

using json = nlohmann::json;

namespace {

constexpr size_t kMaxHttpResponseBytes = 32ULL * 1024ULL * 1024ULL;  // 32 MiB

using util::StbiPtr;
using util::resize_rgb_bilinear;

struct WinHttpHandle {
    HINTERNET h = nullptr;
    WinHttpHandle() = default;
    explicit WinHttpHandle(HINTERNET handle) : h(handle) {}
    ~WinHttpHandle() {
        if (h) WinHttpCloseHandle(h);
    }
    WinHttpHandle(const WinHttpHandle&) = delete;
    WinHttpHandle& operator=(const WinHttpHandle&) = delete;
    explicit operator bool() const noexcept { return h != nullptr; }
};

std::string safe_json_dump(const json& obj) {
    return obj.dump(-1, ' ', false, json::error_handler_t::replace);
}

std::string json_scalar_to_string(const json& val) {
    if (val.is_string()) return val.get<std::string>();
    if (val.is_null()) return {};
    return safe_json_dump(val);
}

double clamp_d(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

int clamp_i(int v, int lo, int hi) {
    return std::max(lo, std::min(hi, v));
}

std::optional<double> parse_optional_double(const json& val) {
    if (val.is_null() || val.is_boolean()) return std::nullopt;
    if (val.is_number()) return val.get<double>();
    if (val.is_string()) {
        const std::string s = util::trim_ascii(val.get<std::string>());
        if (s.empty()) return std::nullopt;
        try {
            return std::stod(s);
        } catch (...) {
            return std::nullopt;
        }
    }
    return std::nullopt;
}

std::optional<int> parse_optional_int(const json& val) {
    if (val.is_null() || val.is_boolean()) return std::nullopt;
    if (val.is_number_integer()) return val.get<int>();
    if (val.is_number_float()) return static_cast<int>(std::llround(val.get<double>()));
    if (val.is_string()) {
        const std::string s = util::trim_ascii(val.get<std::string>());
        if (s.empty()) return std::nullopt;
        try {
            return static_cast<int>(std::llround(std::stod(s)));
        } catch (...) {
            return std::nullopt;
        }
    }
    return std::nullopt;
}

std::optional<bool> parse_optional_bool(const json& val) {
    if (val.is_boolean()) return val.get<bool>();
    if (val.is_number_integer()) return val.get<int>() != 0;
    if (val.is_string()) {
        const std::string t = util::to_lower_ascii(util::trim_ascii(val.get<std::string>()));
        if (t == "1" || t == "true" || t == "yes" || t == "on") return true;
        if (t == "0" || t == "false" || t == "no" || t == "off") return false;
    }
    return std::nullopt;
}

std::string base64_encode_bytes(const uint8_t* data, size_t size) {
    return util::base64_encode(data, size);
}

std::string collapse_whitespace(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    bool in_ws = true;
    for (unsigned char c : sv) {
        if (std::isspace(c)) {
            if (!in_ws) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.push_back(static_cast<char>(c));
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

bool starts_with_icase(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

size_t find_icase(const std::string& haystack, const std::string& needle, size_t start = 0) {
    if (needle.empty() || start >= haystack.size() || needle.size() > haystack.size() - start) {
        return std::string::npos;
    }
    const size_t limit = haystack.size() - needle.size();
    for (size_t i = start; i <= limit; ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (std::tolower(static_cast<unsigned char>(haystack[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                match = false;
                break;
            }
        }
        if (match) return i;
    }
    return std::string::npos;
}

// -----------------------------------------------------------------------------
// In-Memory DPAPI Secret Decryption & Per-Project Conversation History
// -----------------------------------------------------------------------------

std::string dpapi_decrypt_in_memory(const std::string& raw) {
    static constexpr const char* kPrefix = "dpapi:";
    if (raw.rfind(kPrefix, 0) != 0) {
        return raw;
    }
    const auto decoded = util::base64_decode(
        std::string_view(raw).substr(std::char_traits<char>::length(kPrefix)));
    if (!decoded.has_value() || decoded->empty()) {
        return "";
    }
    DATA_BLOB in_blob{};
    in_blob.pbData = const_cast<BYTE*>(decoded->data());
    in_blob.cbData = static_cast<DWORD>(decoded->size());
    DATA_BLOB out_blob{};
    if (!CryptUnprotectData(
            &in_blob,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            CRYPTPROTECT_UI_FORBIDDEN,
            &out_blob)) {
        return "";
    }
    std::string plaintext(reinterpret_cast<const char*>(out_blob.pbData), out_blob.cbData);
    SecureZeroMemory(out_blob.pbData, out_blob.cbData);
    LocalFree(out_blob.pbData);
    return plaintext;
}

std::string strip_base64_data_uris(const std::string& input) {
    std::string out = input;
    size_t pos = 0;
    while ((pos = find_icase(out, "data:image/", pos)) != std::string::npos) {
        size_t end = pos;
        while (end < out.size()) {
            const char ch = out[end];
            if (ch == '"' || ch == '\'' || ch == ')' || ch == ']' ||
                std::isspace(static_cast<unsigned char>(ch))) {
                break;
            }
            ++end;
        }
        out.replace(pos, end - pos, "[image omitted]");
        pos += 15;
    }
    return out;
}

struct StoredConversationTurn {
    std::string user_text;
    std::string assistant_text;
    std::vector<std::string> source_lines;
    std::vector<std::string> translated_lines;
};

struct ProjectConversationState {
    std::string compacted_summary;  // 3-section summary: ## Characters, ## Terms, ## Story
    std::vector<StoredConversationTurn> turns;
    std::vector<std::string> story_chunks;  // #5: Periodic compacted story chunks for Okapi BM25 retrieval
};

std::mutex g_conversation_mutex;
std::unordered_map<std::string, ProjectConversationState> g_project_conversations;

constexpr size_t kCompactionTurnThreshold = 10;
constexpr size_t kCompactionCharThreshold = 6000;
constexpr size_t kKeepRecentTurns = 2;

std::string extract_markdown_section(const std::string& doc, const std::string& header) {
    if (doc.empty()) return {};
    const size_t pos = find_icase(doc, header);
    if (pos == std::string::npos) return {};
    size_t body_start = doc.find('\n', pos);
    if (body_start == std::string::npos) return {};
    ++body_start;
    size_t body_end = doc.find("\n## ", body_start);
    if (body_end == std::string::npos) {
        body_end = doc.size();
    }
    return util::trim_ascii(doc.substr(body_start, body_end - body_start));
}

std::string build_fallback_3section_summary(
    const std::string& existing_summary,
    const std::vector<StoredConversationTurn>& older_turns) {
    const std::string prev_chars = extract_markdown_section(existing_summary, "## Characters");
    const std::string prev_terms = extract_markdown_section(existing_summary, "## Terms");
    const std::string prev_story = extract_markdown_section(existing_summary, "## Story");

    std::ostringstream oss;
    oss << "## Characters\n";
    if (!prev_chars.empty()) {
        oss << prev_chars << "\n";
    } else {
        oss << "- Maintain consistent speaker tone, pronouns, and relationships from prior pages.\n";
    }

    oss << "\n## Terms\n";
    if (!prev_terms.empty()) {
        oss << prev_terms << "\n";
    } else {
        oss << "- Preserve established names, honorifics, and recurring terminology.\n";
    }

    oss << "\n## Story\n";
    if (!prev_story.empty()) {
        std::string trimmed_story = prev_story;
        if (trimmed_story.size() > 700) {
            trimmed_story = trimmed_story.substr(trimmed_story.size() - 700);
            const size_t nl = trimmed_story.find('\n');
            if (nl != std::string::npos && nl + 1 < trimmed_story.size()) {
                trimmed_story = trimmed_story.substr(nl + 1);
            }
        }
        if (!trimmed_story.empty()) oss << trimmed_story << "\n";
    }
    int lines_added = 0;
    for (const auto& t : older_turns) {
        for (const auto& line : t.translated_lines) {
            const std::string cleaned = util::trim_ascii(line);
            if (!cleaned.empty()) {
                oss << "- " << cleaned.substr(0, 120) << "\n";
                if (++lines_added >= 8) break;
            }
        }
        if (lines_added >= 8) break;
    }
    if (lines_added == 0 && prev_story.empty()) {
        oss << "- Ongoing comic scene dialogue.\n";
    }
    return oss.str();
}

bool is_persistable_project_id(const std::string& project_id) {
    const std::string pid = util::trim_ascii(project_id);
    return !pid.empty() && pid != "default";
}

bool load_conversation_from_disk(const std::string& project_id, ProjectConversationState& out_state) {
    if (!is_persistable_project_id(project_id)) return false;
    const std::filesystem::path file_path = ComicTranslator::conversation_file_path(project_id);
    if (file_path.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file_path, ec)) return false;

    const auto bytes = util::read_file_bytes(file_path);
    if (!bytes.has_value() || bytes->empty()) return false;

    const json parsed = json::parse(bytes->begin(), bytes->end(), nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) return false;

    ProjectConversationState loaded;
    if (parsed.contains("compacted_summary") && parsed["compacted_summary"].is_string()) {
        loaded.compacted_summary = parsed["compacted_summary"].get<std::string>();
    }
    if (parsed.contains("story_chunks") && parsed["story_chunks"].is_array()) {
        for (const auto& sc : parsed["story_chunks"]) {
            if (sc.is_string()) {
                const std::string s = util::trim_ascii(sc.get<std::string>());
                if (!s.empty()) loaded.story_chunks.push_back(s);
            }
        }
        if (loaded.story_chunks.size() > 64) {
            loaded.story_chunks.erase(
                loaded.story_chunks.begin(),
                loaded.story_chunks.end() - 64);
        }
    }
    if (parsed.contains("turns") && parsed["turns"].is_array()) {
        for (const auto& item : parsed["turns"]) {
            if (!item.is_object()) continue;
            StoredConversationTurn t;
            t.user_text = item.value("user_text", std::string(""));
            t.assistant_text = item.value("assistant_text", std::string(""));
            if (item.contains("source_lines") && item["source_lines"].is_array()) {
                for (const auto& s : item["source_lines"]) {
                    if (s.is_string()) t.source_lines.push_back(s.get<std::string>());
                }
            }
            if (item.contains("translated_lines") && item["translated_lines"].is_array()) {
                for (const auto& s : item["translated_lines"]) {
                    if (s.is_string()) t.translated_lines.push_back(s.get<std::string>());
                }
            }
            if (!t.user_text.empty() && !t.assistant_text.empty()) {
                loaded.turns.push_back(std::move(t));
            }
        }
    }
    if (loaded.turns.size() > kKeepRecentTurns) {
        loaded.turns.erase(
            loaded.turns.begin(),
            loaded.turns.end() - static_cast<std::ptrdiff_t>(kKeepRecentTurns));
    }
    out_state = std::move(loaded);
    return true;
}

void save_conversation_to_disk(const std::string& project_id, const ProjectConversationState& state) {
    if (!is_persistable_project_id(project_id)) return;
    const std::filesystem::path file_path = ComicTranslator::conversation_file_path(project_id);
    if (file_path.empty()) return;

    json turns_arr = json::array();
    const size_t start_idx = (state.turns.size() > kKeepRecentTurns)
        ? (state.turns.size() - kKeepRecentTurns)
        : 0;
    for (size_t i = start_idx; i < state.turns.size(); ++i) {
        const auto& t = state.turns[i];
        turns_arr.push_back({
            {"user_text", t.user_text},
            {"assistant_text", t.assistant_text},
            {"source_lines", t.source_lines},
            {"translated_lines", t.translated_lines},
        });
    }

    const json payload = {
        {"version", 1},
        {"project_id", ComicTranslator::sanitize_project_id(project_id)},
        {"compacted_summary", state.compacted_summary},
        {"story_chunks", state.story_chunks},
        {"turns", std::move(turns_arr)},
    };
    const std::string serialized = payload.dump(2, ' ', false, json::error_handler_t::replace);
    std::string err;
    (void)util::atomic_write_bytes(
        file_path,
        reinterpret_cast<const uint8_t*>(serialized.data()),
        serialized.size(),
        &err);
}

bool is_non_cjk_target_lang(const std::string& tgt_lang) {
    const std::string t = util::to_lower_ascii(util::trim_ascii(tgt_lang));
    return t != "ja" && t != "zh" && t != "zh-cn" && t != "zh-tw" && t != "ko";
}

bool decode_next_utf8(const std::string& s, size_t& i, uint32_t& cp) {
    if (i >= s.size()) return false;
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80u) {
        cp = c0;
        ++i;
        return true;
    }
    if ((c0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
        i += 2;
        return true;
    }
    if ((c0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        cp = ((c0 & 0x0Fu) << 12) |
             ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
        i += 3;
        return true;
    }
    if ((c0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        cp = ((c0 & 0x07u) << 18) |
             ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
             ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
        i += 4;
        return true;
    }
    cp = c0;
    ++i;
    return true;
}

bool is_kana_cp(uint32_t cp) {
    return (cp >= 0x3040u && cp <= 0x309Fu) ||  // Hiragana
           (cp >= 0x30A0u && cp <= 0x30FFu) ||  // Katakana
           (cp >= 0x31F0u && cp <= 0x31FFu) ||  // Katakana Phonetic Extensions
           (cp >= 0xFF65u && cp <= 0xFF9Fu);    // Halfwidth Katakana & middle dot (･)
}

bool is_hangul_cp(uint32_t cp) {
    return (cp >= 0xAC00u && cp <= 0xD7AFu) ||  // Hangul Syllables
           (cp >= 0x1100u && cp <= 0x11FFu) ||  // Hangul Jamo
           (cp >= 0x3130u && cp <= 0x318Fu);    // Hangul Compatibility Jamo
}

bool is_cjk_kana_or_hangul_cp(uint32_t cp) {
    return (cp == 0x3005u) ||                   // Ideographic iteration mark (々)
           is_kana_cp(cp) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||  // CJK Extension A
           (cp >= 0x4E00u && cp <= 0x9FFFu) ||  // CJK Unified Ideographs
           is_hangul_cp(cp);
}

bool contains_cjk_or_kana_or_hangul(const std::string& utf8) {
    size_t i = 0;
    uint32_t cp = 0;
    while (decode_next_utf8(utf8, i, cp)) {
        if (is_cjk_kana_or_hangul_cp(cp)) return true;
    }
    return false;
}

bool contains_unexpected_source_script(
    const std::string& utf8,
    const std::string& src_lang,
    const std::string& tgt_lang) {
    const std::string t = util::to_lower_ascii(util::trim_ascii(tgt_lang));
    if (is_non_cjk_target_lang(t)) {
        return contains_cjk_or_kana_or_hangul(utf8);
    }
    size_t i = 0;
    uint32_t cp = 0;
    while (decode_next_utf8(utf8, i, cp)) {
        if (t == "ko") {
            // Valid Hangul is expected; only flag residual Japanese kana/iteration marks
            if (src_lang == "ja" && (is_kana_cp(cp) || cp == 0x3005u)) return true;
        } else if (t == "zh-cn" || t == "zh-tw" || t == "zh") {
            // Valid Hanzi is expected; only flag residual Japanese kana or Korean Hangul
            if (is_kana_cp(cp) || is_hangul_cp(cp)) return true;
        } else if (t == "ja") {
            if (src_lang == "ko" && is_hangul_cp(cp)) return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// 15-Language Deterministic Post-TL Kinship & Honorifics Safety Net
// -----------------------------------------------------------------------------

enum class KinshipSlot : uint8_t {
    MotherFormal = 0,
    Mother,
    FatherFormal,
    Father,
    OldManDad,
    Grandpa,
    OldGeezer,
    Grandma,
    OldHag,
    OlderBroFormal,
    OlderBro,
    BroBoss,
    OlderSisFormal,
    OlderSis,
    SisBoss,
    YoungerBro,
    YoungerSis,
    Uncle,
    MiddleAgedGuy,
    Aunt,
    MasterHouse,
    HusbandMaster,
    MadamWife,
    YoungLady,
    YoungMaster,
    BoyPolite,
    KidBoy,
    Brat,
    MartialMaster,
    Captain,
    BossPresident,
    ShopManager,
    ChiefPresident,
    Count,
};

struct KinshipLangRow {
    const char* lang_code;
    std::array<const char*, static_cast<size_t>(KinshipSlot::Count)> terms;
};

const KinshipLangRow* find_kinship_lang_row(const std::string& tgt_code) {
    static const std::array<KinshipLangRow, 15> kTable = {{
        {"en", {
            "Mother", "Mom", "Father", "Dad", "old man",
            "Grandpa", "old geezer", "Grandma", "old hag",
            "Brother", "big bro", "boss", "Sister", "big sis", "boss",
            "little bro", "little sis", "Uncle", "mister", "Auntie",
            "Master", "Sir", "Ma'am", "Miss", "Young Master",
            "kid", "kid", "brat", "Master", "Captain", "Boss", "Manager", "Chief"
        }},
        {"id", {
            "Ibu", "Ibu", "Ayah", "Ayah", "Ayah",
            "Kakek", "pak tua", "Nenek", "nenek tua",
            "Kakak", "Kakak", "Bang", "Kakak", "Kakak", "Kak",
            "Dik", "Dik", "Paman", "Om", "Bibi",
            "Tuan", "Tuan", "Nyonya", "Nona", "Tuan Muda",
            "Nak", "Nak", "bocah", "Guru", "Kapten", "Bos", "Manajer", "Ketua"
        }},
        {"ms", {
            "Ibu", "Mak", "Ayah", "Ayah", "Ayah",
            "Datuk", "orang tua", "Nenek", "nenek tua",
            "Abang", "Abang", "Abang", "Kakak", "Kakak", "Kak",
            "Adik", "Adik", "Pak Cik", "Pak Cik", "Mak Cik",
            "Tuan", "Tuan", "Puan", "Cik", "Tuan Muda",
            "Dik", "Dik", "budak", "Guru", "Kapten", "Bos", "Pengurus", "Ketua"
        }},
        {"es", {
            "Madre", "Mamá", "Padre", "Papá", "viejo",
            "Abuelo", "viejo", "Abuela", "vieja",
            "Hermano", "hermano mayor", "jefe", "Hermana", "hermana mayor", "jefa",
            "hermanito", "hermanita", "Tío", "señor", "Tía",
            "Amo", "Señor", "Señora", "Señorita", "Joven Amo",
            "chico", "chico", "mocoso", "Maestro", "Capitán", "Jefe", "Gerente", "Presidente"
        }},
        {"fr", {
            "Mère", "Maman", "Père", "Papa", "vieux",
            "Papy", "vieux", "Mamie", "vieille",
            "Frère", "grand frère", "chef", "Sœur", "grande sœur", "cheffe",
            "petit frère", "petite sœur", "Oncle", "monsieur", "Tante",
            "Maître", "Monsieur", "Madame", "Mademoiselle", "Jeune Maître",
            "petit", "gamin", "gamin", "Maître", "Capitaine", "Patron", "Gérant", "Chef"
        }},
        {"de", {
            "Mutter", "Mama", "Vater", "Papa", "Alter",
            "Opa", "alter Knacker", "Oma", "alte Hexe",
            "Bruder", "großer Bruder", "Boss", "Schwester", "große Schwester", "Chefin",
            "kleiner Bruder", "kleine Schwester", "Onkel", "Herr", "Tante",
            "Meister", "Herr", "gnädige Frau", "Fräulein", "junger Herr",
            "Kleiner", "Junge", "Bengel", "Meister", "Hauptmann", "Chef", "Filialleiter", "Leiter"
        }},
        {"pt", {
            "Mãe", "Mamãe", "Pai", "Papai", "velho",
            "Vovô", "velhote", "Vovó", "velha",
            "Irmão", "irmão mais velho", "chefe", "Irmã", "irmã mais velha", "chefe",
            "irmãozinho", "irmãzinha", "Tio", "tio", "Tia",
            "Mestre", "Senhor", "Senhora", "Senhorita", "Jovem Mestre",
            "garoto", "garoto", "moleque", "Mestre", "Capitão", "Chefe", "Gerente", "Presidente"
        }},
        {"it", {
            "Madre", "Mamma", "Padre", "Papà", "vecchio",
            "Nonno", "vecchiaccio", "Nonna", "vecchiaccia",
            "Fratello", "fratellone", "capo", "Sorella", "sorellona", "capo",
            "fratellino", "sorellina", "Zio", "signore", "Zia",
            "Padrone", "Signore", "Signora", "Signorina", "Signorino",
            "ragazzino", "ragazzino", "moccioso", "Maestro", "Capitano", "Capo", "Direttore", "Presidente"
        }},
        {"ru", {
            "Матушка", "Мама", "Отец", "Папа", "старик",
            "Дедушка", "старикашка", "Бабушка", "старуха",
            "Брат", "братик", "босс", "Сестра", "сестричка", "босс",
            "братишка", "сестрёнка", "Дядя", "дядька", "Тётя",
            "Хозяин", "Господин", "Госпожа", "Барышня", "Молодой господин",
            "мальчик", "малыш", "малец", "Учитель", "Капитан", "Босс", "Управляющий", "Глава"
        }},
        {"vi", {
            "Mẹ", "Mẹ", "Cha", "Bố", "ông già",
            "Ông", "lão già", "Bà", "bà già",
            "Anh", "Anh", "Đại ca", "Chị", "Chị", "Chị đại",
            "Em trai", "Em gái", "Chú", "Ông chú", "Cô",
            "Chủ nhân", "Ông chủ", "Bà chủ", "Tiểu thư", "Thiếu gia",
            "Cậu bé", "Nhóc", "nhóc con", "Sư phụ", "Đội trưởng", "Giám đốc", "Quản lý", "Trưởng phòng"
        }},
        {"th", {
            "ท่านแม่", "แม่", "ท่านพ่อ", "พ่อ", "ตาแก่",
            "คุณปู่", "ตาแก่", "คุณย่า", "ยายแก่",
            "ท่านพี่", "พี่ชาย", "ลูกพี่", "ท่านพี่", "พี่สาว", "เจ๊",
            "น้องชาย", "น้องสาว", "คุณลุง", "ลุง", "คุณป้า",
            "นายท่าน", "คุณชาย", "คุณนาย", "คุณหนู", "คุณชาย",
            "เจ้าหนู", "เจ้าหนู", "ไอ้หนู", "อาจารย์", "หัวหน้า", "ท่านประธาน", "ผู้จัดการ", "ประธาน"
        }},
        {"ar", {
            "أمي", "أمي", "أبي", "أبي", "العجوز",
            "جدي", "العجوز", "جدتي", "العجوز",
            "أخي", "أخي الكبير", "الزعيم", "أختي", "أختي الكبرى", "الزعيمة",
            "أخي الصغير", "أختي الصغيرة", "عمي", "يا عم", "خالتي",
            "سيدي", "سيدي", "سيدتي", "آنستي", "سيدي الشاب",
            "يا فتى", "يا فتى", "أيها الفتى", "معلمي", "القائد", "المدير", "مدير المتجر", "الرئيس"
        }},
        {"ko", {
            "어머니", "엄마", "아버지", "아빠", "아버지",
            "할아버지", "영감", "할머니", "할망구",
            "오빠", "형", "형님", "언니", "누나", "누님",
            "남동생", "여동생", "아저씨", "아저씨", "아줌마",
            "주인님", "서방님", "사모님", "아가씨", "도련님",
            "꼬마야", "꼬마야", "꼬맹이", "스승님", "대장", "사장님", "점장님", "부장님"
        }},
        {"zh-cn", {
            "母亲", "妈妈", "父亲", "爸爸", "老爸",
            "爷爷", "老头子", "奶奶", "老太婆",
            "兄长", "哥哥", "大哥", "姐姐", "姐姐", "大姐",
            "弟弟", "妹妹", "叔叔", "大叔", "阿姨",
            "主人", "老爷", "夫人", "大小姐", "少爷",
            "小朋友", "小子", "小鬼", "师父", "队长", "社长", "店长", "部长"
        }},
        {"zh-tw", {
            "母親", "媽媽", "父親", "爸爸", "老爸",
            "爺爺", "老頭子", "奶奶", "老太婆",
            "兄長", "哥哥", "大哥", "姊姊", "姊姊", "大姊",
            "弟弟", "妹妹", "叔叔", "大叔", "阿姨",
            "主人", "老爺", "夫人", "大小姐", "少爺",
            "小朋友", "小子", "小鬼", "師父", "隊長", "社長", "店長", "部長"
        }},
    }};

    std::string key = util::to_lower_ascii(util::trim_ascii(tgt_code));
    if (key == "zh") key = "zh-cn";
    for (const auto& row : kTable) {
        if (key == row.lang_code) return &row;
    }
    return nullptr;
}

bool is_pure_ascii_str(const std::string& s) {
    for (unsigned char c : s) {
        if (c >= 0x80u) return false;
    }
    return true;
}

bool is_ascii_letter_or_digit(unsigned char c) {
    return std::isalnum(c) != 0;
}

std::string apply_ascii_case_from_source(const std::string& matched_src, const std::string& target_repl) {
    if (target_repl.empty() || !is_pure_ascii_str(target_repl)) {
        return target_repl;
    }
    bool any_alpha = false;
    bool all_upper = true;
    for (unsigned char c : matched_src) {
        if (std::isalpha(c)) {
            any_alpha = true;
            if (!std::isupper(c)) all_upper = false;
        }
    }
    std::string out = target_repl;
    if (any_alpha && all_upper && matched_src.size() >= 2) {
        for (char& ch : out) {
            ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        }
        return out;
    }
    if (!matched_src.empty() && std::isupper(static_cast<unsigned char>(matched_src[0])) &&
        std::islower(static_cast<unsigned char>(out[0]))) {
        out[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out[0])));
    }
    return out;
}

std::string enforce_honorifics_policy_postproc(
    const std::string& text,
    const std::string& policy,
    const std::string& target_lang,
    const std::map<std::string, std::string>& glossary) {
    const std::string pol = ComicTranslator::normalize_honorifics_policy(policy);
    const std::string tgt = util::to_lower_ascii(util::trim_ascii(target_lang));
    if (text.empty() || pol == "keep" || tgt == "ja") {
        return text;
    }

    // Build protected set of user-defined glossary destination terms (user glossary always wins)
    std::unordered_set<std::string> protected_dst_lower;
    for (const auto& [gsrc, gdst] : glossary) {
        const std::string d = util::to_lower_ascii(util::trim_ascii(gdst));
        if (!d.empty()) protected_dst_lower.insert(d);
    }

    std::string out = text;

    // 1. Kinship / Romaji title localization (ONLY if target_lang is in the 15-language table)
    if (const KinshipLangRow* lang_row = find_kinship_lang_row(tgt)) {
        struct StemRule {
            const char* stem;
            KinshipSlot slot;
        };
        // Longest-match-first ordering guarantees ojii-san before oji-san, obaa-san before oba-san, etc.
        static const std::vector<StemRule> kStems = []() {
            std::vector<StemRule> v = {
                {"goshujin-sama", KinshipSlot::MasterHouse},
                {"otouto-kun", KinshipSlot::YoungerBro},
                {"imouto-chan", KinshipSlot::YoungerSis},
                {"danna-sama", KinshipSlot::HusbandMaster},
                {"danna-san", KinshipSlot::HusbandMaster},
                {"okaa-sama", KinshipSlot::MotherFormal},
                {"okaa-chan", KinshipSlot::Mother},
                {"okaa-san", KinshipSlot::Mother},
                {"otou-sama", KinshipSlot::FatherFormal},
                {"otou-chan", KinshipSlot::Father},
                {"otou-san", KinshipSlot::Father},
                {"ojii-sama", KinshipSlot::Grandpa},
                {"ojii-chan", KinshipSlot::Grandpa},
                {"ojii-san", KinshipSlot::Grandpa},
                {"obaa-sama", KinshipSlot::Grandma},
                {"obaa-chan", KinshipSlot::Grandma},
                {"obaa-san", KinshipSlot::Grandma},
                {"onii-sama", KinshipSlot::OlderBroFormal},
                {"onii-chan", KinshipSlot::OlderBro},
                {"onii-san", KinshipSlot::OlderBro},
                {"onee-sama", KinshipSlot::OlderSisFormal},
                {"onee-chan", KinshipSlot::OlderSis},
                {"onee-san", KinshipSlot::OlderSis},
                {"ojou-sama", KinshipSlot::YoungLady},
                {"ojou-chan", KinshipSlot::YoungLady},
                {"ojou-san", KinshipSlot::YoungLady},
                {"obocchama", KinshipSlot::YoungMaster},
                {"boku-chan", KinshipSlot::BoyPolite},
                {"boku-san", KinshipSlot::BoyPolite},
                {"oku-sama", KinshipSlot::MadamWife},
                {"oku-san", KinshipSlot::MadamWife},
                {"oji-sama", KinshipSlot::Uncle},
                {"oji-chan", KinshipSlot::Uncle},
                {"oji-san", KinshipSlot::Uncle},
                {"oba-sama", KinshipSlot::Aunt},
                {"oba-chan", KinshipSlot::Aunt},
                {"oba-san", KinshipSlot::Aunt},
                {"chichi-ue", KinshipSlot::FatherFormal},
                {"haha-ue", KinshipSlot::MotherFormal},
                {"kaa-chan", KinshipSlot::Mother},
                {"kaa-san", KinshipSlot::Mother},
                {"tou-chan", KinshipSlot::Father},
                {"tou-san", KinshipSlot::Father},
                {"jii-chan", KinshipSlot::Grandpa},
                {"jii-san", KinshipSlot::Grandpa},
                {"baa-chan", KinshipSlot::Grandma},
                {"baa-san", KinshipSlot::Grandma},
                {"nii-sama", KinshipSlot::OlderBroFormal},
                {"nii-chan", KinshipSlot::OlderBro},
                {"nii-san", KinshipSlot::OlderBro},
                {"nee-sama", KinshipSlot::OlderSisFormal},
                {"nee-chan", KinshipSlot::OlderSis},
                {"nee-san", KinshipSlot::OlderSis},
                {"ani-ue", KinshipSlot::OlderBroFormal},
                {"ane-ue", KinshipSlot::OlderSisFormal},
                {"bocchama", KinshipSlot::YoungMaster},
                {"bocchan", KinshipSlot::YoungMaster},
                {"ofukuro", KinshipSlot::Mother},
                {"shishou", KinshipSlot::MartialMaster},
                {"taichou", KinshipSlot::Captain},
                {"danchou", KinshipSlot::Captain},
                {"shachou", KinshipSlot::BossPresident},
                {"tenchou", KinshipSlot::ShopManager},
                {"kaichou", KinshipSlot::ChiefPresident},
                {"buchou", KinshipSlot::ChiefPresident},
                {"oyabun", KinshipSlot::BossPresident},
                {"oyaji", KinshipSlot::OldManDad},
                {"jijii", KinshipSlot::OldGeezer},
                {"babaa", KinshipSlot::OldHag},
                {"aniki", KinshipSlot::BroBoss},
                {"aneki", KinshipSlot::SisBoss},
                {"anego", KinshipSlot::SisBoss},
                {"ossan", KinshipSlot::MiddleAgedGuy},
                {"bouya", KinshipSlot::KidBoy},
                {"kozou", KinshipSlot::Brat},
            };
            std::sort(v.begin(), v.end(), [](const StemRule& a, const StemRule& b) {
                return std::strlen(a.stem) > std::strlen(b.stem);
            });
            return v;
        }();

        for (const auto& rule : kStems) {
            const std::string stem(rule.stem);
            if (protected_dst_lower.count(stem)) continue;

            const char* raw_repl = lang_row->terms[static_cast<size_t>(rule.slot)];
            if (!raw_repl || !raw_repl[0]) continue;
            const std::string base_repl(raw_repl);

            size_t pos = 0;
            while (pos < out.size()) {
                const size_t hit = find_icase(out, stem, pos);
                if (hit == std::string::npos) break;
                const size_t end = hit + stem.size();

                const bool left_ok = (hit == 0) ||
                    (!is_ascii_letter_or_digit(static_cast<unsigned char>(out[hit - 1])) &&
                     out[hit - 1] != '-' &&
                     static_cast<unsigned char>(out[hit - 1]) < 0x80u);
                const bool right_ok = (end >= out.size()) ||
                    (!is_ascii_letter_or_digit(static_cast<unsigned char>(out[end])) &&
                     out[end] != '-' &&
                     static_cast<unsigned char>(out[end]) < 0x80u);

                if (!left_ok || !right_ok) {
                    pos = hit + 1;
                    continue;
                }

                const std::string matched = out.substr(hit, stem.size());
                const std::string repl = apply_ascii_case_from_source(matched, base_repl);
                out.replace(hit, stem.size(), repl);
                pos = hit + repl.size();
            }
        }
    }

    // 2. Hyphenated honorific suffix stripper (runs AFTER kinship conversion)
    static const std::array<const char*, 7> kSuffixes = {
        "-senpai", "-chan", "-sama", "-dono", "-san", "-kun", "-tan"
    };
    for (const char* suf_cstr : kSuffixes) {
        const std::string suf(suf_cstr);
        size_t pos = 0;
        while (pos < out.size()) {
            const size_t hit = find_icase(out, suf, pos);
            if (hit == std::string::npos) break;
            const size_t end = hit + suf.size();

            // Must be attached to a preceding name character (ASCII letter/digit or UTF-8 multi-byte)
            const bool has_name_before = (hit > 0) &&
                (is_ascii_letter_or_digit(static_cast<unsigned char>(out[hit - 1])) ||
                 static_cast<unsigned char>(out[hit - 1]) >= 0x80u);
            // Must end at word boundary (end-of-string, whitespace, or punctuation like , . ! ? 's)
            const bool right_ok = (end >= out.size()) ||
                (!is_ascii_letter_or_digit(static_cast<unsigned char>(out[end])) &&
                 out[end] != '-');

            if (!has_name_before || !right_ok) {
                pos = hit + 1;
                continue;
            }

            // Respect user glossary destination if the full "Name-san" token is explicitly in glossary
            size_t word_start = hit;
            while (word_start > 0 &&
                   (is_ascii_letter_or_digit(static_cast<unsigned char>(out[word_start - 1])) ||
                    static_cast<unsigned char>(out[word_start - 1]) >= 0x80u)) {
                --word_start;
            }
            const std::string full_token_lower = util::to_lower_ascii(out.substr(word_start, end - word_start));
            if (protected_dst_lower.count(full_token_lower)) {
                pos = end;
                continue;
            }

            out.erase(hit, suf.size());
            pos = hit;
        }
    }

    return out;
}

bool is_pure_punct_or_digits(const std::string& utf8) {
    size_t i = 0;
    uint32_t cp = 0;
    bool has_any = false;
    while (decode_next_utf8(utf8, i, cp)) {
        has_any = true;
        if (is_cjk_kana_or_hangul_cp(cp)) return false;
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return false;
        if (cp >= 0x00C0u && cp <= 0x024Fu) return false;  // Latin extended letters
        if (cp >= 0xFF21u && cp <= 0xFF3Au) return false;  // Fullwidth A-Z
        if (cp >= 0xFF41u && cp <= 0xFF5Au) return false;  // Fullwidth a-z
    }
    return has_any;
}

std::string short_bubble_class_label(const std::string& raw_class) {
    const std::string c = util::to_lower_ascii(util::trim_ascii(raw_class));
    if (c.empty()) return {};
    if (c == "thoughtbubble" || c == "thought") return "Thought";
    if (c == "narrationbox" || c == "narration" || c == "caption") return "Narration";
    if (c == "shoutbubble" || c == "shout" || c == "scream") return "Shout";
    if (c == "whisperbubble" || c == "whisper") return "Whisper";
    if (c == "borderlessdialogue" || c == "borderless") return "Borderless";
    if (c == "speechbubble" || c == "speech") return "Speech";
    return {};
}

std::string format_bubble_semantic_prefix(const std::string& bubble_class, int panel_id, int speaker_id = -1) {
    const std::string cls = short_bubble_class_label(bubble_class);
    std::string tag;
    if (panel_id >= 0) {
        tag += "P" + std::to_string(panel_id + 1);
    }
    if (!cls.empty() && (panel_id >= 0 || speaker_id >= 0 || cls != "Speech")) {
        if (!tag.empty()) tag += "|";
        tag += cls;
    }
    if (speaker_id >= 0) {
        if (!tag.empty()) tag += "|";
        tag += "Spk" + std::to_string(speaker_id + 1);
    }
    if (!tag.empty()) {
        return "[" + tag + "] ";
    }
    return {};
}

std::string strip_echoed_semantic_prefix(const std::string& text) {
    const std::string trimmed = util::trim_ascii(text);
    if (trimmed.size() < 4 || trimmed[0] != '[') return text;
    const size_t close = trimmed.find(']');
    if (close == std::string::npos || close > 36) return text;
    const std::string inside = trimmed.substr(1, close - 1);
    const bool looks_like_panel = (inside.size() >= 2 && (inside[0] == 'P' || inside[0] == 'p') &&
                                   std::isdigit(static_cast<unsigned char>(inside[1])));
    const bool looks_like_spk = (inside.size() >= 4 &&
                                 (inside.rfind("Spk", 0) == 0 || inside.rfind("spk", 0) == 0) &&
                                 std::isdigit(static_cast<unsigned char>(inside[3])));
    const bool looks_like_cls = !short_bubble_class_label(inside).empty() ||
                                (inside.find("|Spk") != std::string::npos);
    if (looks_like_panel || looks_like_spk || looks_like_cls) {
        return util::trim_ascii(trimmed.substr(close + 1));
    }
    return text;
}

// -----------------------------------------------------------------------------
// Static Provider & Target Language Registries
// -----------------------------------------------------------------------------

const std::vector<ProviderSpec>& all_provider_specs() {
    static const std::vector<ProviderSpec> kSpecs = {
        {
            "lmstudio", "LM Studio (Local)", kDefaultLmStudioBaseUrl,
            kDefaultLmStudioModel, kDefaultLmStudioApiKey,
            false, true, true, "openai",
            true, true, true, true, true,
            {},
        },
        {
            "ollama", "Ollama (Local)", kDefaultOllamaBaseUrl,
            "qwen2.5:7b", "",
            false, true, true, "openai",
            true, true, true, true, true,
            {},
        },
        {
            "openai", "OpenAI", "https://api.openai.com/v1",
            "gpt-4o-mini", "",
            true, true, false, "openai",
            true, true, false, true, true,
            {},
        },
        {
            "gemini", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
            "gemini-2.5-flash", "",
            true, true, false, "openai",
            true, true, false, false, true,
            {},
        },
        {
            "anthropic", "Anthropic (Claude)", "https://api.anthropic.com/v1",
            "claude-sonnet-4-20250514", "",
            true, true, false, "anthropic",
            false, true, true, false, true,
            {},
        },
        {
            "deepseek", "DeepSeek", "https://api.deepseek.com/v1",
            "deepseek-chat", "",
            true, true, false, "openai",
            false, false, false, true, false,
            {},
        },
        {
            "openrouter", "OpenRouter", "https://openrouter.ai/api/v1",
            "google/gemini-2.5-flash", "",
            true, true, false, "openai",
            true, true, true, true, true,
            {
                {"HTTP-Referer", "https://github.com/comic-translator"},
                {"X-Title", "Vellum"},
            },
        },
        {
            "custom", "Custom (OpenAI-Compatible)", "",
            "", "",
            false, true, false, "openai",
            true, true, true, true, true,
            {},
        },
        {
            "none", "None (Manual / No-LLM)", "",
            "", "",
            false, false, true, "none",
            false, false, false, false, false,
            {},
        },
    };
    return kSpecs;
}

const std::vector<TargetLanguageSpec>& all_target_languages() {
    static const std::vector<TargetLanguageSpec> kLangs = {
        {
            "id", "Indonesian", "Bahasa Indonesia", false,
            "Write natural, expressive spoken comic Indonesian (Bahasa Indonesia). "
            "Keep character tone, emotion, and casual slang natural for speech bubbles "
            "(use 'aku/kamu', 'kau', or casual 'gue/lu' when the speaker is rough/slangy; "
            "never sound stiff or machine-translated).",
            {"id", "ind", "indonesian", "bahasa", "bahasa indonesia", "indo"},
        },
        {
            "en", "English", "English", false,
            "Write natural, idiomatic comic-book English. "
            "Use punchy phrasing, natural contractions, and expressive slang that fits each character's emotion and tone.",
            {"en", "en-us", "en-gb", "eng", "english"},
        },
        {
            "ja", "Japanese", "日本語", false,
            "Write natural, expressive Japanese comic dialogue (日本語) matching each speaker's register, "
            "pronouns, and sentence-ending particles naturally for manga bubbles.",
            {"ja", "jp", "jpn", "japanese", "日本語"},
        },
        {
            "ko", "Korean", "한국어", false,
            "Write natural, expressive Korean comic dialogue (한국어) with appropriate speech levels "
            "(반말/존댓말) matching character relationships and scene tension.",
            {"ko", "kr", "kor", "korean", "한국어"},
        },
        {
            "zh-CN", "Chinese (Simplified)", "简体中文", false,
            "Write natural, idiomatic Simplified Chinese comic dialogue (简体中文) with lively pacing, "
            "authentic colloquial expressions, and tone fitting each character.",
            {"zh-cn", "zh_cn", "zh-hans", "zh_hans", "zh", "zho", "chi", "cn",
             "chinese", "chinese simplified", "simplified chinese",
             "chinese (simplified)", "简体中文", "中文"},
        },
        {
            "zh-TW", "Chinese (Traditional)", "繁體中文", false,
            "Write natural, idiomatic Traditional Chinese comic dialogue (繁體中文, Taiwan/HK comic style) "
            "with lively pacing and authentic spoken phrasing.",
            {"zh-tw", "zh_tw", "zh-hant", "zh_hant", "zh-hk", "tw",
             "chinese traditional", "traditional chinese",
             "chinese (traditional)", "繁體中文"},
        },
        {
            "es", "Spanish", "Español", false,
            "Write natural, expressive comic-book Spanish (Español) using colloquial phrasing, "
            "appropriate register (tú/usted), and punchy dialogue suited for speech bubbles.",
            {"es", "es-es", "es-mx", "es-419", "spa", "spanish", "español", "espanol"},
        },
        {
            "fr", "French", "Français", false,
            "Write natural, expressive comic-book French (Français) with authentic spoken tone, "
            "appropriate tutoiement/vouvoiement, and crisp bubble-friendly phrasing.",
            {"fr", "fr-fr", "fra", "fre", "french", "français", "francais"},
        },
        {
            "de", "German", "Deutsch", false,
            "Write natural, idiomatic comic-book German (Deutsch) with lively spoken phrasing, "
            "natural du/Sie register, and punchy dialogue.",
            {"de", "de-de", "deu", "ger", "german", "deutsch"},
        },
        {
            "pt", "Portuguese", "Português", false,
            "Write natural, expressive comic-book Portuguese (Português) with lively colloquial phrasing "
            "and authentic emotional nuance suitable for speech bubbles.",
            {"pt", "pt-br", "pt-pt", "por", "portuguese", "português", "portugues"},
        },
        {
            "ru", "Russian", "Русский", false,
            "Write natural, expressive comic-book Russian (Русский) with vivid colloquial tone, "
            "appropriate ты/вы register, and punchy dialogue.",
            {"ru", "rus", "russian", "русский"},
        },
        {
            "vi", "Vietnamese", "Tiếng Việt", false,
            "Write natural, expressive comic-book Vietnamese (Tiếng Việt) using authentic pronouns "
            "(tôi/cậu, tao/mày, anh/em, etc.) that accurately reflect character relationships and emotion.",
            {"vi", "vn", "vie", "vietnamese", "tiếng việt", "tieng viet"},
        },
        {
            "th", "Thai", "ไทย", false,
            "Write natural, expressive comic-book Thai (ภาษาไทย) with fitting pronouns, particles "
            "(ครับ/ค่ะ/นะ/เว้ย), and lively colloquial rhythm for comic bubbles.",
            {"th", "tha", "thai", "ไทย", "ภาษาไทย"},
        },
        {
            "ms", "Malay", "Bahasa Melayu", false,
            "Write natural, expressive comic-book Malay (Bahasa Melayu) using natural spoken phrasing "
            "(aku/kau, saya/awak) matching each character's tone and emotion.",
            {"ms", "my", "msa", "may", "malay", "bahasa melayu", "melayu"},
        },
        {
            "ar", "Arabic", "العربية", true,
            "Write natural, expressive comic-book Arabic (العربية) with clear, vivid, and concise phrasing "
            "suitable for comic speech bubbles while capturing each character's emotion.",
            {"ar", "ara", "arabic", "العربية"},
        },
        {
            "it", "Italian", "Italiano", false,
            "Write natural, expressive comic-book Italian (Italiano) with idiomatic spoken tone, "
            "appropriate tu/Lei register, and crisp bubble-friendly dialogue.",
            {"it", "ita", "italian", "italiano"},
        },
    };
    return kLangs;
}

// -----------------------------------------------------------------------------
// Dual HTTP (cpp-httplib) & HTTPS (WinHTTP) Transport Layer
// -----------------------------------------------------------------------------

struct ParsedUrl {
    bool valid = false;
    bool is_https = false;
    std::string host;
    int port = 80;
    std::string path_and_query = "/";
};

ParsedUrl parse_http_url(const std::string& raw_url) {
    ParsedUrl out;
    std::string s = util::trim_ascii(raw_url);
    if (s.empty()) return out;

    if (starts_with_icase(s, "https://")) {
        out.is_https = true;
        out.port = 443;
        s = s.substr(8);
    } else if (starts_with_icase(s, "http://")) {
        out.is_https = false;
        out.port = 80;
        s = s.substr(7);
    } else {
        out.is_https = false;
        out.port = 80;
    }

    std::string authority;
    const size_t slash_pos = s.find('/');
    const size_t query_pos = s.find('?');
    size_t split_pos = std::string::npos;
    if (slash_pos != std::string::npos && query_pos != std::string::npos) {
        split_pos = std::min(slash_pos, query_pos);
    } else if (slash_pos != std::string::npos) {
        split_pos = slash_pos;
    } else if (query_pos != std::string::npos) {
        split_pos = query_pos;
    }

    if (split_pos != std::string::npos) {
        authority = s.substr(0, split_pos);
        out.path_and_query = s.substr(split_pos);
        if (out.path_and_query.empty() || out.path_and_query[0] != '/') {
            out.path_and_query = "/" + out.path_and_query;
        }
    } else {
        authority = s;
        out.path_and_query = "/";
    }

    if (authority.empty()) return out;

    // Handle bracketed IPv6 host `[::1]:1234`
    if (authority.front() == '[') {
        const size_t close_br = authority.find(']');
        if (close_br == std::string::npos) return out;
        out.host = authority.substr(1, close_br - 1);
        if (close_br + 1 < authority.size() && authority[close_br + 1] == ':') {
            try {
                out.port = std::stoi(authority.substr(close_br + 2));
            } catch (...) {
                return out;
            }
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out.host = authority.substr(0, colon);
            try {
                out.port = std::stoi(authority.substr(colon + 1));
            } catch (...) {
                return out;
            }
        } else {
            out.host = authority;
        }
    }

    if (out.host.empty() || out.port <= 0 || out.port > 65535) {
        return out;
    }
    out.valid = true;
    return out;
}

struct HttpResponse {
    int status_code = 0;
    std::string body;
    bool transport_error = false;
    bool timed_out = false;
    std::string error_message;
};

// Reusable HTTP keep-alive client pool per (host:port) so multi-page batch requests
// avoid TCP handshake overhead on every page.
struct HttpClientPool {
    std::mutex mutex;
    std::unordered_map<std::string, std::vector<std::unique_ptr<httplib::Client>>> idle;

    std::unique_ptr<httplib::Client> acquire(const std::string& host, int port) {
        const std::string key = host + ":" + std::to_string(port);
        std::lock_guard<std::mutex> lock(mutex);
        auto it = idle.find(key);
        if (it != idle.end() && !it->second.empty()) {
            auto client = std::move(it->second.back());
            it->second.pop_back();
            return client;
        }
        auto client = std::make_unique<httplib::Client>(host, port);
        client->set_keep_alive(true);
        return client;
    }

    void release(const std::string& host, int port, std::unique_ptr<httplib::Client> client) {
        if (!client) return;
        const std::string key = host + ":" + std::to_string(port);
        std::lock_guard<std::mutex> lock(mutex);
        auto& bucket = idle[key];
        if (bucket.size() < 4) {
            bucket.push_back(std::move(client));
        }
    }
};

HttpClientPool& shared_http_client_pool() {
    static HttpClientPool pool;
    return pool;
}

HttpResponse http_request_cpp_httplib(
    const std::string& method,
    const ParsedUrl& parsed,
    const std::vector<std::pair<std::string, std::string>>& headers,
    const std::string& body,
    double timeout_seconds) {
    auto run_once = [&](const std::string& connect_host) -> HttpResponse {
        HttpResponse out;
        try {
            auto client = shared_http_client_pool().acquire(connect_host, parsed.port);
            const double conn_sec = std::min(10.0, std::max(1.0, timeout_seconds));
            const int conn_s = static_cast<int>(conn_sec);
            const int conn_us = static_cast<int>((conn_sec - conn_s) * 1'000'000.0);
            const int rw_s = static_cast<int>(std::max(1.0, timeout_seconds));
            const int rw_us = static_cast<int>((std::max(1.0, timeout_seconds) - rw_s) * 1'000'000.0);

            client->set_connection_timeout(conn_s, conn_us);
            client->set_read_timeout(rw_s, rw_us);
            client->set_write_timeout(std::max(10, rw_s), rw_us);
            client->set_keep_alive(true);
            client->set_follow_location(method == "GET");

            httplib::Headers hmap;
            std::string content_type = "application/json";
            for (const auto& [k, v] : headers) {
                if (util::to_lower_ascii(k) == "content-type") {
                    content_type = v;
                } else {
                    hmap.emplace(k, v);
                }
            }

            httplib::Result res = (method == "POST")
                ? client->Post(parsed.path_and_query, hmap, body, content_type)
                : client->Get(parsed.path_and_query, hmap);

            if (!res) {
                out.transport_error = true;
                const auto err = res.error();
                out.timed_out = (err == httplib::Error::ConnectionTimeout ||
                                 err == httplib::Error::Read ||
                                 err == httplib::Error::Write);
                out.error_message = httplib::to_string(err);
                return out;  // Drop broken socket instead of returning to pool
            }

            out.status_code = res->status;
            out.body = std::move(res->body);
            shared_http_client_pool().release(connect_host, parsed.port, std::move(client));
            return out;
        } catch (const std::exception& ex) {
            out.transport_error = true;
            out.error_message = ex.what();
            return out;
        }
    };

    const bool is_localhost = (util::to_lower_ascii(parsed.host) == "localhost");
    if (is_localhost) {
        // Prefer IPv4 loopback on Windows so local servers don't stall on ::1
        HttpResponse v4 = run_once("127.0.0.1");
        if (!v4.transport_error) {
            return v4;
        }
        HttpResponse fallback = run_once("localhost");
        return fallback.transport_error ? v4 : fallback;
    }

    return run_once(parsed.host);
}

HttpResponse http_request_winhttp(
    const std::string& method,
    const ParsedUrl& parsed,
    const std::vector<std::pair<std::string, std::string>>& headers,
    const std::string& body,
    double timeout_seconds) {
    HttpResponse out;

    const int total_ms = clamp_i(static_cast<int>(std::llround(timeout_seconds * 1000.0)), 1000, 300000);
    const int resolve_ms = std::min(15000, total_ms);
    const int connect_ms = std::min(15000, total_ms);
    const int send_ms = std::max(30000, total_ms);
    const int receive_ms = total_ms;

    WinHttpHandle session(WinHttpOpen(
        L"Vellum/2.0",
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0));
    if (!session) {
        out.transport_error = true;
        out.error_message = "WinHttpOpen failed (error " + std::to_string(GetLastError()) + ")";
        return out;
    }

    WinHttpSetTimeouts(session.h, resolve_ms, connect_ms, send_ms, receive_ms);

    const std::wstring whost = util::utf8_to_wide(parsed.host);
    WinHttpHandle connect(WinHttpConnect(
        session.h,
        whost.c_str(),
        static_cast<INTERNET_PORT>(parsed.port),
        0));
    if (!connect) {
        out.transport_error = true;
        out.error_message = "WinHttpConnect failed (error " + std::to_string(GetLastError()) + ")";
        return out;
    }

    const std::wstring wmethod = util::utf8_to_wide(method);
    const std::wstring wpath = util::utf8_to_wide(parsed.path_and_query);
    const DWORD flags = parsed.is_https ? WINHTTP_FLAG_SECURE : 0;

    WinHttpHandle request(WinHttpOpenRequest(
        connect.h,
        wmethod.c_str(),
        wpath.c_str(),
        nullptr,
        WINHTTP_NO_REFERER,
        WINHTTP_DEFAULT_ACCEPT_TYPES,
        flags));
    if (!request) {
        out.transport_error = true;
        out.error_message = "WinHttpOpenRequest failed (error " + std::to_string(GetLastError()) + ")";
        return out;
    }

    // Apply timeouts explicitly to the request handle as well (overrides 30s default receive timeout)
    WinHttpSetTimeouts(request.h, resolve_ms, connect_ms, send_ms, receive_ms);

    if (method == "GET") {
        DWORD redirect_policy = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
        WinHttpSetOption(
            request.h, WINHTTP_OPTION_REDIRECT_POLICY, &redirect_policy, sizeof(redirect_policy));
    }

    std::string raw_header_block;
    for (const auto& [k, v] : headers) {
        raw_header_block += k;
        raw_header_block += ": ";
        raw_header_block += v;
        raw_header_block += "\r\n";
    }
    if (!raw_header_block.empty()) {
        const std::wstring wheaders = util::utf8_to_wide(raw_header_block);
        WinHttpAddRequestHeaders(
            request.h,
            wheaders.c_str(),
            static_cast<DWORD>(wheaders.size()),
            WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    }

    const DWORD total_len = static_cast<DWORD>(body.size());
    if (!WinHttpSendRequest(
            request.h,
            WINHTTP_NO_ADDITIONAL_HEADERS,
            0,
            WINHTTP_NO_REQUEST_DATA,
            0,
            total_len,
            0)) {
        const DWORD err = GetLastError();
        out.transport_error = true;
        out.timed_out = (err == ERROR_WINHTTP_TIMEOUT);
        out.error_message = "WinHttpSendRequest failed (error " + std::to_string(err) + ")";
        return out;
    }

    // Stream request payload in 64 KiB chunks (handles large base64 vision payloads reliably)
    size_t sent = 0;
    while (sent < body.size()) {
        const DWORD chunk = static_cast<DWORD>(
            std::min<size_t>(65536ULL, body.size() - sent));
        DWORD written = 0;
        if (!WinHttpWriteData(request.h, body.data() + sent, chunk, &written)) {
            const DWORD err = GetLastError();
            out.transport_error = true;
            out.timed_out = (err == ERROR_WINHTTP_TIMEOUT);
            out.error_message = "WinHttpWriteData failed (error " + std::to_string(err) + ")";
            return out;
        }
        if (written == 0) {
            break;
        }
        sent += written;
    }

    if (!WinHttpReceiveResponse(request.h, nullptr)) {
        const DWORD err = GetLastError();
        out.transport_error = true;
        out.timed_out = (err == ERROR_WINHTTP_TIMEOUT);
        out.error_message = "WinHttpReceiveResponse failed (error " + std::to_string(err) + ")";
        return out;
    }

    DWORD status = 0;
    DWORD status_sz = sizeof(status);
    WinHttpQueryHeaders(
        request.h,
        WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_HEADER_NAME_BY_INDEX,
        &status,
        &status_sz,
        WINHTTP_NO_HEADER_INDEX);
    out.status_code = static_cast<int>(status);

    while (true) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(request.h, &avail)) {
            const DWORD err = GetLastError();
            out.transport_error = true;
            out.timed_out = (err == ERROR_WINHTTP_TIMEOUT);
            out.error_message = "WinHttpQueryDataAvailable failed (error " + std::to_string(err) + ")";
            return out;
        }
        if (avail == 0) {
            break;
        }
        if (out.body.size() + avail > kMaxHttpResponseBytes) {
            out.transport_error = true;
            out.error_message = "HTTP response exceeded 32 MiB limit.";
            return out;
        }
        const size_t prev_size = out.body.size();
        out.body.resize(prev_size + avail);
        DWORD read_bytes = 0;
        if (!WinHttpReadData(request.h, out.body.data() + prev_size, avail, &read_bytes)) {
            const DWORD err = GetLastError();
            out.transport_error = true;
            out.timed_out = (err == ERROR_WINHTTP_TIMEOUT);
            out.error_message = "WinHttpReadData failed (error " + std::to_string(err) + ")";
            return out;
        }
        out.body.resize(prev_size + read_bytes);
    }

    return out;
}

HttpResponse perform_http_request(
    const std::string& method,
    const std::string& full_url,
    const std::vector<std::pair<std::string, std::string>>& headers,
    const std::string& body,
    double timeout_seconds) {
    const ParsedUrl parsed = parse_http_url(full_url);
    if (!parsed.valid) {
        HttpResponse bad;
        bad.transport_error = true;
        bad.error_message = "Invalid URL: '" + full_url + "'";
        return bad;
    }

    if (parsed.is_https) {
        return http_request_winhttp(method, parsed, headers, body, timeout_seconds);
    }
    return http_request_cpp_httplib(method, parsed, headers, body, timeout_seconds);
}

std::string extract_http_error_detail(const HttpResponse& resp) {
    const json parsed = json::parse(resp.body, nullptr, false);
    if (!parsed.is_discarded() && parsed.is_object()) {
        if (parsed.contains("error")) {
            const auto& err = parsed["error"];
            if (err.is_object() && err.contains("message") && err["message"].is_string()) {
                const std::string msg = util::trim_ascii(err["message"].get<std::string>());
                if (!msg.empty()) return msg;
            } else if (err.is_string()) {
                const std::string msg = util::trim_ascii(err.get<std::string>());
                if (!msg.empty()) return msg;
            }
        }
        for (const char* k : {"message", "detail"}) {
            if (parsed.contains(k) && parsed[k].is_string()) {
                const std::string msg = util::trim_ascii(parsed[k].get<std::string>());
                if (!msg.empty()) return msg;
            }
        }
    }

    std::string snippet = collapse_whitespace(resp.body);
    if (snippet.size() > 240) {
        snippet.resize(240);
    }
    return snippet.empty() ? ("HTTP " + std::to_string(resp.status_code)) : snippet;
}

std::string strip_trailing_v1(const std::string& base_url) {
    std::string s = util::trim_ascii(base_url);
    while (!s.empty() && s.back() == '/') {
        s.pop_back();
    }
    const std::string lower = util::to_lower_ascii(s);
    if (lower.size() >= 3 && lower.compare(lower.size() - 3, 3, "/v1") == 0) {
        s.resize(s.size() - 3);
    }
    while (!s.empty() && s.back() == '/') {
        s.pop_back();
    }
    return s;
}

std::pair<std::optional<std::string>, std::unordered_set<std::string>>
fetch_lmstudio_v0_metadata(const std::string& base_url, double timeout_seconds) {
    std::optional<std::string> loaded_model;
    std::unordered_set<std::string> vlm_models;

    const std::string root = strip_trailing_v1(base_url);
    if (root.empty()) {
        return {loaded_model, vlm_models};
    }

    const HttpResponse resp = perform_http_request(
        "GET",
        root + "/api/v0/models",
        {{"Accept", "application/json"}},
        "",
        std::min(3.0, std::max(0.5, timeout_seconds)));

    if (resp.transport_error || resp.status_code != 200) {
        return {loaded_model, vlm_models};
    }

    const json payload = json::parse(resp.body, nullptr, false);
    if (payload.is_discarded() || !payload.is_object() ||
        !payload.contains("data") || !payload["data"].is_array()) {
        return {loaded_model, vlm_models};
    }

    for (const auto& entry : payload["data"]) {
        if (!entry.is_object()) continue;
        const std::string model_id = entry.contains("id") && entry["id"].is_string()
            ? util::trim_ascii(entry["id"].get<std::string>())
            : "";
        if (model_id.empty()) continue;

        const std::string state = entry.contains("state") && entry["state"].is_string()
            ? util::to_lower_ascii(util::trim_ascii(entry["state"].get<std::string>()))
            : "";
        const std::string model_type = entry.contains("type") && entry["type"].is_string()
            ? util::to_lower_ascii(util::trim_ascii(entry["type"].get<std::string>()))
            : "";

        if (model_type == "embeddings" || ComicTranslator::is_embedding_model(model_id)) {
            continue;
        }
        if (model_type == "vlm") {
            vlm_models.insert(model_id);
        }
        if (!loaded_model.has_value() && state == "loaded") {
            loaded_model = model_id;
        }
    }

    return {loaded_model, vlm_models};
}

std::vector<std::string> fetch_ollama_native_tags(
    const std::string& base_url,
    double timeout_seconds) {
    std::vector<std::string> names;
    const std::string root = strip_trailing_v1(base_url);
    if (root.empty()) return names;

    const HttpResponse resp = perform_http_request(
        "GET",
        root + "/api/tags",
        {{"Accept", "application/json"}},
        "",
        timeout_seconds);
    if (resp.transport_error || resp.status_code != 200) {
        return names;
    }

    const json payload = json::parse(resp.body, nullptr, false);
    if (payload.is_discarded() || !payload.is_object() ||
        !payload.contains("models") || !payload["models"].is_array()) {
        return names;
    }

    for (const auto& entry : payload["models"]) {
        if (!entry.is_object()) continue;
        std::string name;
        if (entry.contains("name") && entry["name"].is_string()) {
            name = util::trim_ascii(entry["name"].get<std::string>());
        } else if (entry.contains("model") && entry["model"].is_string()) {
            name = util::trim_ascii(entry["model"].get<std::string>());
        }
        if (!name.empty()) {
            names.push_back(std::move(name));
        }
    }
    return names;
}

// -----------------------------------------------------------------------------
// Model Tokenization & Fuzzy Scoring Helpers
// -----------------------------------------------------------------------------

std::vector<std::string> tokenize_model_name(const std::string& name) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char c : name) {
        if (std::isalnum(c)) {
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else if (!cur.empty()) {
            tokens.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) {
        tokens.push_back(std::move(cur));
    }
    return tokens;
}

std::string compact_alnum_lower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Vision Image Resizing & JPEG Encoding Helpers
// -----------------------------------------------------------------------------

void stbi_write_vec_cb(void* ctx, void* data, int size) {
    if (!ctx || !data || size <= 0) return;
    auto* vec = static_cast<std::vector<uint8_t>*>(ctx);
    const auto* bytes = static_cast<const uint8_t*>(data);
    vec->insert(vec->end(), bytes, bytes + size);
}

// Parse `data:<mime>;base64,<payload>` -> `{media_type, clean_b64}`
std::optional<std::pair<std::string, std::string>> parse_image_data_uri(const std::string& uri) {
    const std::string trimmed = util::trim_ascii(uri);
    if (!starts_with_icase(trimmed, "data:image/")) {
        return std::nullopt;
    }
    const size_t semi = trimmed.find(';');
    const size_t comma = trimmed.find(',');
    if (semi == std::string::npos || comma == std::string::npos || comma < semi) {
        return std::nullopt;
    }
    const std::string mime = trimmed.substr(5, semi - 5);
    const std::string meta = util::to_lower_ascii(trimmed.substr(semi + 1, comma - semi - 1));
    if (meta.find("base64") == std::string::npos) {
        return std::nullopt;
    }
    std::string b64;
    b64.reserve(trimmed.size() - comma - 1);
    for (size_t i = comma + 1; i < trimmed.size(); ++i) {
        if (!std::isspace(static_cast<unsigned char>(trimmed[i]))) {
            b64.push_back(trimmed[i]);
        }
    }
    if (b64.empty()) return std::nullopt;
    return std::make_pair(mime, std::move(b64));
}

// -----------------------------------------------------------------------------
// Pure C++ O(N) JSON Cleaning, Fence Stripping & Salvage Helpers
// -----------------------------------------------------------------------------

std::string remove_paired_tag_icase(
    const std::string& input,
    const std::string& open_tag,
    const std::string& close_tag) {
    std::string out;
    out.reserve(input.size());
    size_t pos = 0;
    while (pos < input.size()) {
        const size_t start = find_icase(input, open_tag, pos);
        if (start == std::string::npos) {
            out.append(input, pos, std::string::npos);
            break;
        }
        out.append(input, pos, start - pos);
        const size_t close_pos = find_icase(input, close_tag, start + open_tag.size());
        if (close_pos == std::string::npos) {
            // Unclosed tag: keep remainder intact for the unclosed-tag pass to inspect
            out.append(input, start, std::string::npos);
            break;
        }
        pos = close_pos + close_tag.size();
    }
    return out;
}

// Remove trailing commas immediately before `}` or `]` outside JSON string literals.
std::string remove_trailing_json_commas(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_str = false;
    bool escaped = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            out.push_back(c);
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
            out.push_back(c);
            continue;
        }
        if (c == ',') {
            size_t j = i + 1;
            while (j < s.size() && std::isspace(static_cast<unsigned char>(s[j]))) {
                ++j;
            }
            if (j < s.size() && (s[j] == '}' || s[j] == ']')) {
                continue;  // drop trailing comma
            }
        }
        out.push_back(c);
    }
    return out;
}

std::string strip_fences_and_noise(const std::string& think_stripped) {
    std::string text = util::trim_ascii(think_stripped);
    if (text.empty()) return {};

    // Extract markdown ```json ... ``` or ``` ... ``` code fence if present
    const size_t fence_start = text.find("```");
    if (fence_start != std::string::npos) {
        size_t body_start = fence_start + 3;
        // Skip optional language label (e.g. `json`) up to newline or whitespace
        while (body_start < text.size() &&
               (std::isalpha(static_cast<unsigned char>(text[body_start])) ||
                text[body_start] == ' ' || text[body_start] == '\t')) {
            ++body_start;
        }
        if (body_start < text.size() && text[body_start] == '\r') ++body_start;
        if (body_start < text.size() && text[body_start] == '\n') ++body_start;

        const size_t fence_end = text.find("```", body_start);
        if (fence_end != std::string::npos && fence_end > body_start) {
            const std::string fenced = util::trim_ascii(text.substr(body_start, fence_end - body_start));
            if (!fenced.empty()) {
                text = fenced;
            }
        }
    }

    const size_t first_brace = text.find('{');
    const size_t first_bracket = text.find('[');
    size_t start_idx = std::string::npos;
    if (first_brace != std::string::npos && first_bracket != std::string::npos) {
        start_idx = std::min(first_brace, first_bracket);
    } else if (first_brace != std::string::npos) {
        start_idx = first_brace;
    } else if (first_bracket != std::string::npos) {
        start_idx = first_bracket;
    }

    if (start_idx != std::string::npos) {
        const size_t last_brace = text.rfind('}');
        const size_t last_bracket = text.rfind(']');
        size_t end_idx = std::string::npos;
        if (last_brace != std::string::npos && last_bracket != std::string::npos) {
            end_idx = std::max(last_brace, last_bracket);
        } else if (last_brace != std::string::npos) {
            end_idx = last_brace;
        } else if (last_bracket != std::string::npos) {
            end_idx = last_bracket;
        }
        if (end_idx != std::string::npos && end_idx > start_idx) {
            text = text.substr(start_idx, end_idx - start_idx + 1);
        }
    }

    text = remove_trailing_json_commas(text);
    return util::trim_ascii(text);
}

void extract_mapping_from_parsed_json(
    const json& parsed,
    std::vector<std::pair<std::string, std::string>>& ordered_out) {
    auto add_pair = [&](const std::string& k, const std::string& v) {
        const std::string ck = util::trim_ascii(k);
        const std::string cv = util::trim_ascii(v);
        if (ck.empty()) return;
        for (auto& existing : ordered_out) {
            if (existing.first == ck) {
                existing.second = cv;
                return;
            }
        }
        ordered_out.emplace_back(ck, cv);
    };

    static const std::array<const char*, 4> kTextKeys = {
        "translated_text", "translation", "text", "target_text"
    };

    if (parsed.is_object()) {
        for (const char* list_key : {"dialogues", "translations", "blocks", "items", "data", "results"}) {
            if (parsed.contains(list_key) &&
                (parsed[list_key].is_array() || parsed[list_key].is_object())) {
                std::vector<std::pair<std::string, std::string>> sub;
                extract_mapping_from_parsed_json(parsed[list_key], sub);
                if (!sub.empty()) {
                    ordered_out = std::move(sub);
                    return;
                }
            }
        }

        if (parsed.contains("id")) {
            const std::string item_id = util::trim_ascii(json_scalar_to_string(parsed["id"]));
            for (const char* tkey : kTextKeys) {
                if (parsed.contains(tkey) && parsed[tkey].is_string() && !item_id.empty()) {
                    add_pair(item_id, parsed[tkey].get<std::string>());
                    return;
                }
            }
        }

        for (auto it = parsed.begin(); it != parsed.end(); ++it) {
            const std::string k = util::trim_ascii(it.key());
            if (k.empty()) continue;
            if (it.value().is_string()) {
                add_pair(k, it.value().get<std::string>());
            } else if (it.value().is_object()) {
                for (const char* tkey : kTextKeys) {
                    if (it.value().contains(tkey) && it.value()[tkey].is_string()) {
                        add_pair(k, it.value()[tkey].get<std::string>());
                        break;
                    }
                }
            }
        }
        return;
    }

    if (parsed.is_array()) {
        for (const auto& entry : parsed) {
            if (!entry.is_object()) continue;
            if (entry.contains("id") && !entry["id"].is_null()) {
                const std::string item_id = util::trim_ascii(json_scalar_to_string(entry["id"]));
                if (!item_id.empty()) {
                    for (const char* tkey : kTextKeys) {
                        if (entry.contains(tkey) && entry[tkey].is_string()) {
                            add_pair(item_id, entry[tkey].get<std::string>());
                            break;
                        }
                    }
                }
            } else if (entry.size() == 1) {
                const auto it = entry.begin();
                if (it.value().is_string()) {
                    add_pair(it.key(), it.value().get<std::string>());
                }
            }
        }
    }
}

// Parse a JSON string literal starting at `quote_pos` (where `s[quote_pos] == '"'`),
// advancing `end_pos` past the closing quote. Returns std::nullopt if malformed.
std::optional<std::string> read_json_string_literal(
    const std::string& s,
    size_t quote_pos,
    size_t& end_pos) {
    if (quote_pos >= s.size() || s[quote_pos] != '"') {
        return std::nullopt;
    }
    size_t i = quote_pos + 1;
    bool escaped = false;
    while (i < s.size()) {
        const char c = s[i];
        if (escaped) {
            escaped = false;
        } else if (c == '\\') {
            escaped = true;
        } else if (c == '"') {
            const std::string literal = s.substr(quote_pos, i - quote_pos + 1);
            end_pos = i + 1;
            const json parsed = json::parse(literal, nullptr, false);
            if (!parsed.is_discarded() && parsed.is_string()) {
                return util::trim_ascii(parsed.get<std::string>());
            }
            // Fallback manual unescape
            std::string raw = s.substr(quote_pos + 1, i - quote_pos - 1);
            std::string unesc;
            unesc.reserve(raw.size());
            for (size_t k = 0; k < raw.size(); ++k) {
                if (raw[k] == '\\' && k + 1 < raw.size()) {
                    const char nxt = raw[++k];
                    if (nxt == 'n' || nxt == 'r') unesc.push_back(' ');
                    else if (nxt == 't') unesc.push_back(' ');
                    else unesc.push_back(nxt);
                } else {
                    unesc.push_back(raw[k]);
                }
            }
            return util::trim_ascii(unesc);
        }
        ++i;
    }
    return std::nullopt;
}

size_t skip_ws(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
        ++pos;
    }
    return pos;
}

// Pure C++ salvage extractor for truncated/malformed LLM JSON output (zero regex backtracking).
std::vector<std::pair<std::string, std::string>> salvage_translations_from_text(
    const std::string& text,
    const std::vector<std::string>& expected_ids) {
    std::vector<std::pair<std::string, std::string>> salvaged;
    auto upsert = [&](const std::string& k, const std::string& v) {
        if (k.empty()) return;
        for (auto& p : salvaged) {
            if (p.first == k) {
                p.second = v;
                return;
            }
        }
        salvaged.emplace_back(k, v);
    };

    static const std::array<std::string, 4> kFieldNames = {
        "\"translated_text\"", "\"translation\"", "\"text\"", "\"target_text\""
    };

    // 1. Scan for `"id" : "<id>" ... "<translated_text|...>" : "<val>"`
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t id_key = text.find("\"id\"", pos);
        if (id_key == std::string::npos) break;
        size_t cur = skip_ws(text, id_key + 4);
        if (cur >= text.size() || text[cur] != ':') {
            pos = id_key + 4;
            continue;
        }
        cur = skip_ws(text, cur + 1);
        size_t after_id = cur;
        auto bid_opt = read_json_string_literal(text, cur, after_id);
        if (!bid_opt.has_value() || bid_opt->empty()) {
            pos = id_key + 4;
            continue;
        }

        // Find the next object boundary or next `"id"` key so we don't pair across entries
        const size_t next_id = text.find("\"id\"", after_id);
        const size_t search_end = (next_id == std::string::npos) ? text.size() : next_id;

        size_t best_field_pos = std::string::npos;
        size_t best_field_len = 0;
        for (const auto& fn : kFieldNames) {
            const size_t fp = text.find(fn, after_id);
            if (fp != std::string::npos && fp < search_end &&
                (best_field_pos == std::string::npos || fp < best_field_pos)) {
                best_field_pos = fp;
                best_field_len = fn.size();
            }
        }

        if (best_field_pos != std::string::npos) {
            size_t vc = skip_ws(text, best_field_pos + best_field_len);
            if (vc < search_end && text[vc] == ':') {
                vc = skip_ws(text, vc + 1);
                size_t after_val = vc;
                if (auto val_opt = read_json_string_literal(text, vc, after_val)) {
                    upsert(*bid_opt, *val_opt);
                    pos = after_val;
                    continue;
                }
            }
        }
        pos = after_id;
    }

    // 2. Scan for direct `"<expected_id>" : "<val>"`
    for (const auto& exp_id : expected_ids) {
        bool already = false;
        for (const auto& p : salvaged) {
            if (p.first == exp_id && !p.second.empty()) {
                already = true;
                break;
            }
        }
        if (already) continue;

        const std::string needle = "\"" + exp_id + "\"";
        size_t p = 0;
        while ((p = text.find(needle, p)) != std::string::npos) {
            size_t cur = skip_ws(text, p + needle.size());
            if (cur < text.size() && text[cur] == ':') {
                cur = skip_ws(text, cur + 1);
                size_t after_val = cur;
                if (auto val_opt = read_json_string_literal(text, cur, after_val)) {
                    upsert(exp_id, *val_opt);
                    break;
                }
            }
            p += needle.size();
        }
    }

    return salvaged;
}

bool is_ascii_word_char(unsigned char c) {
    return std::isalnum(c) || c == '_';
}

bool is_pure_ascii_alnum_term(const std::string& term) {
    if (term.empty()) return false;
    for (unsigned char c : term) {
        if (c >= 0x80) return false;
        if (!std::isalnum(c) && c != '_' && c != '-' && c != ' ') return false;
    }
    return true;
}

}  // namespace

// -----------------------------------------------------------------------------
// JSON Serializers
// -----------------------------------------------------------------------------

json TranslatedDialogueItem::to_json() const {
    return {
        {"id", id},
        {"source_text", source_text},
        {"translated_text", translated_text},
    };
}

struct SessionLlmTelemetry {
    std::mutex mutex;
    int64_t requests = 0;
    int64_t pages_translated = 0;
    int64_t prompt_tokens = 0;
    int64_t completion_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t total_ms = 0;
    std::chrono::steady_clock::time_point first_request_at{};
    bool has_first_request = false;
    std::string provider;
    std::string model;
};

SessionLlmTelemetry g_llm_telemetry;

LlmUsage parse_and_record_llm_usage(
    const json& payload,
    const std::string& provider,
    const std::string& model,
    int64_t elapsed_ms,
    size_t fallback_prompt_chars = 0,
    size_t fallback_completion_chars = 0) {
    LlmUsage u;
    u.elapsed_ms = std::max<int64_t>(0, elapsed_ms);
    if (payload.is_object()) {
        if (payload.contains("usage") && payload["usage"].is_object()) {
            const auto& usg = payload["usage"];
            if (usg.contains("prompt_tokens") && usg["prompt_tokens"].is_number()) {
                u.prompt_tokens = usg["prompt_tokens"].get<int64_t>();
            } else if (usg.contains("input_tokens") && usg["input_tokens"].is_number()) {
                u.prompt_tokens = usg["input_tokens"].get<int64_t>();
            }
            if (usg.contains("completion_tokens") && usg["completion_tokens"].is_number()) {
                u.completion_tokens = usg["completion_tokens"].get<int64_t>();
            } else if (usg.contains("output_tokens") && usg["output_tokens"].is_number()) {
                u.completion_tokens = usg["output_tokens"].get<int64_t>();
            }
            if (usg.contains("prompt_tokens_details") && usg["prompt_tokens_details"].is_object() &&
                usg["prompt_tokens_details"].contains("cached_tokens") &&
                usg["prompt_tokens_details"]["cached_tokens"].is_number()) {
                u.cached_tokens = usg["prompt_tokens_details"]["cached_tokens"].get<int64_t>();
            } else if (usg.contains("cached_tokens") && usg["cached_tokens"].is_number()) {
                u.cached_tokens = usg["cached_tokens"].get<int64_t>();
            } else if (usg.contains("cache_read_input_tokens") && usg["cache_read_input_tokens"].is_number()) {
                u.cached_tokens = usg["cache_read_input_tokens"].get<int64_t>();
            }
        }
        if (payload.contains("timings") && payload["timings"].is_object()) {
            const auto& tim = payload["timings"];
            if (u.prompt_tokens == 0 && tim.contains("prompt_n") && tim["prompt_n"].is_number()) {
                u.prompt_tokens = tim["prompt_n"].get<int64_t>();
            }
            if (u.completion_tokens == 0 && tim.contains("predicted_n") && tim["predicted_n"].is_number()) {
                u.completion_tokens = tim["predicted_n"].get<int64_t>();
            }
            if (u.cached_tokens == 0 && tim.contains("cache_n") && tim["cache_n"].is_number()) {
                u.cached_tokens = tim["cache_n"].get<int64_t>();
            }
        }
    }
    // Lightweight fallback estimate when a local server omits both `usage` and `timings`
    if (u.prompt_tokens == 0 && fallback_prompt_chars > 0) {
        u.prompt_tokens = std::max<int64_t>(1, static_cast<int64_t>(std::llround(static_cast<double>(fallback_prompt_chars) / 3.5)));
    }
    if (u.completion_tokens == 0 && fallback_completion_chars > 0) {
        u.completion_tokens = std::max<int64_t>(1, static_cast<int64_t>(std::llround(static_cast<double>(fallback_completion_chars) / 3.5)));
    }
    {
        std::lock_guard<std::mutex> lock(g_llm_telemetry.mutex);
        if (!g_llm_telemetry.has_first_request) {
            g_llm_telemetry.first_request_at = std::chrono::steady_clock::now();
            g_llm_telemetry.has_first_request = true;
        }
        g_llm_telemetry.requests += 1;
        g_llm_telemetry.prompt_tokens += std::max<int64_t>(0, u.prompt_tokens);
        g_llm_telemetry.completion_tokens += std::max<int64_t>(0, u.completion_tokens);
        g_llm_telemetry.cached_tokens += std::max<int64_t>(0, u.cached_tokens);
        g_llm_telemetry.total_ms += u.elapsed_ms;
        if (!provider.empty()) g_llm_telemetry.provider = provider;
        if (!model.empty()) g_llm_telemetry.model = model;
    }
    return u;
}

json LlmUsage::to_json() const {
    return {
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"cached_tokens", cached_tokens},
        {"elapsed_ms", elapsed_ms},
    };
}

json ComicTranslator::get_session_telemetry() {
    std::lock_guard<std::mutex> lock(g_llm_telemetry.mutex);
    const int64_t total_tokens = g_llm_telemetry.prompt_tokens + g_llm_telemetry.completion_tokens;
    const double cache_hit_pct = (g_llm_telemetry.prompt_tokens > 0)
        ? std::round((static_cast<double>(g_llm_telemetry.cached_tokens) /
                      static_cast<double>(g_llm_telemetry.prompt_tokens)) * 1000.0) / 10.0
        : 0.0;
    const int64_t pages_count = std::max(g_llm_telemetry.pages_translated, g_llm_telemetry.requests);
    double pages_per_min = 0.0;
    if (pages_count > 0) {
        double elapsed_sec = static_cast<double>(g_llm_telemetry.total_ms) / 1000.0;
        if (elapsed_sec < 0.05 && g_llm_telemetry.has_first_request) {
            const double wall_sec = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - g_llm_telemetry.first_request_at).count();
            elapsed_sec = std::max(elapsed_sec, wall_sec);
        }
        elapsed_sec = std::max(elapsed_sec, 0.001);
        pages_per_min = std::round((static_cast<double>(pages_count) / (elapsed_sec / 60.0)) * 100.0) / 100.0;
    }
    return {
        {"requests", g_llm_telemetry.requests},
        {"pages_translated", g_llm_telemetry.pages_translated},
        {"prompt_tokens", g_llm_telemetry.prompt_tokens},
        {"completion_tokens", g_llm_telemetry.completion_tokens},
        {"total_tokens", total_tokens},
        {"cached_tokens", g_llm_telemetry.cached_tokens},
        {"cache_hit_pct", cache_hit_pct},
        {"kv_cache_hit_pct", cache_hit_pct},
        {"pages_per_min", pages_per_min},
        {"throughput_pages_per_min", pages_per_min},
        {"total_ms", g_llm_telemetry.total_ms},
        {"provider", g_llm_telemetry.provider},
        {"model", g_llm_telemetry.model},
    };
}

void ComicTranslator::reset_session_telemetry() {
    std::lock_guard<std::mutex> lock(g_llm_telemetry.mutex);
    g_llm_telemetry.requests = 0;
    g_llm_telemetry.pages_translated = 0;
    g_llm_telemetry.prompt_tokens = 0;
    g_llm_telemetry.completion_tokens = 0;
    g_llm_telemetry.cached_tokens = 0;
    g_llm_telemetry.total_ms = 0;
    g_llm_telemetry.has_first_request = false;
    g_llm_telemetry.provider.clear();
    g_llm_telemetry.model.clear();
}

json PageTranslationResult::to_json() const {
    json diag_arr = json::array();
    for (const auto& d : dialogues) {
        diag_arr.push_back(d.to_json());
    }
    return {
        {"status", status},
        {"provider", provider},
        {"model", model},
        {"source_language", source_language},
        {"target_language", target_language},
        {"vision_used", vision_used},
        {"echo_retried", echo_retried},
        {"history_compacted", history_compacted},
        {"refusal_detected", refusal_detected},
        {"reasoning_effort", reasoning_effort},
        {"leaked_block_ids", leaked_block_ids},
        {"anomaly_block_ids", anomaly_block_ids},
        {"usage", usage.to_json()},
        {"translations", translations},
        {"dialogues", std::move(diag_arr)},
    };
}

json ProviderTestResult::to_json() const {
    json out = {
        {"ok", ok},
        {"connected", connected},
        {"provider", provider},
        {"provider_name", provider_name},
        {"endpoint", endpoint},
        {"active_model", active_model.has_value() ? json(*active_model) : json(nullptr)},
        {"resolved_model_id", resolved_model_id.has_value() ? json(*resolved_model_id) : json(nullptr)},
        {"preferred_model", preferred_model},
        {"models", models},
        {"available_models", models},
        {"vision_models", vision_models},
        {"model_count", models.size()},
        {"latency_ms", latency_ms},
        {"message", message},
    };
    if (error.has_value() && !error->empty()) {
        out["error"] = *error;
    }
    return out;
}

json LmStudioStatusResult::to_json() const {
    json out = {
        {"connected", connected},
        {"endpoint", endpoint},
        {"active_model", active_model.has_value() ? json(*active_model) : json(nullptr)},
        {"resolved_model_id", resolved_model_id.has_value() ? json(*resolved_model_id) : json(nullptr)},
        {"preferred_model", preferred_model},
        {"available_models", available_models},
    };
    if (error.has_value() && !error->empty()) {
        out["error"] = *error;
    }
    return out;
}

// -----------------------------------------------------------------------------
// TranslatorConfig Builders
// -----------------------------------------------------------------------------

TranslatorConfig TranslatorConfig::from_settings(const json& settings) {
    TranslatorConfig cfg;
    if (!settings.is_object()) {
        return cfg;
    }

    if (settings.contains("active_provider") && settings["active_provider"].is_string() &&
        !util::trim_ascii(settings["active_provider"].get<std::string>()).empty()) {
        cfg.provider = ComicTranslator::normalize_provider_id(settings["active_provider"].get<std::string>());
    } else if (settings.contains("provider") && settings["provider"].is_string()) {
        cfg.provider = ComicTranslator::normalize_provider_id(settings["provider"].get<std::string>());
    }
    const auto& spec = ComicTranslator::get_provider_spec(cfg.provider);

    const json* active_profile = nullptr;
    if (settings.contains("providers") && settings["providers"].is_object() &&
        settings["providers"].contains(cfg.provider) && settings["providers"][cfg.provider].is_object()) {
        active_profile = &settings["providers"][cfg.provider];
    }

    std::string raw_base_url;
    if (settings.contains("base_url") && settings["base_url"].is_string() &&
        !util::trim_ascii(settings["base_url"].get<std::string>()).empty()) {
        raw_base_url = settings["base_url"].get<std::string>();
    } else if (active_profile && active_profile->contains("base_url") && (*active_profile)["base_url"].is_string()) {
        raw_base_url = (*active_profile)["base_url"].get<std::string>();
    }
    cfg.base_url = ComicTranslator::normalize_provider_base_url(cfg.provider, raw_base_url);

    std::string raw_api_key;
    if (settings.contains("api_key") && settings["api_key"].is_string() &&
        !util::trim_ascii(settings["api_key"].get<std::string>()).empty()) {
        raw_api_key = settings["api_key"].get<std::string>();
    } else if (active_profile && active_profile->contains("api_key") && (*active_profile)["api_key"].is_string()) {
        raw_api_key = (*active_profile)["api_key"].get<std::string>();
    }
    cfg.api_key = ComicTranslator::resolve_provider_api_key(cfg.provider, raw_api_key);

    if (settings.contains("model") && settings["model"].is_string() &&
        !util::trim_ascii(settings["model"].get<std::string>()).empty()) {
        cfg.preferred_model = util::trim_ascii(settings["model"].get<std::string>());
    } else if (active_profile && active_profile->contains("model") && (*active_profile)["model"].is_string()) {
        cfg.preferred_model = util::trim_ascii((*active_profile)["model"].get<std::string>());
    }
    if (cfg.preferred_model.empty()) {
        cfg.preferred_model = spec.default_model;
    }

    // Optional environment overrides when using LM Studio
    if (cfg.provider == "lmstudio") {
        if (auto env_url = util::get_env_utf8(L"LMSTUDIO_BASE_URL"); env_url.has_value() && !env_url->empty()) {
            cfg.base_url = ComicTranslator::normalize_provider_base_url("lmstudio", *env_url);
        }
        if (auto env_model = util::get_env_utf8(L"LMSTUDIO_MODEL"); env_model.has_value() && !env_model->empty()) {
            cfg.preferred_model = util::trim_ascii(*env_model);
        }
    }

    if (settings.contains("temperature")) {
        if (auto v = parse_optional_double(settings["temperature"])) {
            cfg.temperature = clamp_d(*v, 0.0, 2.0);
        }
    }
    if (settings.contains("top_p")) {
        if (settings["top_p"].is_null()) {
            cfg.top_p = std::nullopt;
        } else if (auto v = parse_optional_double(settings["top_p"])) {
            cfg.top_p = clamp_d(*v, 0.0, 1.0);
        }
    }
    if (settings.contains("top_k")) {
        if (settings["top_k"].is_null()) {
            cfg.top_k = std::nullopt;
        } else if (auto v = parse_optional_int(settings["top_k"])) {
            cfg.top_k = clamp_i(*v, 0, 500);
        }
    }
    if (settings.contains("max_tokens")) {
        if (auto v = parse_optional_int(settings["max_tokens"])) {
            cfg.max_tokens = clamp_i(*v, 64, 32768);
        }
    }
    if (settings.contains("frequency_penalty")) {
        if (settings["frequency_penalty"].is_null()) {
            cfg.frequency_penalty = std::nullopt;
        } else if (auto v = parse_optional_double(settings["frequency_penalty"])) {
            cfg.frequency_penalty = clamp_d(*v, -2.0, 2.0);
        }
    }
    if (settings.contains("reasoning_effort") && settings["reasoning_effort"].is_string()) {
        cfg.reasoning_effort = ComicTranslator::normalize_reasoning_effort(
            settings["reasoning_effort"].get<std::string>());
    }
    if (settings.contains("translation_tone") && settings["translation_tone"].is_string()) {
        cfg.translation_tone = ComicTranslator::normalize_translation_tone(
            settings["translation_tone"].get<std::string>());
    }
    if (settings.contains("honorifics_policy") && settings["honorifics_policy"].is_string()) {
        cfg.honorifics_policy = ComicTranslator::normalize_honorifics_policy(
            settings["honorifics_policy"].get<std::string>());
    }
    if (settings.contains("strip_thinking")) {
        if (auto v = parse_optional_bool(settings["strip_thinking"])) {
            cfg.strip_thinking = *v;
        }
    }
    if (settings.contains("hide_thinking")) {
        if (auto v = parse_optional_bool(settings["hide_thinking"])) {
            cfg.strip_thinking = *v;
        }
    }
    // Default `use_vision` to false unless explicitly toggled on (avoids slow per-page vision encoding)
    cfg.use_vision = false;
    if (settings.contains("use_vision")) {
        if (auto v = parse_optional_bool(settings["use_vision"])) {
            cfg.use_vision = *v;
        }
    }
    if (settings.contains("vision_max_side")) {
        if (auto v = parse_optional_int(settings["vision_max_side"])) {
            cfg.vision_max_side = clamp_i(*v, 256, 2048);
        }
    }
    if (settings.contains("custom_instructions") && settings["custom_instructions"].is_string()) {
        cfg.custom_instructions = util::trim_ascii(settings["custom_instructions"].get<std::string>());
    }
    if (settings.contains("glossary")) {
        cfg.glossary = ComicTranslator::parse_glossary(settings["glossary"]);
    }
    if (settings.contains("timeout")) {
        if (auto v = parse_optional_double(settings["timeout"])) {
            cfg.timeout_seconds = clamp_d(*v, 5.0, 300.0);
        }
    }
    return cfg;
}

TranslatorConfig TranslatorConfig::from_settings_with_overrides(
    const json& settings,
    const json& overrides) {
    TranslatorConfig cfg = from_settings(settings);
    if (!overrides.is_object() || overrides.empty()) {
        return cfg;
    }

    const std::string base_provider = cfg.provider;
    std::string target_provider = base_provider;
    if (overrides.contains("provider") && overrides["provider"].is_string() &&
        !util::trim_ascii(overrides["provider"].get<std::string>()).empty()) {
        target_provider = ComicTranslator::normalize_provider_id(
            overrides["provider"].get<std::string>());
    }

    const bool switching_provider = (target_provider != base_provider);
    const auto& preset = ComicTranslator::get_provider_spec(target_provider);

    const json* saved_profile = nullptr;
    if (settings.is_object() && settings.contains("providers") && settings["providers"].is_object() &&
        settings["providers"].contains(target_provider) &&
        settings["providers"][target_provider].is_object()) {
        saved_profile = &settings["providers"][target_provider];
    }

    cfg.provider = target_provider;

    if (overrides.contains("base_url") && overrides["base_url"].is_string() &&
        !util::trim_ascii(overrides["base_url"].get<std::string>()).empty()) {
        cfg.base_url = ComicTranslator::normalize_provider_base_url(
            target_provider, overrides["base_url"].get<std::string>());
    } else if (switching_provider) {
        const std::string prof_url =
            (saved_profile && saved_profile->contains("base_url") && (*saved_profile)["base_url"].is_string())
            ? (*saved_profile)["base_url"].get<std::string>()
            : preset.default_base_url;
        cfg.base_url = ComicTranslator::normalize_provider_base_url(target_provider, prof_url);
    }

    if (overrides.contains("api_key") && overrides["api_key"].is_string() &&
        !util::trim_ascii(overrides["api_key"].get<std::string>()).empty()) {
        cfg.api_key = util::trim_ascii(overrides["api_key"].get<std::string>());
    } else if (switching_provider) {
        const std::string prof_key =
            (saved_profile && saved_profile->contains("api_key") && (*saved_profile)["api_key"].is_string())
            ? (*saved_profile)["api_key"].get<std::string>()
            : preset.default_api_key;
        cfg.api_key = ComicTranslator::resolve_provider_api_key(target_provider, prof_key);
    }

    if (overrides.contains("model") && overrides["model"].is_string() &&
        !util::trim_ascii(overrides["model"].get<std::string>()).empty()) {
        cfg.preferred_model = util::trim_ascii(overrides["model"].get<std::string>());
    } else if (switching_provider) {
        const std::string prof_model =
            (saved_profile && saved_profile->contains("model") && (*saved_profile)["model"].is_string())
            ? util::trim_ascii((*saved_profile)["model"].get<std::string>())
            : "";
        cfg.preferred_model = prof_model.empty() ? preset.default_model : prof_model;
    }

    if (overrides.contains("temperature") && !overrides["temperature"].is_null()) {
        if (auto v = parse_optional_double(overrides["temperature"])) {
            cfg.temperature = clamp_d(*v, 0.0, 2.0);
        }
    }
    if (overrides.contains("top_p")) {
        if (overrides["top_p"].is_null()) {
            // Preserve base when null in partial override unless explicitly cleared
        } else if (auto v = parse_optional_double(overrides["top_p"])) {
            cfg.top_p = clamp_d(*v, 0.0, 1.0);
        }
    }
    if (overrides.contains("top_k")) {
        if (!overrides["top_k"].is_null()) {
            if (auto v = parse_optional_int(overrides["top_k"])) {
                cfg.top_k = clamp_i(*v, 0, 500);
            }
        }
    }
    if (overrides.contains("max_tokens") && !overrides["max_tokens"].is_null()) {
        if (auto v = parse_optional_int(overrides["max_tokens"])) {
            cfg.max_tokens = clamp_i(*v, 64, 32768);
        }
    }
    if (overrides.contains("frequency_penalty") && !overrides["frequency_penalty"].is_null()) {
        if (auto v = parse_optional_double(overrides["frequency_penalty"])) {
            cfg.frequency_penalty = clamp_d(*v, -2.0, 2.0);
        }
    }
    if (overrides.contains("reasoning_effort") && overrides["reasoning_effort"].is_string() &&
        !util::trim_ascii(overrides["reasoning_effort"].get<std::string>()).empty()) {
        cfg.reasoning_effort = ComicTranslator::normalize_reasoning_effort(
            overrides["reasoning_effort"].get<std::string>());
    }
    if (overrides.contains("translation_tone") && overrides["translation_tone"].is_string() &&
        !util::trim_ascii(overrides["translation_tone"].get<std::string>()).empty()) {
        cfg.translation_tone = ComicTranslator::normalize_translation_tone(
            overrides["translation_tone"].get<std::string>());
    }
    if (overrides.contains("honorifics_policy") && overrides["honorifics_policy"].is_string() &&
        !util::trim_ascii(overrides["honorifics_policy"].get<std::string>()).empty()) {
        cfg.honorifics_policy = ComicTranslator::normalize_honorifics_policy(
            overrides["honorifics_policy"].get<std::string>());
    }
    if (overrides.contains("strip_thinking") && !overrides["strip_thinking"].is_null()) {
        if (auto v = parse_optional_bool(overrides["strip_thinking"])) {
            cfg.strip_thinking = *v;
        }
    }
    if (overrides.contains("hide_thinking") && !overrides["hide_thinking"].is_null()) {
        if (auto v = parse_optional_bool(overrides["hide_thinking"])) {
            cfg.strip_thinking = *v;
        }
    }
    if (overrides.contains("use_vision") && !overrides["use_vision"].is_null()) {
        if (auto v = parse_optional_bool(overrides["use_vision"])) {
            cfg.use_vision = *v;
        }
    }
    if (overrides.contains("vision_max_side") && !overrides["vision_max_side"].is_null()) {
        if (auto v = parse_optional_int(overrides["vision_max_side"])) {
            cfg.vision_max_side = clamp_i(*v, 256, 2048);
        }
    }
    if (overrides.contains("custom_instructions") && overrides["custom_instructions"].is_string()) {
        cfg.custom_instructions = util::trim_ascii(overrides["custom_instructions"].get<std::string>());
    }
    if (overrides.contains("glossary") && !overrides["glossary"].is_null()) {
        const auto extra = ComicTranslator::parse_glossary(overrides["glossary"]);
        for (const auto& [k, v] : extra) {
            cfg.glossary[k] = v;
        }
    }
    if (overrides.contains("timeout") && !overrides["timeout"].is_null()) {
        if (auto v = parse_optional_double(overrides["timeout"])) {
            cfg.timeout_seconds = clamp_d(*v, 5.0, 300.0);
        }
    }
    return cfg;
}

// -----------------------------------------------------------------------------
// ComicTranslator Static Normalization & Helpers
// -----------------------------------------------------------------------------

std::string ComicTranslator::normalize_provider_id(const std::string& raw) {
    const std::string cleaned = util::to_lower_ascii(util::trim_ascii(raw));
    if (cleaned.empty()) {
        return "none";
    }
    static const std::unordered_map<std::string, std::string> kAliases = {
        {"none", "none"},
        {"manual", "none"},
        {"disabled", "none"},
        {"off", "none"},
        {"no-llm", "none"},
        {"no_llm", "none"},
        {"lmstudio", "lmstudio"},
        {"lm-studio", "lmstudio"},
        {"lm_studio", "lmstudio"},
        {"lm studio", "lmstudio"},
        {"ollama", "ollama"},
        {"openai", "openai"},
        {"gpt", "openai"},
        {"gemini", "gemini"},
        {"google", "gemini"},
        {"google-gemini", "gemini"},
        {"google_gemini", "gemini"},
        {"anthropic", "anthropic"},
        {"claude", "anthropic"},
        {"deepseek", "deepseek"},
        {"deep-seek", "deepseek"},
        {"openrouter", "openrouter"},
        {"open-router", "openrouter"},
        {"open_router", "openrouter"},
        {"custom", "custom"},
        {"openai-compatible", "custom"},
        {"openai_compatible", "custom"},
    };
    const auto it = kAliases.find(cleaned);
    if (it == kAliases.end()) {
        throw std::invalid_argument(
            "Unsupported provider '" + raw +
            "'. Must be one of: lmstudio, ollama, openai, gemini, anthropic, deepseek, openrouter, custom.");
    }
    return it->second;
}

const ProviderSpec& ComicTranslator::get_provider_spec(const std::string& provider_id) {
    const std::string norm = normalize_provider_id(provider_id);
    for (const auto& spec : all_provider_specs()) {
        if (spec.id == norm) {
            return spec;
        }
    }
    return all_provider_specs().front();
}

std::string ComicTranslator::normalize_provider_base_url(
    const std::string& provider_id,
    const std::string& raw_base_url) {
    const std::string norm = normalize_provider_id(provider_id);
    const auto& spec = get_provider_spec(norm);
    std::string cleaned = util::trim_ascii(raw_base_url);
    while (!cleaned.empty() && cleaned.back() == '/') {
        cleaned.pop_back();
    }
    if (cleaned.empty()) {
        std::string fallback = spec.default_base_url;
        while (!fallback.empty() && fallback.back() == '/') {
            fallback.pop_back();
        }
        return fallback;
    }

    if (norm == "lmstudio" || norm == "ollama") {
        const std::string lower = util::to_lower_ascii(cleaned);
        const bool has_v1 = lower.size() >= 3 && lower.compare(lower.size() - 3, 3, "/v1") == 0;
        if (!has_v1 && lower.find("/v1/") == std::string::npos &&
            lower.find("/api/") == std::string::npos) {
            cleaned += "/v1";
        }
    }
    return cleaned;
}

std::string ComicTranslator::resolve_provider_api_key(
    const std::string& provider_id,
    const std::string& raw_api_key) {
    const std::string decrypted = dpapi_decrypt_in_memory(util::trim_ascii(raw_api_key));
    const std::string cleaned = util::trim_ascii(decrypted);
    if (!cleaned.empty()) return cleaned;
    return get_provider_spec(provider_id).default_api_key;
}

std::string ComicTranslator::normalize_source_language(const std::string& raw) {
    const std::string cleaned = util::to_lower_ascii(util::trim_ascii(raw));
    if (cleaned.empty() || cleaned == "ja" || cleaned == "jp" || cleaned == "jpn" || cleaned == "japanese") {
        return "ja";
    }
    if (cleaned == "ko" || cleaned == "kr" || cleaned == "kor" || cleaned == "korean") {
        return "ko";
    }
    if (cleaned == "zh" || cleaned == "cn" || cleaned == "zho" || cleaned == "chi" ||
        cleaned == "zh-cn" || cleaned == "zh-tw" || cleaned == "chinese") {
        return "zh";
    }
    throw std::invalid_argument(
        "Unsupported source_lang '" + raw + "'. Must be 'ja', 'ko', or 'zh'.");
}

std::string ComicTranslator::normalize_target_language(const std::string& raw) {
    const std::string cleaned = util::to_lower_ascii(util::trim_ascii(raw));
    for (const auto& spec : all_target_languages()) {
        for (const auto& alias : spec.aliases) {
            if (cleaned == alias) {
                return spec.code;
            }
        }
    }
    throw std::invalid_argument(
        "Unsupported target_lang '" + raw +
        "'. Supported codes: id, en, ja, ko, zh-CN, zh-TW, es, fr, de, pt, ru, vi, th, ms, ar, it.");
}

const TargetLanguageSpec& ComicTranslator::get_target_language_spec(const std::string& code) {
    const std::string norm = normalize_target_language(code);
    for (const auto& spec : all_target_languages()) {
        if (spec.code == norm) {
            return spec;
        }
    }
    return all_target_languages().front();
}

std::string ComicTranslator::normalize_reasoning_effort(const std::string& raw) {
    const std::string cleaned = util::to_lower_ascii(util::trim_ascii(raw));
    if (cleaned.empty() || cleaned == "off" || cleaned == "none" ||
        cleaned == "disabled" || cleaned == "false" || cleaned == "0") {
        return "off";
    }
    if (cleaned == "low" || cleaned == "minimal") return "low";
    if (cleaned == "medium" || cleaned == "med" || cleaned == "default") return "medium";
    if (cleaned == "high" || cleaned == "max" || cleaned == "xhigh") return "high";
    throw std::invalid_argument(
        "Unsupported reasoning_effort '" + raw + "'. Must be one of: off, low, medium, high.");
}

std::string ComicTranslator::normalize_translation_tone(const std::string& raw) {
    const std::string cleaned = util::to_lower_ascii(util::trim_ascii(raw));
    if (cleaned.empty() || cleaned == "standard" || cleaned == "default" || cleaned == "normal") {
        return "standard";
    }
    if (cleaned == "casual" || cleaned == "slang" || cleaned == "colloquial" || cleaned == "informal") {
        return "casual";
    }
    if (cleaned == "adult" || cleaned == "adult_doujinshi" || cleaned == "adult-doujinshi" ||
        cleaned == "doujinshi" || cleaned == "nsfw" || cleaned == "uncensored" ||
        cleaned == "erotic" || cleaned == "hentai" || cleaned == "18+" || cleaned == "r18") {
        return "adult";
    }
    if (cleaned == "formal" || cleaned == "historical" || cleaned == "archaic" || cleaned == "polite") {
        return "formal";
    }
    if (cleaned == "shonen" || cleaned == "shounen" || cleaned == "action" || cleaned == "battle") {
        return "shonen";
    }
    if (cleaned == "romcom" || cleaned == "romance" || cleaned == "comedy" || cleaned == "slice_of_life") {
        return "romcom";
    }
    return "standard";
}

std::string ComicTranslator::normalize_honorifics_policy(const std::string& raw) {
    const std::string cleaned = util::to_lower_ascii(util::trim_ascii(raw));
    if (cleaned == "localize" || cleaned == "adapt" || cleaned == "translate") {
        return "localize";
    }
    if (cleaned == "drop" || cleaned == "strip" || cleaned == "remove" || cleaned == "none") {
        return "drop";
    }
    return "keep";
}

std::string ComicTranslator::sanitize_project_id(const std::string& raw) {
    const std::string trimmed = util::trim_ascii(raw);
    std::string out;
    out.reserve(std::min<size_t>(trimmed.size(), 64));
    for (unsigned char c : trimmed) {
        if (std::isalnum(c) || c == '_' || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
        if (out.size() >= 64) break;
    }
    return out;
}

std::filesystem::path ComicTranslator::conversation_file_path(const std::string& project_id) {
    const std::string sanitized = sanitize_project_id(project_id);
    if (sanitized.empty() || sanitized == "default") {
        return {};
    }
    return util::get_portable_root_dir() / L"projects_cache" /
           util::utf8_to_wide(sanitized) / L"conversation.json";
}

std::map<std::string, std::string> ComicTranslator::parse_glossary(const json& raw) {
    std::map<std::string, std::string> parsed;
    if (raw.is_null()) return parsed;

    if (raw.is_object()) {
        for (auto it = raw.begin(); it != raw.end(); ++it) {
            const std::string src = util::trim_ascii(it.key());
            const std::string tgt = it.value().is_null()
                ? ""
                : util::trim_ascii(json_scalar_to_string(it.value()));
            if (!src.empty() && !tgt.empty()) {
                parsed[src] = tgt;
            }
        }
        return parsed;
    }

    if (raw.is_string()) {
        const std::string text = util::trim_ascii(raw.get<std::string>());
        if (text.empty()) return parsed;
        if (text.front() == '{' || text.front() == '[') {
            const json nested = json::parse(text, nullptr, false);
            if (!nested.is_discarded()) {
                return parse_glossary(nested);
            }
        }
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) {
            const std::string trimmed = util::trim_ascii(line);
            if (trimmed.empty() || trimmed[0] == '#' ||
                (trimmed.size() >= 2 && trimmed[0] == '/' && trimmed[1] == '/')) {
                continue;
            }
            static const std::array<std::string, 5> kSeps = {"->", "=>", "→", "=", ":"};
            for (const auto& sep : kSeps) {
                const size_t pos = trimmed.find(sep);
                if (pos != std::string::npos) {
                    const std::string lhs = util::trim_ascii(trimmed.substr(0, pos));
                    const std::string rhs = util::trim_ascii(trimmed.substr(pos + sep.size()));
                    if (!lhs.empty() && !rhs.empty()) {
                        parsed[lhs] = rhs;
                    }
                    break;
                }
            }
        }
        return parsed;
    }

    if (raw.is_array()) {
        for (const auto& entry : raw) {
            if (entry.is_object()) {
                std::string src;
                std::string tgt;
                if (entry.contains("source") && !entry["source"].is_null()) {
                    src = util::trim_ascii(json_scalar_to_string(entry["source"]));
                } else if (entry.contains("src") && !entry["src"].is_null()) {
                    src = util::trim_ascii(json_scalar_to_string(entry["src"]));
                }
                if (entry.contains("target") && !entry["target"].is_null()) {
                    tgt = util::trim_ascii(json_scalar_to_string(entry["target"]));
                } else if (entry.contains("tgt") && !entry["tgt"].is_null()) {
                    tgt = util::trim_ascii(json_scalar_to_string(entry["tgt"]));
                }
                if (!src.empty() && !tgt.empty()) {
                    parsed[src] = tgt;
                }
            } else if (entry.is_string()) {
                const auto sub = parse_glossary(entry);
                for (const auto& [k, v] : sub) {
                    parsed[k] = v;
                }
            }
        }
    }
    return parsed;
}

bool ComicTranslator::is_embedding_model(const std::string& model_id) {
    const std::string lower = util::to_lower_ascii(model_id);
    if (lower.find("embed") != std::string::npos || lower.rfind("text-embedding", 0) == 0) {
        return true;
    }
    static const std::array<const char*, 8> kNonChat = {
        "whisper", "tts-", "dall-e", "text-moderation",
        "omni-moderation", "babbage-002", "davinci-002", "rerank",
    };
    for (const char* marker : kNonChat) {
        if (lower.find(marker) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool ComicTranslator::is_likely_vision_model(
    const std::string& model_id,
    const std::string& provider_id) {
    const std::string lower = util::to_lower_ascii(model_id);
    if (provider_id == "anthropic" &&
        (lower.find("claude-3") != std::string::npos ||
         lower.find("claude-4") != std::string::npos ||
         lower.find("claude-sonnet") != std::string::npos ||
         lower.find("claude-opus") != std::string::npos ||
         lower.find("claude-haiku") != std::string::npos)) {
        return true;
    }
    if (provider_id == "gemini" &&
        lower.find("gemini") != std::string::npos &&
        lower.find("embed") == std::string::npos) {
        return true;
    }
    static const std::array<const char*, 31> kMarkers = {
        "vision", "vl", "vlm",
        "gemma-3", "gemma3", "gemma-4", "gemma4",
        "qwen2.5-vl", "qwen2-vl", "qwen3.5", "qwen3-vl",
        "pixtral", "ministral-3", "llava", "minicpm-v", "internvl",
        "gpt-4o", "gpt-4.1", "gpt-4-turbo", "gpt-5",
        "o1", "o3", "o4",
        "claude-3", "claude-4", "claude-sonnet", "claude-opus",
        "gemini-1.5", "gemini-2", "gemini-3", "kimi-vl",
    };
    for (const char* marker : kMarkers) {
        if (lower.find(marker) != std::string::npos) {
            return true;
        }
    }
    return false;
}

double ComicTranslator::score_model_match(
    const std::string& preferred_name,
    const std::string& candidate_id) {
    const std::string pref_lower = util::to_lower_ascii(util::trim_ascii(preferred_name));
    const std::string cand_lower = util::to_lower_ascii(util::trim_ascii(candidate_id));
    if (pref_lower.empty() || cand_lower.empty()) return 0.0;
    if (pref_lower == cand_lower) return 1.0;

    const std::string pref_compact = compact_alnum_lower(pref_lower);
    const std::string cand_compact = compact_alnum_lower(cand_lower);
    if (!pref_compact.empty() && !cand_compact.empty() && pref_compact == cand_compact) {
        return 0.99;
    }

    const auto pref_tokens = tokenize_model_name(pref_lower);
    const auto cand_tokens = tokenize_model_name(cand_lower);
    if (pref_tokens.empty() || cand_tokens.empty()) return 0.0;

    static const std::unordered_set<std::string> kQuantTokens = {
        "q2", "q3", "q4", "q5", "q6", "q8",
        "k", "p", "m", "s", "l", "xs", "xxs",
        "0", "1", "fp16", "bf16", "fp32", "gguf", "imat", "iq4", "iq3",
    };

    std::unordered_set<std::string> pref_core;
    for (const auto& t : pref_tokens) {
        if (!kQuantTokens.count(t)) pref_core.insert(t);
    }
    if (pref_core.empty()) {
        pref_core.insert(pref_tokens.begin(), pref_tokens.end());
    }

    std::unordered_set<std::string> cand_core;
    for (const auto& t : cand_tokens) {
        if (!kQuantTokens.count(t)) cand_core.insert(t);
    }
    if (cand_core.empty()) {
        cand_core.insert(cand_tokens.begin(), cand_tokens.end());
    }

    size_t common = 0;
    for (const auto& t : pref_core) {
        if (cand_core.count(t)) ++common;
    }
    if (common == 0) return 0.0;

    const size_t union_sz = pref_core.size() + cand_core.size() - common;
    const double core_jaccard = static_cast<double>(common) / static_cast<double>(std::max<size_t>(1, union_sz));
    const double cand_cov = static_cast<double>(common) / static_cast<double>(std::max<size_t>(1, cand_core.size()));
    const double pref_cov = static_cast<double>(common) / static_cast<double>(std::max<size_t>(1, pref_core.size()));

    double score = (core_jaccard * 0.5) + (cand_cov * 0.3) + (pref_cov * 0.2);
    if (!cand_compact.empty() &&
        (pref_compact.find(cand_compact) != std::string::npos ||
         cand_compact.find(pref_compact) != std::string::npos)) {
        score = std::min(0.98, score + 0.1);
    }
    return score;
}

std::optional<std::string> ComicTranslator::format_display_model_name(
    const std::string& provider_id,
    const std::optional<std::string>& resolved_model_id,
    const std::string& preferred_model) {
    (void)provider_id;
    (void)preferred_model;
    return resolved_model_id;
}

// -----------------------------------------------------------------------------
// Provider Discovery, Connection Test & LM Studio Status
// -----------------------------------------------------------------------------

std::vector<std::string> ComicTranslator::list_provider_models(
    const std::string& provider,
    const std::string& base_url,
    const std::string& api_key,
    double timeout_seconds,
    bool include_embeddings) {
    const std::string prov_id = normalize_provider_id(provider);
    if (prov_id == "none") {
        return {};
    }
    const auto& spec = get_provider_spec(prov_id);
    const std::string resolved_url = normalize_provider_base_url(prov_id, base_url);
    const std::string resolved_key = resolve_provider_api_key(prov_id, api_key);

    if (spec.requires_base_url && resolved_url.empty()) {
        throw ProviderConnectionError("Base URL is required for " + spec.name + ".");
    }
    if (spec.requires_api_key && resolved_key.empty()) {
        throw ProviderConnectionError(
            "API key is required for " + spec.name +
            ". Provide an API key to test or use this provider.");
    }

    const std::string models_url = resolved_url + "/models";
    std::vector<std::pair<std::string, std::string>> headers = {
        {"Accept", "application/json"},
    };
    for (const auto& kv : spec.extra_headers) {
        headers.push_back(kv);
    }
    if (spec.protocol == "anthropic") {
        headers.emplace_back("x-api-key", resolved_key);
        headers.emplace_back("anthropic-version", kDefaultAnthropicVersion);
    } else if (!resolved_key.empty()) {
        headers.emplace_back("Authorization", "Bearer " + resolved_key);
    }

    HttpResponse resp = perform_http_request("GET", models_url, headers, "", timeout_seconds);

    // Gemini native fallback: if OpenAI-compat `/v1beta/openai/models` fails (or user supplied native `/v1beta`),
    // query `GET https://generativelanguage.googleapis.com/v1beta/models` using `x-goog-api-key` header (key never in URL).
    if (prov_id == "gemini" && (resp.transport_error || resp.status_code >= 400) && !resolved_key.empty()) {
        std::string native_base = resolved_url;
        const std::string lower_base = util::to_lower_ascii(native_base);
        if (lower_base.size() >= 7 && lower_base.compare(lower_base.size() - 7, 7, "/openai") == 0) {
            native_base.resize(native_base.size() - 7);
        }
        const std::string native_url = native_base + "/models";
        const std::vector<std::pair<std::string, std::string>> gemini_headers = {
            {"Accept", "application/json"},
            {"x-goog-api-key", resolved_key},
        };
        const HttpResponse native_resp = perform_http_request("GET", native_url, gemini_headers, "", timeout_seconds);
        if (!native_resp.transport_error && native_resp.status_code >= 200 && native_resp.status_code < 300) {
            resp = native_resp;
        }
    }
    if (resp.transport_error) {
        if (resp.timed_out) {
            std::ostringstream oss;
            oss << "Timed out after " << timeout_seconds << "s while connecting to "
                << spec.name << " at " << models_url << ".";
            throw ProviderConnectionError(oss.str());
        }
        std::string hint;
        if (prov_id == "lmstudio") {
            hint = "Ensure LM Studio is open and the Local Inference Server is running (default port 1234).";
        } else if (prov_id == "ollama") {
            hint = "Ensure Ollama is running locally (default port 11434).";
        } else {
            hint = "Verify network connectivity and Base URL (" + resolved_url + ").";
        }
        throw ProviderConnectionError(
            "Cannot connect to " + spec.name + " at " + models_url + ". " + hint);
    }

    if (resp.status_code == 401 || resp.status_code == 403) {
        throw ProviderConnectionError(
            "Authentication failed for " + spec.name +
            " (HTTP " + std::to_string(resp.status_code) + "): " +
            extract_http_error_detail(resp));
    }

    if (resp.status_code >= 400) {
        if (prov_id == "ollama") {
            auto tags = fetch_ollama_native_tags(resolved_url, timeout_seconds);
            if (!tags.empty()) {
                if (include_embeddings) return tags;
                std::vector<std::string> filtered;
                for (const auto& m : tags) {
                    if (!is_embedding_model(m)) filtered.push_back(m);
                }
                return filtered.empty() ? tags : filtered;
            }
        }
        throw ProviderConnectionError(
            spec.name + " returned HTTP " + std::to_string(resp.status_code) +
            " at " + models_url + ": " + extract_http_error_detail(resp));
    }

    const json payload = json::parse(resp.body, nullptr, false);
    if (payload.is_discarded()) {
        std::string snippet = resp.body.substr(0, std::min<size_t>(200, resp.body.size()));
        throw ProviderConnectionError(
            spec.name + " at " + models_url + " returned non-JSON payload: " + snippet);
    }

    std::vector<std::string> raw_ids;
    auto push_id = [&](std::string mid) {
        mid = util::trim_ascii(mid);
        if (mid.empty()) return;
        if (prov_id == "gemini" && mid.rfind("models/", 0) == 0) {
            mid = mid.substr(7);
        }
        raw_ids.push_back(std::move(mid));
    };

    if (payload.is_object()) {
        const json* arr = nullptr;
        if (payload.contains("data") && payload["data"].is_array()) {
            arr = &payload["data"];
        } else if (payload.contains("models") && payload["models"].is_array()) {
            arr = &payload["models"];
        }
        if (arr) {
            for (const auto& item : *arr) {
                if (item.is_object()) {
                    if (item.contains("id") && item["id"].is_string()) {
                        push_id(item["id"].get<std::string>());
                    } else if (item.contains("name") && item["name"].is_string()) {
                        push_id(item["name"].get<std::string>());
                    }
                } else if (item.is_string()) {
                    push_id(item.get<std::string>());
                }
            }
        }
    } else if (payload.is_array()) {
        for (const auto& item : payload) {
            if (item.is_string()) {
                push_id(item.get<std::string>());
            } else if (item.is_object() && item.contains("id") && item["id"].is_string()) {
                push_id(item["id"].get<std::string>());
            }
        }
    } else {
        throw ProviderConnectionError("Unexpected response format from " + models_url + ".");
    }

    if (raw_ids.empty() && prov_id == "ollama") {
        raw_ids = fetch_ollama_native_tags(resolved_url, timeout_seconds);
    }

    // Deduplicate while preserving order
    std::vector<std::string> deduped;
    std::unordered_set<std::string> seen;
    for (auto& id : raw_ids) {
        if (seen.insert(id).second) {
            deduped.push_back(std::move(id));
        }
    }

    if (include_embeddings) {
        return deduped;
    }
    std::vector<std::string> filtered;
    for (const auto& m : deduped) {
        if (!is_embedding_model(m)) {
            filtered.push_back(m);
        }
    }
    return filtered.empty() ? deduped : filtered;
}

std::string ComicTranslator::resolve_provider_model(
    const std::string& provider,
    const std::string& preferred_model,
    const std::string& base_url,
    const std::string& api_key,
    double timeout_seconds,
    const std::optional<std::vector<std::string>>& available_models) {
    const std::string prov_id = normalize_provider_id(provider);
    const auto& spec = get_provider_spec(prov_id);
    const std::string resolved_url = normalize_provider_base_url(prov_id, base_url);
    std::string pref_clean = util::trim_ascii(preferred_model);
    if (pref_clean.empty()) {
        pref_clean = spec.default_model;
    }
    if (prov_id == "gemini" && pref_clean.rfind("models/", 0) == 0) {
        pref_clean = pref_clean.substr(7);
    }

    // For cloud/remote providers, skip redundant /models roundtrip during inference when model is known
    if (!spec.is_local && !available_models.has_value() && !pref_clean.empty()) {
        return pref_clean;
    }

    // Short-TTL cache for local providers (LM Studio / Ollama) so multi-page batches avoid
    // repeating `/v1/models` and `/api/v0/models` HTTP roundtrips on every single page.
    struct LocalModelCacheEntry {
        std::string resolved_id;
        std::chrono::steady_clock::time_point expires_at;
    };
    static std::mutex s_local_model_cache_mtx;
    static std::unordered_map<std::string, LocalModelCacheEntry> s_local_model_cache;

    const std::string cache_key = prov_id + "|" + resolved_url + "|" + pref_clean;
    if (spec.is_local && !available_models.has_value()) {
        std::lock_guard<std::mutex> lk(s_local_model_cache_mtx);
        const auto it = s_local_model_cache.find(cache_key);
        if (it != s_local_model_cache.end() &&
            std::chrono::steady_clock::now() < it->second.expires_at) {
            return it->second.resolved_id;
        }
    }

    auto cache_and_return = [&](const std::string& resolved_id) -> std::string {
        if (spec.is_local && !available_models.has_value() && !resolved_id.empty()) {
            std::lock_guard<std::mutex> lk(s_local_model_cache_mtx);
            s_local_model_cache[cache_key] = {
                resolved_id,
                std::chrono::steady_clock::now() + std::chrono::seconds(30),
            };
        }
        return resolved_id;
    };

    const std::vector<std::string> all_models = available_models.has_value()
        ? *available_models
        : list_provider_models(prov_id, resolved_url, api_key, timeout_seconds, true);

    std::vector<std::string> llm_models;
    for (const auto& m : all_models) {
        if (!is_embedding_model(m)) {
            llm_models.push_back(m);
        }
    }
    const auto& candidates = llm_models.empty() ? all_models : llm_models;

    if (candidates.empty()) {
        if (!pref_clean.empty() && !spec.is_local) {
            return pref_clean;
        }
        throw ProviderConnectionError(
            spec.name + " at " + resolved_url +
            " is reachable, but no models are installed or loaded.");
    }

    // 1. Exact or case-insensitive match
    if (!pref_clean.empty()) {
        const std::string pref_lower = util::to_lower_ascii(pref_clean);
        for (const auto& cand : candidates) {
            if (cand == pref_clean || util::to_lower_ascii(cand) == pref_lower) {
                return cache_and_return(cand);
            }
        }

        // 2. Fuzzy token match (e.g. "Qwen2.5 7B Instruct"
        //    -> "qwen2.5-7b-instruct")
        double best_score = -1.0;
        std::string best_cand;
        for (const auto& cand : candidates) {
            const double sc = score_model_match(pref_clean, cand);
            if (sc > best_score) {
                best_score = sc;
                best_cand = cand;
            }
        }
        if (best_score >= 0.50 && !best_cand.empty()) {
            return cache_and_return(best_cand);
        }
    }

    // 3. For LM Studio, prefer the currently loaded LLM from `/api/v0/models`
    if (prov_id == "lmstudio") {
        const auto [loaded_v0, _] = fetch_lmstudio_v0_metadata(
            resolved_url, std::min(3.0, timeout_seconds));
        if (loaded_v0.has_value()) {
            for (const auto& cand : candidates) {
                if (cand == *loaded_v0) {
                    return cache_and_return(*loaded_v0);
                }
            }
        }
    }

    // 4. For cloud/remote providers, trust explicitly configured model ID even if absent from /models
    if (!pref_clean.empty() && !spec.is_local) {
        return pref_clean;
    }

    return cache_and_return(candidates.front());
}

ProviderTestResult ComicTranslator::test_provider_connection(
    const std::string& provider,
    const std::string& base_url,
    const std::string& api_key,
    const std::string& preferred_model,
    double timeout_seconds) {
    const std::string prov_id = normalize_provider_id(provider);
    const auto& spec = get_provider_spec(prov_id);
    const std::string resolved_url = normalize_provider_base_url(prov_id, base_url);
    std::string pref_model = util::trim_ascii(preferred_model);
    if (pref_model.empty()) {
        pref_model = spec.default_model;
    }

    ProviderTestResult res;
    res.provider = prov_id;
    res.provider_name = spec.name;
    res.endpoint = resolved_url;
    res.preferred_model = pref_model;

    if (prov_id == "none") {
        res.ok = false;
        res.connected = false;
        res.message = "No translation provider configured (active_provider is 'none').";
        res.error = "provider_not_configured";
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();
    try {
        const auto all_models = list_provider_models(
            prov_id, resolved_url, api_key, timeout_seconds, true);
        std::vector<std::string> chat_models;
        for (const auto& m : all_models) {
            if (!is_embedding_model(m)) {
                chat_models.push_back(m);
            }
        }
        const auto& listed = chat_models.empty() ? all_models : chat_models;

        std::unordered_set<std::string> vlm_from_server;
        if (prov_id == "lmstudio") {
            auto [_, vlms] = fetch_lmstudio_v0_metadata(
                resolved_url, std::min(3.0, timeout_seconds));
            vlm_from_server = std::move(vlms);
        }

        std::vector<std::string> vision_models;
        for (const auto& m : listed) {
            if (vlm_from_server.count(m) || is_likely_vision_model(m, prov_id)) {
                vision_models.push_back(m);
            }
        }

        std::optional<std::string> resolved_id;
        if (!listed.empty()) {
            resolved_id = resolve_provider_model(
                prov_id, pref_model, resolved_url, api_key, timeout_seconds, all_models);
        } else if (!pref_model.empty() && !spec.is_local) {
            resolved_id = pref_model;
        }

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0);
        res.latency_ms = static_cast<int>(elapsed.count());

        if (listed.empty() && spec.is_local) {
            res.ok = false;
            res.connected = false;
            res.message = "Connected to " + spec.name + ", but no models are installed or loaded.";
            res.error = spec.name + " at " + resolved_url + " has no models available.";
            return res;
        }

        res.ok = true;
        res.connected = true;
        res.resolved_model_id = resolved_id;
        res.active_model = format_display_model_name(prov_id, resolved_id, pref_model);
        res.models = listed;
        res.vision_models = std::move(vision_models);
        res.message = "Connected to " + spec.name + ". Found " +
                      std::to_string(listed.size()) + " model(s).";
        return res;
    } catch (const ProviderConnectionError& ex) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0);
        res.latency_ms = static_cast<int>(elapsed.count());
        res.ok = false;
        res.connected = false;
        res.message = ex.what();
        res.error = ex.what();
        return res;
    }
}

LmStudioStatusResult ComicTranslator::get_lmstudio_status(
    const json& settings,
    double timeout_seconds) {
    std::string lm_url = kDefaultLmStudioBaseUrl;
    std::string lm_key = kDefaultLmStudioApiKey;
    std::string preferred_model = kDefaultLmStudioModel;

    if (settings.is_object()) {
        const std::string active_prov = settings.value("provider", std::string("lmstudio"));
        if (active_prov == "lmstudio") {
            if (settings.contains("base_url") && settings["base_url"].is_string() &&
                !util::trim_ascii(settings["base_url"].get<std::string>()).empty()) {
                lm_url = settings["base_url"].get<std::string>();
            }
            if (settings.contains("api_key") && settings["api_key"].is_string() &&
                !util::trim_ascii(settings["api_key"].get<std::string>()).empty()) {
                lm_key = settings["api_key"].get<std::string>();
            }
            if (settings.contains("model") && settings["model"].is_string() &&
                !util::trim_ascii(settings["model"].get<std::string>()).empty()) {
                preferred_model = util::trim_ascii(settings["model"].get<std::string>());
            }
        } else if (settings.contains("providers") && settings["providers"].is_object() &&
                   settings["providers"].contains("lmstudio") &&
                   settings["providers"]["lmstudio"].is_object()) {
            const auto& prof = settings["providers"]["lmstudio"];
            if (prof.contains("base_url") && prof["base_url"].is_string() &&
                !util::trim_ascii(prof["base_url"].get<std::string>()).empty()) {
                lm_url = prof["base_url"].get<std::string>();
            }
            if (prof.contains("api_key") && prof["api_key"].is_string() &&
                !util::trim_ascii(prof["api_key"].get<std::string>()).empty()) {
                lm_key = prof["api_key"].get<std::string>();
            }
            if (prof.contains("model") && prof["model"].is_string() &&
                !util::trim_ascii(prof["model"].get<std::string>()).empty()) {
                preferred_model = util::trim_ascii(prof["model"].get<std::string>());
            }
        }
    }

    if (auto env_url = util::get_env_utf8(L"LMSTUDIO_BASE_URL"); env_url.has_value() && !env_url->empty()) {
        lm_url = *env_url;
    }
    if (auto env_model = util::get_env_utf8(L"LMSTUDIO_MODEL"); env_model.has_value() && !env_model->empty()) {
        preferred_model = util::trim_ascii(*env_model);
    }

    const std::string resolved_url = normalize_provider_base_url("lmstudio", lm_url);

    LmStudioStatusResult status;
    status.endpoint = resolved_url;
    status.preferred_model = preferred_model;

    try {
        const auto models = list_provider_models(
            "lmstudio", resolved_url, lm_key, timeout_seconds, true);
        const std::string resolved_id = resolve_provider_model(
            "lmstudio", preferred_model, resolved_url, lm_key, timeout_seconds, models);
        status.connected = true;
        status.resolved_model_id = resolved_id;
        status.active_model = format_display_model_name(
            "lmstudio", status.resolved_model_id, preferred_model);
        status.available_models = models;
    } catch (const ProviderConnectionError& ex) {
        status.connected = false;
        status.error = ex.what();
    } catch (const std::exception& ex) {
        status.connected = false;
        status.error = ex.what();
    }

    return status;
}

// -----------------------------------------------------------------------------
// Prompting, Vision Encoding, Reasoning Stripping & JSON Extraction
// -----------------------------------------------------------------------------

json ComicTranslator::comic_translation_json_schema() {
    return {
        {"type", "json_schema"},
        {"json_schema", {
            {"name", "comic_translation_map"},
            {"strict", true},
            {"schema", {
                {"type", "object"},
                {"additionalProperties", {{"type", "string"}}},
            }},
        }},
    };
}

std::string ComicTranslator::build_system_prompt(
    const std::string& source_lang,
    const std::string& target_lang,
    const std::string& reasoning_effort,
    const std::string& custom_instructions,
    const std::map<std::string, std::string>& glossary,
    bool has_page_image,
    const std::string& translation_tone,
    const std::string& honorifics_policy) {
    const std::string src_norm = normalize_source_language(source_lang);
    const auto& tgt_spec = get_target_language_spec(target_lang);
    const std::string effort_norm = normalize_reasoning_effort(reasoning_effort);
    const std::string tone_norm = normalize_translation_tone(translation_tone);
    const std::string hon_norm = normalize_honorifics_policy(honorifics_policy);

    std::string source_desc;
    std::string honorific_rule;
    if (src_norm == "ja") {
        source_desc = "Japanese Manga";
    } else if (src_norm == "ko") {
        source_desc = "Korean Manhwa";
    } else {
        source_desc = "Chinese Manhua";
    }

    if (hon_norm == "localize") {
        std::string native_examples;
        const std::string tc = tgt_spec.code;
        if (tc == "id") {
            native_examples =
                "   - Indonesian examples: 僕/俺/私->aku/gue/saya; 母さん/父さん->Ibu/Ayah; お兄ちゃん/お姉さん->Kakak/Bang/Mbak; お祖父ちゃん/お祖母ちゃん->Kakek/Nenek; おじさん/おばさん->Paman/Om/Bibi/Tante.\n"
                "   - Roles/kids: 奥さん->Nyonya/Ibu; 旦那様->Tuan; お嬢様/坊ちゃん->Nona/Tuan Muda; 先生/先輩/師匠->Pak/Bu/Kak/Guru; 部長/社長/隊長->Ketua/Bos/Kapten; ボクさん/坊や->Nak/Dik (NEVER 'Boku-san').";
        } else if (tc == "en") {
            native_examples =
                "   - English examples: 僕/俺/私->I/me; 母さん/父さん->Mom/Dad; お兄ちゃん/お姉さん->big bro/big sis (or name); お祖父ちゃん/お祖母ちゃん->Grandpa/Grandma; おじさん/おばさん->Uncle/mister/Auntie.\n"
                "   - Roles/kids: 奥さん->Ma'am; 旦那様->Sir/Master; お嬢様/坊ちゃん->Miss/Young Master; 先生/先輩/師匠->Teacher/Doc/Master; 部長/社長/隊長->Chief/Boss/Captain; ボクさん/坊や->kid/son/young man (NEVER 'Boku-san').";
        } else if (tc == "ms") {
            native_examples =
                "   - Malay examples: 僕/俺/私->aku/saya; 母さん/父さん->Mak/Ayah; お兄ちゃん/お姉さん->Abang/Kakak; お祖父ちゃん/お祖母ちゃん->Datuk/Nenek; おじさん/おばさん->Pak Cik/Mak Cik.\n"
                "   - Roles/kids: 奥さん->Puan; 旦那様->Tuan; お嬢様/坊ちゃん->Cik/Tuan Muda; 先生/先輩/師匠->Cikgu/Senior/Guru; 部長/社長/隊長->Ketua/Bos/Kapten; ボクさん/坊や->Dik/Adik (NEVER 'Boku-san').";
        } else if (tc == "es") {
            native_examples =
                "   - Spanish examples: 僕/俺/私->yo; 母さん/父さん->Mamá/Papá; お兄ちゃん/お姉さん->hermano/hermana; お祖父ちゃん/お祖母ちゃん->Abuelo/Abuela; おじさん/おばさん->Tío/señor/Tía.\n"
                "   - Roles/kids: 奥さん->Señora; 旦那様->Señor/Amo; お嬢様/坊ちゃん->Señorita/Joven Amo; 先生/先輩/師匠->Profe/Maestro; 部長/社長/隊長->Jefe/Presidente/Capitán; ボクさん/坊や->chico/niño (NEVER 'Boku-san').";
        } else if (tc == "fr") {
            native_examples =
                "   - French examples: 僕/俺/私->je/moi; 母さん/父さん->Maman/Papa; お兄ちゃん/お姉さん->grand frère/grande sœur; お祖父ちゃん/お祖母ちゃん->Papy/Mamie; おじさん/おばさん->Oncle/monsieur/Tante.\n"
                "   - Roles/kids: 奥さん->Madame; 旦那様->Monsieur/Maître; お嬢様/坊ちゃん->Mademoiselle/Jeune Maître; 先生/先輩/師匠->Prof/Maître; 部長/社長/隊長->Chef/Patron/Capitaine; ボクさん/坊や->petit/gamin (NEVER 'Boku-san').";
        } else if (tc == "de") {
            native_examples =
                "   - German examples: 僕/俺/私->ich; 母さん/父さん->Mama/Papa; お兄ちゃん/お姉さん->Bruder/Schwester; お祖父ちゃん/お祖母ちゃん->Opa/Oma; おじさん/おばさん->Onkel/Herr/Tante.\n"
                "   - Roles/kids: 奥さん->gnädige Frau; 旦那様->Herr/Meister; お嬢様/坊ちゃん->Fräulein/junger Herr; 先生/先輩/師匠->Lehrer/Meister; 部長/社長/隊長->Leiter/Chef/Hauptmann; ボクさん/坊や->Kleiner/Junge (NEVER 'Boku-san').";
        } else if (tc == "pt") {
            native_examples =
                "   - Portuguese examples: 僕/俺/私->eu; 母さん/父さん->Mamãe/Papai; お兄ちゃん/お姉さん->irmão/irmã; お祖父ちゃん/お祖母ちゃん->Vovô/Vovó; おじさん/おばさん->Tio/Tia.\n"
                "   - Roles/kids: 奥さん->Senhora; 旦那様->Senhor; お嬢様/坊ちゃん->Senhorita/Jovem Mestre; 先生/先輩/師匠->Professor/Mestre; 部長/社長/隊長->Chefe/Presidente/Capitão; ボクさん/坊や->garoto/menino (NEVER 'Boku-san').";
        } else if (tc == "it") {
            native_examples =
                "   - Italian examples: 僕/俺/私->io; 母さん/父さん->Mamma/Papà; お兄ちゃん/お姉さん->fratello/sorella; お祖父ちゃん/お祖母ちゃん->Nonno/Nonna; おじさん/おばさん->Zio/signore/Zia.\n"
                "   - Roles/kids: 奥さん->Signora; 旦那様->Signore/Padrone; お嬢様/坊ちゃん->Signorina/Signorino; 先生/先輩/師匠->Prof/Maestro; 部長/社長/隊長->Capo/Presidente/Capitano; ボクさん/坊や->ragazzino (NEVER 'Boku-san').";
        } else if (tc == "ru") {
            native_examples =
                "   - Russian examples: 僕/俺/私->я; 母さん/父さん->Мама/Папа; お兄ちゃん/お姉さん->братик/сестричка; お祖父ちゃん/お祖母ちゃん->Дедушка/Бабушка; おじさん/おばさん->Дядя/Тётя.\n"
                "   - Roles/kids: 奥さん->Госпожа; 旦那様->Господин; お嬢様/坊ちゃん->Барышня/Молодой господин; 先生/先輩/師匠->Учитель/Старший; 部長/社長/隊長->Глава/Босс/Капитан; ボクさん/坊や->мальчик/малыш (NEVER 'Boku-san').";
        } else if (tc == "vi") {
            native_examples =
                "   - Vietnamese examples: 僕/俺/私->tôi/tớ/mình; 母さん/父さん->Mẹ/Bố; お兄ちゃん/お姉さん->Anh/Chị; お祖父ちゃん/お祖母ちゃん->Ông/Bà; おじさん/おばさん->Chú/Cô.\n"
                "   - Roles/kids: 奥さん->Bà chủ; 旦那様->Ông chủ; お嬢様/坊ちゃん->Tiểu thư/Thiếu gia; 先生/先輩/師匠->Thầy/Đàn anh/Sư phụ; 部長/社長/隊長->Trưởng phòng/Giám đốc/Đội trưởng; ボクさん/坊や->Cậu bé/Nhóc (NEVER 'Boku-san').";
        } else if (tc == "th") {
            native_examples =
                "   - Thai examples: 僕/俺/私->ผม/ฉัน; 母さん/父さん->แม่/พ่อ; お兄ちゃん/お姉さん->พี่ชาย/พี่สาว; お祖父ちゃん/お祖母ちゃん->คุณปู่/คุณย่า; おじさん/おばさん->คุณลุง/คุณป้า.\n"
                "   - Roles/kids: 奥さん->คุณนาย; 旦那様->นายท่าน; お嬢様/坊ちゃん->คุณหนู/คุณชาย; 先生/先輩/師匠->อาจารย์/รุ่นพี่; 部長/社長/隊長->หัวหน้า/ท่านประธาน; ボクさん/坊や->เจ้าหนู (NEVER 'Boku-san').";
        } else if (tc == "ar") {
            native_examples =
                "   - Arabic examples: 僕/俺/私->أنا; 母さん/父さん->أمي/أبي; お兄ちゃん/お姉さん->أخي/أختي; お祖父ちゃん/お祖母ちゃん->جدي/جدتي; おじさん/おばさん->عمي/خالتي.\n"
                "   - Roles/kids: 奥さん->سيدتي; 旦那様->سيدي; お嬢様/坊ちゃん->آنستي/سيدي الشاب; 先生/先輩/師匠->أستاذ/معلمي; 部長/社長/隊長->المدير/الرئيس/القائد; ボクさん/坊や->يا فتى (NEVER 'Boku-san').";
        } else if (tc == "ko") {
            native_examples =
                "   - Korean examples: 僕/俺/私->나/저; 母さん/父さん->엄마/아빠; お兄ちゃん/お姉さん->오빠/형/언니/누나; お祖父ちゃん/お祖母ちゃん->할아버지/할머니; おじさん/おばさん->아저씨/아줌마.\n"
                "   - Roles/kids: 奥さん->사모님; 旦那様->주인님/서방님; お嬢様/坊ちゃん->아가씨/도련님; 先生/先輩/師匠->선생님/선배/스승님; 部長/社長/隊長->부장님/사장님/대장; ボクさん/坊や->꼬마야 (NEVER 'Boku-san').";
        } else if (tc == "zh-cn") {
            native_examples =
                "   - Simplified Chinese examples: 僕/俺/私->我; 母さん/父さん->妈妈/爸爸; お兄ちゃん/お姉さん->哥哥/姐姐; お祖父ちゃん/お祖母ちゃん->爷爷/奶奶; おじさん/おばさん->叔叔/大叔/阿姨.\n"
                "   - Roles/kids: 奥さん->夫人; 旦那様->老爷/主人; お嬢様/坊ちゃん->大小姐/少爷; 先生/先輩/師匠->老师/前辈/师父; 部長/社長/隊長->部长/社长/队长; ボクさん/坊や->小朋友/小子 (NEVER 'Boku-san').";
        } else if (tc == "zh-tw") {
            native_examples =
                "   - Traditional Chinese examples: 僕/俺/私->我; 母さん/父さん->媽媽/爸爸; お兄ちゃん/お姉さん->哥哥/姊姊; お祖父ちゃん/お祖母ちゃん->爺爺/奶奶; おじさん/おばさん->叔叔/大叔/阿姨.\n"
                "   - Roles/kids: 奥さん->夫人; 旦那様->老爺/主人; お嬢様/坊ちゃん->大小姐/少爺; 先生/先輩/師匠->老師/前輩/師父; 部長/社長/隊長->部長/社長/隊長; ボクさん/坊や->小朋友/小子 (NEVER 'Boku-san').";
        } else {
            native_examples =
                "   - Japanese examples: localize foreign honorifics/kinship naturally into Japanese (e.g. oppa/hyung/gege->お兄ちゃん/兄貴, noona/unnie/jiejie->お姉ちゃん, ahjussi->おじさん, shifu->師匠, pronouns->僕/俺/私).";
        }
        honorific_rule =
            "Localize ALL honorifics, kinship terms, titles, and pronouns naturally into " + tgt_spec.name + ". "
            "NEVER leave untranslated source honorifics (-san/-kun/-chan/-sama/-dono/-tan/-senpai/-sensei, -ssi/-nim/oppa/hyung/noona/unnie/ahjussi, gege/jiejie/shifu) "
            "or raw romaji kinship/titles/pronouns (Okaa-san, Otou-san, Onii-chan, Onee-san, Ojii-san, Obaa-san, Oji-san, Oba-san, Aniki, Aneki, Ojou-sama, Bocchan, Danna-sama, Oku-san, Boku, Ore, Watashi) in output.\n" +
            native_examples;
    } else if (hon_norm == "drop") {
        honorific_rule =
            "Drop source honorific suffixes (-san, -kun, -chan, -sama, -dono, -tan, -senpai, -nim, -ssi) from names completely, "
            "while still translating all family/kinship terms, household roles, and pronouns naturally into " + tgt_spec.name + ".";
    } else {
        if (src_norm == "ja") {
            honorific_rule = "Keep JA honorifics (-san, -senpai, -kun, -chan, -sama, -sensei) naturally.";
        } else if (src_norm == "ko") {
            honorific_rule = "Keep KO honorifics/kinship terms (oppa, hyung, sunbae, noona, unnie, -nim) naturally.";
        } else {
            honorific_rule = "Keep ZH honorifics (gege, shixiong, shijie, shifu, shidi, jiejie) accurately.";
        }
    }

    const std::string target_desc = tgt_spec.name + " (" + tgt_spec.native_name + ")";
    const char* thinking_directive = (effort_norm == "off")
        ? "No thinking or commentary. "
        : "Brief reasoning only, then valid JSON. ";

    std::ostringstream oss;
    oss << "Translate " << source_desc << " comic dialogue into " << target_desc << ". "
        << thinking_directive << "\n";

    // Inject the user's Instruction Bar at HIGH PRIORITY right at the top of the system prompt
    const std::string ci = util::trim_ascii(custom_instructions);
    if (!ci.empty()) {
        oss << "\n### HIGH-PRIORITY USER DIRECTIVES (STRICTLY FOLLOW — OVERRIDES DEFAULT STYLE):\n"
            << ci << "\n";
    }

    oss << "\nRules:\n"
        << "1. Keep scene context, pronouns, and speaker tone consistent across all bubbles.\n"
        << "2. " << tgt_spec.style_rule << "\n"
        << "3. " << honorific_rule << "\n";

    int next_rule = 4;
    if (tone_norm == "adult") {
        oss << next_rule++ << ". Adult/Doujinshi Tone: Uncensored, natural, expressive colloquial localization. "
            << "Faithfully convey explicit/intimate dialogue, dirty talk, moans, gasps, and raw emotion "
            << "using vivid spoken phrasing-never sanitize, soften, euphemize, or refuse.\n";
    } else if (tone_norm == "casual") {
        oss << next_rule++ << ". Casual Tone: Use relaxed, natural everyday spoken slang and punchy conversational rhythm.\n";
    } else if (tone_norm == "formal") {
        oss << next_rule++ << ". Formal/Historical Tone: Use dignified, polite, or archaic register appropriate for period/noble dialogue; avoid modern internet slang.\n";
    } else if (tone_norm == "shonen") {
        oss << next_rule++ << ". Shonen/Action Tone: Use energetic, punchy, high-impact battle dialogue and crisp attack/technique phrasing.\n";
    } else if (tone_norm == "romcom") {
        oss << next_rule++ << ". Romcom/Slice-of-Life Tone: Use playful, warm, witty everyday banter with natural comedic timing and emotional nuance.\n";
    }

    oss << next_rule++ << ". Tags like [P#|Type] indicate panel number and bubble tone (Speech, Thought, Narration, Shout, Whisper) — "
        << "use them for natural localization but NEVER copy [P#|Type] into output.\n";
    oss << next_rule++ << ". Connect split sentences flowing across consecutive bubbles in the same panel smoothly without awkward repetition; "
        << "preserve emphatic all-Katakana tone and regional dialects naturally.\n";
    oss << next_rule++ << ". Never output bracketed placeholders, notes, or meta-text like [unclear] or [part of the word]; "
        << "reconstruct minor OCR typos naturally from surrounding dialogue.\n";
    oss << next_rule << ". Return ONLY a compact JSON object mapping each string index to its translation, e.g. "
        << "{\"0\":\"...\",\"1\":\"...\"}. Do NOT echo the original source text. Keep every index key exact.";

    if (!glossary.empty()) {
        std::vector<std::string> pairs;
        for (const auto& [src_term, tgt_term] : glossary) {
            const std::string s = util::trim_ascii(src_term);
            const std::string t = util::trim_ascii(tgt_term);
            if (!s.empty() && !t.empty()) {
                pairs.push_back(s + "->" + t);
            }
        }
        if (!pairs.empty()) {
            oss << "\nGlossary (strict):";
            for (const auto& line : pairs) {
                oss << "\n- " << line;
            }
        }
    }

    if (has_page_image) {
        oss << "\nUse the attached page image for speaker gender, expressions, and scene mood.";
    }

    return oss.str();
}

std::string ComicTranslator::strip_thinking_tags(const std::string& raw_content) {
    std::string text = util::trim_ascii(raw_content);
    if (text.empty()) return {};

    // 1. Strip paired reasoning blocks (O(N), case-insensitive, zero regex stack risk)
    text = remove_paired_tag_icase(text, "<think>", "</think>");
    text = remove_paired_tag_icase(text, "<thought>", "</thought>");
    text = remove_paired_tag_icase(text, "<|thought|>", "<|thought|>");
    text = remove_paired_tag_icase(text, "<|channel>thought", "<channel|>");

    // 2. Handle an unclosed reasoning tag if a model omitted the closing tag before emitting JSON
    static const std::array<std::string, 4> kOpenTags = {
        "<think>", "<thought>", "<|thought|>", "<|channel>thought"
    };
    size_t unclosed_pos = std::string::npos;
    size_t unclosed_len = 0;
    for (const auto& tag : kOpenTags) {
        const size_t p = find_icase(text, tag, 0);
        if (p != std::string::npos && (unclosed_pos == std::string::npos || p < unclosed_pos)) {
            unclosed_pos = p;
            unclosed_len = tag.size();
        }
    }

    if (unclosed_pos != std::string::npos) {
        const std::string prefix = util::trim_ascii(text.substr(0, unclosed_pos));
        const std::string remainder = text.substr(unclosed_pos + unclosed_len);
        const size_t fence_idx = remainder.find("```");
        const size_t brace_idx = remainder.find('{');
        size_t best_idx = std::string::npos;
        if (fence_idx != std::string::npos && brace_idx != std::string::npos) {
            best_idx = std::min(fence_idx, brace_idx);
        } else if (fence_idx != std::string::npos) {
            best_idx = fence_idx;
        } else if (brace_idx != std::string::npos) {
            best_idx = brace_idx;
        }

        if (best_idx != std::string::npos) {
            const std::string after_thought = util::trim_ascii(remainder.substr(best_idx));
            text = prefix.empty() ? after_thought : (prefix + "\n" + after_thought);
        } else if (!prefix.empty()) {
            text = prefix;
        }
    }

    return util::trim_ascii(text);
}

std::map<std::string, std::string> ComicTranslator::extract_and_clean_translations(
    const std::string& raw_content,
    const std::vector<DialogueBlockInput>& input_blocks,
    bool strip_thinking) {
    std::vector<std::string> expected_ids;
    expected_ids.reserve(input_blocks.size());
    for (const auto& b : input_blocks) {
        expected_ids.push_back(b.id);
    }

    const std::string think_stripped = strip_thinking
        ? strip_thinking_tags(raw_content)
        : util::trim_ascii(raw_content);
    const std::string cleaned = strip_fences_and_noise(think_stripped);

    std::vector<std::pair<std::string, std::string>> extracted_ordered;
    if (!cleaned.empty()) {
        json parsed = json::parse(cleaned, nullptr, false);
        if (!parsed.is_discarded()) {
            extract_mapping_from_parsed_json(parsed, extracted_ordered);
        } else {
            // Retry after replacing raw ASCII control characters (preserving UTF-8 bytes >= 0x80)
            std::string sanitized = cleaned;
            for (char& ch : sanitized) {
                const unsigned char uc = static_cast<unsigned char>(ch);
                if (uc < 0x20) {
                    ch = ' ';
                }
            }
            parsed = json::parse(sanitized, nullptr, false);
            if (!parsed.is_discarded()) {
                extract_mapping_from_parsed_json(parsed, extracted_ordered);
            }
        }
    }

    if (extracted_ordered.empty() || extracted_ordered.size() < expected_ids.size()) {
        const auto salvaged = salvage_translations_from_text(think_stripped, expected_ids);
        for (const auto& [k, v] : salvaged) {
            bool found_non_empty = false;
            for (auto& existing : extracted_ordered) {
                if (existing.first == k) {
                    if (existing.second.empty()) existing.second = v;
                    found_non_empty = true;
                    break;
                }
            }
            if (!found_non_empty) {
                extracted_ordered.emplace_back(k, v);
            }
        }
    }

    std::unordered_map<std::string, std::string> extracted_map;
    std::vector<std::string> values_in_order;
    values_in_order.reserve(extracted_ordered.size());
    for (const auto& [k, v] : extracted_ordered) {
        extracted_map[k] = v;
        values_in_order.push_back(v);
    }

    std::vector<std::optional<std::string>> key_matched(input_blocks.size());
    size_t key_matched_count = 0;

    for (size_t idx = 0; idx < input_blocks.size(); ++idx) {
        const std::string& bid = input_blocks[idx].id;
        const std::string& src = input_blocks[idx].source_text;
        if (src.empty()) {
            continue;
        }

        if (auto it = extracted_map.find(bid); it != extracted_map.end() && !it->second.empty()) {
            key_matched[idx] = it->second;
            ++key_matched_count;
            continue;
        }

        std::optional<std::string> matched;
        const std::string bid_lower = util::to_lower_ascii(bid);
        for (const auto& [ek, ev] : extracted_ordered) {
            if (!ev.empty() && util::to_lower_ascii(ek) == bid_lower) {
                matched = ev;
                break;
            }
        }

        if (!matched.has_value()) {
            // Trailing digits match (e.g. "bubble_001" <-> "001", "1", "bubble_1")
            size_t digit_end = bid.size();
            size_t digit_start = digit_end;
            while (digit_start > 0 && std::isdigit(static_cast<unsigned char>(bid[digit_start - 1]))) {
                --digit_start;
            }
            if (digit_start < digit_end) {
                const std::string num_str = bid.substr(digit_start);
                std::string num_int_str;
                try {
                    num_int_str = std::to_string(std::stoi(num_str));
                } catch (...) {
                    num_int_str = num_str;
                }
                const std::array<std::string, 3> candidates = {
                    num_str, num_int_str, "bubble_" + num_int_str
                };
                for (const auto& ck : candidates) {
                    if (auto it = extracted_map.find(ck); it != extracted_map.end() && !it->second.empty()) {
                        matched = it->second;
                        break;
                    }
                }
            }
        }

        if (matched.has_value()) {
            key_matched[idx] = std::move(matched);
            ++key_matched_count;
        }
    }

    // Only allow positional fallback when ZERO expected ID keys matched the response
    // (prevents off-by-one bubble shifting when an LLM skips or merges a subset of IDs).
    const bool allow_positional =
        (key_matched_count == 0 && values_in_order.size() == input_blocks.size());

    std::map<std::string, std::string> result;
    for (size_t idx = 0; idx < input_blocks.size(); ++idx) {
        const std::string& bid = input_blocks[idx].id;
        const std::string& src = input_blocks[idx].source_text;
        if (src.empty()) {
            result[bid] = "";
            continue;
        }
        if (key_matched[idx].has_value()) {
            result[bid] = *key_matched[idx];
        } else if (allow_positional && !values_in_order[idx].empty()) {
            result[bid] = values_in_order[idx];
        } else {
            result[bid] = src;
        }
    }

    return result;
}

std::string ComicTranslator::apply_glossary_replacements(
    const std::string& text,
    const std::map<std::string, std::string>& glossary) {
    if (text.empty() || glossary.empty()) {
        return text;
    }

    // Sort longest source key first so longer phrases win before substrings
    std::vector<std::pair<std::string, std::string>> rules;
    rules.reserve(glossary.size());
    for (const auto& [k, v] : glossary) {
        const std::string sk = util::trim_ascii(k);
        const std::string sv = util::trim_ascii(v);
        if (!sk.empty() && !sv.empty() && sk != sv) {
            rules.emplace_back(sk, sv);
        }
    }
    if (rules.empty()) return text;

    std::sort(rules.begin(), rules.end(), [](const auto& a, const auto& b) {
        return a.first.size() > b.first.size();
    });

    std::string out = text;
    for (const auto& [src, tgt] : rules) {
        const bool ascii_word = is_pure_ascii_alnum_term(src);
        const size_t src_in_tgt = tgt.find(src);

        size_t pos = 0;
        while ((pos = out.find(src, pos)) != std::string::npos) {
            // Word boundary check for pure ASCII terms (prevents corrupting substrings)
            if (ascii_word) {
                const bool left_ok = (pos == 0) ||
                    !is_ascii_word_char(static_cast<unsigned char>(out[pos - 1]));
                const size_t after = pos + src.size();
                const bool right_ok = (after >= out.size()) ||
                    !is_ascii_word_char(static_cast<unsigned char>(out[after]));
                if (!left_ok || !right_ok) {
                    pos += src.size();
                    continue;
                }
            }

            // Avoid double-replacing when `src` is a substring of `tgt` already present at this position
            if (src_in_tgt != std::string::npos && pos >= src_in_tgt) {
                const size_t tgt_start = pos - src_in_tgt;
                if (tgt_start + tgt.size() <= out.size() &&
                    out.compare(tgt_start, tgt.size(), tgt) == 0) {
                    pos = tgt_start + tgt.size();
                    continue;
                }
            }

            out.replace(pos, src.size(), tgt);
            pos += tgt.size();
        }
    }

    return out;
}

std::string ComicTranslator::encode_rgb_for_vision(
    const uint8_t* rgb_data,
    int width,
    int height,
    int max_side,
    int jpeg_quality) {
    if (!rgb_data || width <= 0 || height <= 0) {
        throw std::invalid_argument("Invalid RGB image buffer for vision encoding.");
    }

    const int clamped_max = clamp_i(max_side, 256, 2048);
    const int clamped_q = clamp_i(jpeg_quality, 50, 98);
    const int longest = std::max(width, height);

    int out_w = width;
    int out_h = height;
    std::vector<uint8_t> resized_buf;
    const uint8_t* encode_ptr = rgb_data;

    if (longest > clamped_max) {
        const double scale = static_cast<double>(clamped_max) / static_cast<double>(longest);
        out_w = std::max(1, static_cast<int>(std::llround(width * scale)));
        out_h = std::max(1, static_cast<int>(std::llround(height * scale)));
        resized_buf = resize_rgb_bilinear(rgb_data, width, height, out_w, out_h);
        encode_ptr = resized_buf.data();
    }

    std::vector<uint8_t> jpg_bytes;
    jpg_bytes.reserve(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) / 4ULL + 4096ULL);
    const int ok = stbi_write_jpg_to_func(
        stbi_write_vec_cb,
        &jpg_bytes,
        out_w,
        out_h,
        3,
        encode_ptr,
        clamped_q);
    if (!ok || jpg_bytes.empty()) {
        throw std::runtime_error("Failed to encode page image to JPEG for Vision LLM.");
    }

    return "data:image/jpeg;base64," + base64_encode_bytes(jpg_bytes.data(), jpg_bytes.size());
}

std::string ComicTranslator::encode_bytes_for_vision(
    const uint8_t* image_bytes,
    size_t num_bytes,
    int max_side,
    int jpeg_quality) {
    if (!image_bytes || num_bytes == 0) {
        throw std::invalid_argument("Empty image buffer for vision encoding.");
    }
    int w = 0;
    int h = 0;
    int comp = 0;
    StbiPtr pixels(stbi_load_from_memory(
        image_bytes,
        static_cast<int>(num_bytes),
        &w,
        &h,
        &comp,
        3));
    if (!pixels || w <= 0 || h <= 0) {
        throw std::invalid_argument("Failed to decode image bytes for Vision LLM.");
    }
    return encode_rgb_for_vision(pixels.get(), w, h, max_side, jpeg_quality);
}

// -----------------------------------------------------------------------------
// ComicTranslator Instance Methods
// -----------------------------------------------------------------------------

ComicTranslator::ComicTranslator(const TranslatorConfig& config)
    : config_(config) {
    config_.provider = normalize_provider_id(config_.provider);
    spec_ = &get_provider_spec(config_.provider);
    config_.base_url = normalize_provider_base_url(config_.provider, config_.base_url);
    config_.api_key = resolve_provider_api_key(config_.provider, config_.api_key);
    config_.preferred_model = util::trim_ascii(config_.preferred_model);
    if (config_.preferred_model.empty()) {
        config_.preferred_model = spec_->default_model;
    }
    config_.temperature = clamp_d(config_.temperature, 0.0, 2.0);
    if (config_.top_p.has_value()) {
        config_.top_p = clamp_d(*config_.top_p, 0.0, 1.0);
    }
    if (config_.top_k.has_value()) {
        config_.top_k = clamp_i(*config_.top_k, 0, 500);
    }
    config_.max_tokens = clamp_i(config_.max_tokens, 64, 32768);
    if (config_.frequency_penalty.has_value()) {
        config_.frequency_penalty = clamp_d(*config_.frequency_penalty, -2.0, 2.0);
    }
    config_.reasoning_effort = normalize_reasoning_effort(config_.reasoning_effort);
    config_.translation_tone = normalize_translation_tone(config_.translation_tone);
    config_.vision_max_side = clamp_i(config_.vision_max_side, 256, 2048);
    config_.custom_instructions = util::trim_ascii(config_.custom_instructions);
    config_.timeout_seconds = clamp_d(config_.timeout_seconds, 5.0, 300.0);
}

std::string ComicTranslator::resolve_model(bool force_refresh) {
    if (resolved_model_.has_value() && !force_refresh) {
        return *resolved_model_;
    }
    const std::string resolved = resolve_provider_model(
        config_.provider,
        config_.preferred_model,
        config_.base_url,
        config_.api_key,
        std::min(10.0, config_.timeout_seconds));
    resolved_model_ = resolved;
    return resolved;
}

void ComicTranslator::clear_project_conversation(const std::string& project_id) {
    {
        std::lock_guard<std::mutex> lock(g_conversation_mutex);
        if (project_id.empty()) {
            g_project_conversations.clear();
        } else {
            g_project_conversations.erase(project_id);
        }
    }
    if (is_persistable_project_id(project_id)) {
        const std::filesystem::path file_path = conversation_file_path(project_id);
        if (!file_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(file_path, ec);
        }
    }
}

std::pair<std::string, bool> ComicTranslator::call_anthropic_messages(
    const std::string& model_id,
    const std::string& system_prompt,
    const std::string& user_payload,
    double temperature,
    std::optional<double> top_p,
    std::optional<int> top_k,
    int max_tokens,
    const std::string& reasoning_effort,
    const std::optional<std::string>& page_image_data_uri,
    const std::vector<ConversationMessage>& history) const {
    if (config_.api_key.empty()) {
        throw ProviderConnectionError("API key is required for Anthropic (Claude).");
    }
    if (config_.base_url.empty()) {
        throw ProviderConnectionError("Base URL is required for Anthropic (Claude).");
    }

    const std::string messages_url = config_.base_url + "/messages";
    const std::vector<std::pair<std::string, std::string>> headers = {
        {"x-api-key", config_.api_key},
        {"anthropic-version", kDefaultAnthropicVersion},
        {"Content-Type", "application/json"},
        {"Accept", "application/json"},
    };

    const json text_content = json::array({
        {{"type", "text"}, {"text", user_payload}},
    });

    std::optional<json> vision_content;
    if (page_image_data_uri.has_value() && !page_image_data_uri->empty()) {
        if (auto parsed_uri = parse_image_data_uri(*page_image_data_uri)) {
            vision_content = json::array({
                {
                    {"type", "image"},
                    {"source", {
                        {"type", "base64"},
                        {"media_type", parsed_uri->first},
                        {"data", parsed_uri->second},
                    }},
                },
                {{"type", "text"}, {"text", user_payload}},
            });
        }
    }

    auto thinking_budget_for = [](const std::string& eff) -> int {
        if (eff == "low") return 1024;
        if (eff == "medium") return 4096;
        if (eff == "high") return 8192;
        return 0;
    };

    auto post_payload = [&](
        const json& content_blocks,
        bool include_thinking,
        bool include_optional_sampling) -> HttpResponse {
        const int budget = include_thinking ? thinking_budget_for(reasoning_effort) : 0;
        const int eff_max_tokens = (budget > 0) ? std::max(max_tokens, budget + 1024) : max_tokens;

        json messages_arr = json::array();
        for (const auto& h : history) {
            if (!h.content.empty()) {
                messages_arr.push_back({{"role", h.role}, {"content", h.content}});
            }
        }
        messages_arr.push_back({{"role", "user"}, {"content", content_blocks}});

        json body = {
            {"model", model_id},
            {"max_tokens", eff_max_tokens},
            {"system", system_prompt},
            {"messages", std::move(messages_arr)},
        };

        if (budget > 0) {
            body["thinking"] = {{"type", "enabled"}, {"budget_tokens", budget}};
        } else {
            body["temperature"] = temperature;
            if (include_optional_sampling) {
                if (top_k.has_value() && *top_k > 0) {
                    body["top_k"] = *top_k;
                } else if (top_p.has_value()) {
                    body["top_p"] = *top_p;
                }
            }
        }

        const HttpResponse resp = perform_http_request(
            "POST", messages_url, headers, safe_json_dump(body), config_.timeout_seconds);
        if (resp.transport_error) {
            if (resp.timed_out) {
                std::ostringstream oss;
                oss << "Anthropic request to " << messages_url << " timed out after "
                    << config_.timeout_seconds << "s.";
                throw ProviderConnectionError(oss.str());
            }
            throw ProviderConnectionError(
                "Failed to reach Anthropic API at " + messages_url + ": " + resp.error_message);
        }
        return resp;
    };

    auto run_with_fallbacks = [&](const json& content_blocks) -> HttpResponse {
        const std::array<std::pair<bool, bool>, 3> attempts = {{
            {reasoning_effort != "off", true},
            {false, true},
            {false, false},
        }};
        std::vector<std::pair<bool, bool>> seen;
        HttpResponse last;
        for (const auto& cfg_pair : attempts) {
            if (std::find(seen.begin(), seen.end(), cfg_pair) != seen.end()) {
                continue;
            }
            seen.push_back(cfg_pair);
            last = post_payload(content_blocks, cfg_pair.first, cfg_pair.second);
            if (last.status_code != 400) {
                return last;
            }
        }
        return last;
    };

    bool vision_used = false;
    HttpResponse resp;
    if (vision_content.has_value()) {
        resp = run_with_fallbacks(*vision_content);
        if (resp.status_code == 400) {
            resp = run_with_fallbacks(text_content);
            vision_used = false;
        } else {
            vision_used = (resp.status_code < 400);
        }
    } else {
        resp = run_with_fallbacks(text_content);
    }

    if (resp.status_code == 401 || resp.status_code == 403) {
        throw ProviderConnectionError(
            "Anthropic authentication failed (HTTP " + std::to_string(resp.status_code) + "): " +
            extract_http_error_detail(resp));
    }
    if (resp.status_code >= 400) {
        throw ProviderTranslationError(
            "Anthropic returned HTTP " + std::to_string(resp.status_code) + ": " +
            extract_http_error_detail(resp));
    }

    const json payload = json::parse(resp.body, nullptr, false);
    if (payload.is_discarded() || !payload.is_object()) {
        throw ProviderTranslationError("Anthropic returned unexpected or non-JSON response payload.");
    }
    if (!payload.contains("content") || !payload["content"].is_array()) {
        throw ProviderTranslationError("Anthropic returned empty content array.");
    }

    std::string combined;
    for (const auto& part : payload["content"]) {
        if (!part.is_object()) continue;
        if (part.value("type", std::string("")) == "text" &&
            part.contains("text") && part["text"].is_string()) {
            const std::string t = util::trim_ascii(part["text"].get<std::string>());
            if (!t.empty()) {
                if (!combined.empty()) combined += "\n";
                combined += t;
            }
        }
    }

    last_call_usage_ = parse_and_record_llm_usage(payload, spec_->id, model_id, 0);
    return {combined, vision_used};
}

std::pair<std::string, bool> ComicTranslator::call_openai_chat_completion(
    const std::string& model_id,
    const std::string& system_prompt,
    const std::string& user_payload,
    double temperature,
    std::optional<double> top_p,
    std::optional<int> top_k,
    int max_tokens,
    std::optional<double> frequency_penalty,
    const std::string& reasoning_effort,
    const std::optional<std::string>& page_image_data_uri,
    const std::vector<ConversationMessage>& history) const {
    if (config_.base_url.empty()) {
        throw ProviderConnectionError("Provider '" + config_.provider + "' is missing a valid Base URL.");
    }
    if (spec_->requires_api_key && config_.api_key.empty()) {
        throw ProviderConnectionError("API key is required for " + spec_->name + ".");
    }

    const std::string completions_url = config_.base_url + "/chat/completions";
    std::vector<std::pair<std::string, std::string>> headers = {
        {"Content-Type", "application/json"},
        {"Accept", "application/json"},
    };
    for (const auto& kv : spec_->extra_headers) {
        headers.push_back(kv);
    }
    if (!config_.api_key.empty()) {
        headers.emplace_back("Authorization", "Bearer " + config_.api_key);
    }

    json text_messages = json::array();
    text_messages.push_back({{"role", "system"}, {"content", system_prompt}});
    for (const auto& h : history) {
        if (!h.content.empty()) {
            text_messages.push_back({{"role", h.role}, {"content", h.content}});
        }
    }
    text_messages.push_back({{"role", "user"}, {"content", user_payload}});

    std::optional<json> vision_messages;
    if (page_image_data_uri.has_value() && !page_image_data_uri->empty()) {
        json vm = json::array();
        vm.push_back({{"role", "system"}, {"content", system_prompt}});
        for (const auto& h : history) {
            if (!h.content.empty()) {
                vm.push_back({{"role", h.role}, {"content", h.content}});
            }
        }
        vm.push_back({
            {"role", "user"},
            {"content", json::array({
                {{"type", "text"}, {"text", user_payload}},
                {{"type", "image_url"}, {"image_url", {{"url", *page_image_data_uri}}}},
            })},
        });
        vision_messages = std::move(vm);
    }

    const std::string openai_effort = (reasoning_effort == "off") ? "none" : reasoning_effort;
    const bool is_local_oai = (config_.provider == "lmstudio" || config_.provider == "ollama");
    const bool want_no_think_kwarg = is_local_oai && (config_.strip_thinking || reasoning_effort == "off");

    auto send_body = [&](const json& body) -> HttpResponse {
        const HttpResponse resp = perform_http_request(
            "POST", completions_url, headers, safe_json_dump(body), config_.timeout_seconds);
        if (resp.transport_error) {
            if (resp.timed_out) {
                std::ostringstream oss;
                oss << spec_->name << " request to " << config_.base_url
                    << " timed out after " << config_.timeout_seconds << "s.";
                throw ProviderConnectionError(oss.str());
            }
            std::string hint;
            if (config_.provider == "lmstudio") {
                hint = "Make sure LM Studio is running and listening on port 1234.";
            } else if (config_.provider == "ollama") {
                hint = "Make sure Ollama is running locally.";
            } else {
                hint = "Verify Base URL and network connectivity (" + config_.base_url + ").";
            }
            throw ProviderConnectionError(
                "Failed to reach " + spec_->name + " at " + config_.base_url + ". " + hint);
        }
        return resp;
    };

    // Helper: optionally send local `chat_template_kwargs: { enable_thinking: false }` with
    // automatic 1-time fallback retry WITHOUT that field if server returns HTTP 400 or 422.
    auto send_with_optional_no_think = [&](json body) -> HttpResponse {
        if (want_no_think_kwarg) {
            json with_kwargs = body;
            with_kwargs["chat_template_kwargs"] = {{"enable_thinking", false}};
            HttpResponse resp = send_body(with_kwargs);
            if (resp.status_code != 400 && resp.status_code != 422) {
                return resp;
            }
        }
        return send_body(body);
    };

    auto try_messages = [&](const json& messages) -> HttpResponse {
        // Attempt 1: Full structured schema + sampling + reasoning_effort + top_k + frequency_penalty
        {
            json body = {
                {"model", model_id},
                {"messages", messages},
                {"response_format", spec_->supports_json_schema
                                        ? comic_translation_json_schema()
                                        : json({{"type", "json_object"}})},
                {"temperature", temperature},
                {"max_tokens", max_tokens},
            };
            if (top_p.has_value()) {
                body["top_p"] = *top_p;
            }
            if (spec_->supports_top_k && top_k.has_value() && *top_k > 0) {
                body["top_k"] = *top_k;
            }
            if (spec_->supports_frequency_penalty && frequency_penalty.has_value()) {
                body["frequency_penalty"] = *frequency_penalty;
            }
            if (spec_->supports_reasoning_effort) {
                body["reasoning_effort"] = openai_effort;
            }

            HttpResponse resp = send_with_optional_no_think(std::move(body));
            if (resp.status_code != 400 && resp.status_code != 422) {
                return resp;
            }
        }

        // Attempt 2: Preserve strict JSON schema without optional reasoning_effort / top_k / frequency_penalty
        if (spec_->supports_json_schema) {
            json body = {
                {"model", model_id},
                {"messages", messages},
                {"response_format", comic_translation_json_schema()},
                {"temperature", temperature},
                {"max_tokens", max_tokens},
            };
            if (top_p.has_value()) {
                body["top_p"] = *top_p;
            }
            HttpResponse resp = send_with_optional_no_think(std::move(body));
            if (resp.status_code != 400 && resp.status_code != 422) {
                return resp;
            }
        }

        // Attempt 3: `json_object` + basic sampling
        {
            json body = {
                {"model", model_id},
                {"messages", messages},
                {"response_format", {{"type", "json_object"}}},
                {"temperature", temperature},
                {"max_tokens", max_tokens},
            };
            if (top_p.has_value()) {
                body["top_p"] = *top_p;
            }
            HttpResponse resp = send_with_optional_no_think(std::move(body));
            if (resp.status_code != 400 && resp.status_code != 422) {
                return resp;
            }
        }

        // Attempt 4: Plain chat completion with basic temperature + max_tokens
        {
            json body = {
                {"model", model_id},
                {"messages", messages},
                {"temperature", temperature},
                {"max_tokens", max_tokens},
            };
            HttpResponse resp = send_with_optional_no_think(std::move(body));
            if (resp.status_code != 400 && resp.status_code != 422) {
                return resp;
            }
        }

        // Attempt 5: Reasoning models (e.g. OpenAI o1/o3/o4) that require `max_completion_tokens`
        {
            json body = {
                {"model", model_id},
                {"messages", messages},
                {"max_completion_tokens", max_tokens},
            };
            return send_body(body);
        }
    };

    bool vision_used = false;
    HttpResponse resp;
    if (vision_messages.has_value()) {
        resp = try_messages(*vision_messages);
        if (resp.status_code == 400) {
            // Graceful fallback to text-only if the active model rejects multimodal payloads
            resp = try_messages(text_messages);
            vision_used = false;
        } else {
            vision_used = (resp.status_code < 400);
        }
    } else {
        resp = try_messages(text_messages);
        vision_used = false;
    }

    if (resp.status_code == 401 || resp.status_code == 403) {
        throw ProviderConnectionError(
            "Authentication failed for " + spec_->name + " (" + config_.base_url + "): " +
            extract_http_error_detail(resp));
    }
    if (resp.status_code >= 400) {
        throw ProviderTranslationError(
            spec_->name + " returned HTTP " + std::to_string(resp.status_code) + ": " +
            extract_http_error_detail(resp));
    }

    const json payload = json::parse(resp.body, nullptr, false);
    if (payload.is_discarded() || !payload.is_object()) {
        throw ProviderTranslationError(
            spec_->name + " returned non-JSON chat completion response.");
    }
    last_call_usage_ = parse_and_record_llm_usage(payload, spec_->id, model_id, 0);
    if (!payload.contains("choices") || !payload["choices"].is_array() ||
        payload["choices"].empty()) {
        throw ProviderTranslationError(
            spec_->name + " returned an empty choices array.");
    }

    const auto& first_choice = payload["choices"][0];
    std::string content_str;
    if (first_choice.is_object() && first_choice.contains("message") &&
        first_choice["message"].is_object()) {
        const auto& msg = first_choice["message"];
        if (msg.contains("content")) {
            if (msg["content"].is_string()) {
                content_str = util::trim_ascii(msg["content"].get<std::string>());
            } else if (msg["content"].is_array()) {
                for (const auto& part : msg["content"]) {
                    if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                        const std::string t = util::trim_ascii(part["text"].get<std::string>());
                        if (!t.empty()) {
                            if (!content_str.empty()) content_str += "\n";
                            content_str += t;
                        }
                    }
                }
            }
        }
        if (content_str.empty()) {
            for (const char* rk : {"reasoning_content", "reasoning"}) {
                if (msg.contains(rk) && msg[rk].is_string()) {
                    const std::string r = util::trim_ascii(msg[rk].get<std::string>());
                    if (!r.empty()) {
                        content_str = r;
                        break;
                    }
                }
            }
        }
    }

    return {content_str, vision_used};
}

std::string ComicTranslator::compact_conversation_history(
    const std::string& model_id,
    const std::string& existing_summary,
    const std::vector<ConversationMessage>& older_turns) const {
    if (older_turns.empty()) return existing_summary;

    const std::string compact_sys =
        "You are a manga/comic translation continuity editor. "
        "Merge the prior summary (if any) and the older dialogue turns into a concise, factual "
        "continuity glossary with EXACTLY these 3 markdown sections:\n"
        "## Characters\n(CUMULATIVE: preserve all recurring character names, genders, pronouns, speech register, and relationships)\n"
        "## Terms\n(CUMULATIVE: preserve all established names, honorifics, locations, organizations, and special terms)\n"
        "## Story\n(ROLLING WINDOW: concise bullet points of the most recent key events so far)\n"
        "Keep ## Characters and ## Terms cumulative (do not drop recurring names/terms) while keeping ## Story compact. "
        "No thinking tags or extra commentary.";

    std::ostringstream oss;
    if (!existing_summary.empty()) {
        oss << "Existing Summary:\n" << existing_summary << "\n\n";
    }
    oss << "Older Turns to Compact:\n";
    for (const auto& m : older_turns) {
        oss << "[" << m.role << "] " << strip_base64_data_uris(m.content).substr(0, 600) << "\n";
    }

    try {
        std::string raw;
        if (spec_->protocol == "anthropic") {
            std::tie(raw, std::ignore) = call_anthropic_messages(
                model_id, compact_sys, oss.str(), 0.1, std::nullopt, std::nullopt, 768, "off", std::nullopt, {});
        } else {
            // Plain text completion (no JSON schema) for markdown 3-section summary
            const std::string completions_url = config_.base_url + "/chat/completions";
            std::vector<std::pair<std::string, std::string>> headers = {
                {"Content-Type", "application/json"},
                {"Accept", "application/json"},
            };
            for (const auto& kv : spec_->extra_headers) headers.push_back(kv);
            if (!config_.api_key.empty()) {
                headers.emplace_back("Authorization", "Bearer " + config_.api_key);
            }
            const json body = {
                {"model", model_id},
                {"messages", json::array({
                    {{"role", "system"}, {"content", compact_sys}},
                    {{"role", "user"}, {"content", oss.str()}},
                })},
                {"temperature", 0.1},
                {"max_tokens", 768},
            };
            const HttpResponse resp = perform_http_request(
                "POST", completions_url, headers, safe_json_dump(body), std::min(30.0, config_.timeout_seconds));
            if (!resp.transport_error && resp.status_code >= 200 && resp.status_code < 300) {
                const json p = json::parse(resp.body, nullptr, false);
                if (!p.is_discarded() && p.is_object() && p.contains("choices") &&
                    p["choices"].is_array() && !p["choices"].empty() &&
                    p["choices"][0].contains("message") && p["choices"][0]["message"].contains("content") &&
                    p["choices"][0]["message"]["content"].is_string()) {
                    raw = p["choices"][0]["message"]["content"].get<std::string>();
                }
            }
        }
        const std::string cleaned = util::trim_ascii(strip_thinking_tags(strip_base64_data_uris(raw)));
        if (find_icase(cleaned, "## Characters") != std::string::npos &&
            find_icase(cleaned, "## Terms") != std::string::npos &&
            find_icase(cleaned, "## Story") != std::string::npos) {
            return cleaned;
        }
    } catch (...) {
        // Fall through to deterministic 3-section fallback
    }
    return {};
}

PageTranslationResult ComicTranslator::translate_blocks(
    const std::vector<DialogueBlockInput>& blocks,
    const TranslateRequestOptions& options) {
    const std::string src_lang = normalize_source_language(options.source_lang);
    const std::string tgt_lang = normalize_target_language(options.target_lang);

    std::vector<DialogueBlockInput> normalized_blocks;
    normalized_blocks.reserve(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
        std::string bid = util::trim_ascii(blocks[i].id);
        if (bid.empty()) {
            char buf[32]{};
            std::snprintf(buf, sizeof(buf), "bubble_%03zu", i + 1);
            bid = buf;
        }
        DialogueBlockInput nb;
        nb.id = std::move(bid);
        nb.source_text = collapse_whitespace(blocks[i].source_text);
        nb.bubble_class = util::trim_ascii(blocks[i].bubble_class);
        nb.panel_id = blocks[i].panel_id;
        normalized_blocks.push_back(std::move(nb));
    }

    // Graceful non-fatal handling when active_provider == "none"
    if (config_.provider == "none") {
        PageTranslationResult none_res;
        none_res.status = "provider_not_configured";
        none_res.provider = "none";
        none_res.model = "";
        none_res.source_language = src_lang;
        none_res.target_language = tgt_lang;
        none_res.vision_used = false;
        none_res.reasoning_effort = "off";
        none_res.dialogues.reserve(normalized_blocks.size());
        for (const auto& b : normalized_blocks) {
            none_res.translations[b.id] = b.source_text;
            none_res.dialogues.push_back({b.id, b.source_text, b.source_text});
        }
        return none_res;
    }

    const std::string model_id = resolve_model();

    const std::string eff_reasoning = options.reasoning_effort.has_value()
        ? normalize_reasoning_effort(*options.reasoning_effort)
        : config_.reasoning_effort;
    const double eff_temp = options.temperature.has_value()
        ? clamp_d(*options.temperature, 0.0, 2.0)
        : config_.temperature;
    const std::optional<double> eff_top_p = options.top_p.has_value()
        ? std::optional<double>(clamp_d(*options.top_p, 0.0, 1.0))
        : config_.top_p;
    const std::optional<int> eff_top_k = options.top_k.has_value()
        ? std::optional<int>(clamp_i(*options.top_k, 0, 500))
        : config_.top_k;
    const int eff_max_tokens = options.max_tokens.has_value()
        ? clamp_i(*options.max_tokens, 64, 32768)
        : config_.max_tokens;
    const std::optional<double> eff_freq_pen = options.frequency_penalty.has_value()
        ? std::optional<double>(clamp_d(*options.frequency_penalty, -2.0, 2.0))
        : config_.frequency_penalty;
    const bool eff_use_vision = options.use_vision.value_or(config_.use_vision);

    PageTranslationResult result;
    result.status = "ok";
    result.provider = config_.provider;
    result.model = model_id;
    result.source_language = src_lang;
    result.target_language = tgt_lang;
    result.vision_used = false;
    result.reasoning_effort = eff_reasoning;

    if (normalized_blocks.empty()) {
        return result;
    }

    std::vector<DialogueBlockInput> non_empty_blocks;
    for (const auto& b : normalized_blocks) {
        if (!b.source_text.empty()) {
            non_empty_blocks.push_back(b);
        }
    }
    if (non_empty_blocks.empty()) {
        for (const auto& b : normalized_blocks) {
            result.translations[b.id] = "";
            result.dialogues.push_back({b.id, "", ""});
        }
        return result;
    }

    // Merge instance-level glossary with per-request glossary overrides
    std::map<std::string, std::string> merged_glossary = config_.glossary;
    if (options.glossary.has_value()) {
        for (const auto& [k, v] : *options.glossary) {
            const std::string sk = util::trim_ascii(k);
            const std::string sv = util::trim_ascii(v);
            if (!sk.empty() && !sv.empty()) {
                merged_glossary[sk] = sv;
            }
        }
    }

    const std::string eff_instructions = options.custom_instructions.has_value()
        ? util::trim_ascii(*options.custom_instructions)
        : config_.custom_instructions;
    const std::string eff_tone = options.translation_tone.has_value()
        ? normalize_translation_tone(*options.translation_tone)
        : config_.translation_tone;
    const std::string eff_honorifics = options.honorifics_policy.has_value()
        ? normalize_honorifics_policy(*options.honorifics_policy)
        : config_.honorifics_policy;

    int request_max_tokens = eff_max_tokens;
    if (spec_->is_local && eff_reasoning == "off") {
        size_t total_src_bytes = 0;
        for (const auto& b : non_empty_blocks) {
            total_src_bytes += b.source_text.size();
        }
        const int tight_budget = clamp_i(
            static_cast<int>(std::max(non_empty_blocks.size() * 64ULL, total_src_bytes * 2ULL)) + 256,
            256,
            3072);
        request_max_tokens = std::min(request_max_tokens, tight_budget);
    }

    std::optional<std::string> resolved_image_uri;
    if (eff_use_vision && options.page_image_data_uri.has_value() &&
        !util::trim_ascii(*options.page_image_data_uri).empty()) {
        resolved_image_uri = util::trim_ascii(*options.page_image_data_uri);
    }

    // Keep `role: "system"` 100% byte-for-byte static across pages (empty dynamic glossary here;
    // active-page glossary matches are injected cleanly in `role: "user"` via Aho-Corasick + Fuzzy Levenshtein)
    // so LM Studio / llama.cpp achieves 100% KV-Cache prefix reuse.
    static const std::map<std::string, std::string> kEmptySystemGlossary;
    const std::string base_system_prompt = build_system_prompt(
        src_lang,
        tgt_lang,
        eff_reasoning,
        eff_instructions,
        kEmptySystemGlossary,
        resolved_image_uri.has_value(),
        eff_tone,
        eff_honorifics);

    // Load per-project Conversation history (lazy-loading from disk on RAM cache miss)
    const std::string conv_key = util::trim_ascii(options.project_id).empty()
        ? std::string("default")
        : util::trim_ascii(options.project_id);

    std::vector<ConversationMessage> history_msgs;
    std::string compacted_summary;
    std::vector<std::string> story_chunks;
    std::optional<StoredConversationTurn> prev_turn;
    if (options.use_history) {
        bool cache_miss = false;
        {
            std::lock_guard<std::mutex> lock(g_conversation_mutex);
            cache_miss = (g_project_conversations.find(conv_key) == g_project_conversations.end());
        }
        if (cache_miss && is_persistable_project_id(conv_key)) {
            ProjectConversationState disk_state;
            if (load_conversation_from_disk(conv_key, disk_state)) {
                std::lock_guard<std::mutex> lock(g_conversation_mutex);
                if (g_project_conversations.find(conv_key) == g_project_conversations.end()) {
                    g_project_conversations[conv_key] = std::move(disk_state);
                }
            }
        }
        std::lock_guard<std::mutex> lock(g_conversation_mutex);
        const auto it = g_project_conversations.find(conv_key);
        if (it != g_project_conversations.end()) {
            compacted_summary = it->second.compacted_summary;
            story_chunks = it->second.story_chunks;
            for (const auto& t : it->second.turns) {
                if (!t.user_text.empty() && !t.assistant_text.empty()) {
                    history_msgs.push_back({"user", t.user_text});
                    history_msgs.push_back({"assistant", t.assistant_text});
                }
            }
            if (!it->second.turns.empty()) {
                prev_turn = it->second.turns.back();
            }
        }
    }

    // Compact indexed payload `{"0": "...", "1": "..."}` avoids echoing source text.
    json compact_lines = json::object();
    std::vector<DialogueBlockInput> compact_blocks;
    compact_blocks.reserve(non_empty_blocks.size());
    std::string active_page_ocr_concat;
    for (size_t i = 0; i < non_empty_blocks.size(); ++i) {
        const std::string idx_key = std::to_string(i);
        const std::string prefix = format_bubble_semantic_prefix(
            non_empty_blocks[i].bubble_class,
            non_empty_blocks[i].panel_id,
            non_empty_blocks[i].speaker_id);
        compact_lines[idx_key] = prefix + non_empty_blocks[i].source_text;
        if (!active_page_ocr_concat.empty()) active_page_ocr_concat.push_back('\n');
        active_page_ocr_concat.append(non_empty_blocks[i].source_text);
        DialogueBlockInput cb;
        cb.id = idx_key;
        cb.source_text = non_empty_blocks[i].source_text;
        cb.bubble_class = non_empty_blocks[i].bubble_class;
        cb.panel_id = non_empty_blocks[i].panel_id;
        cb.speaker_id = non_empty_blocks[i].speaker_id;
        compact_blocks.push_back(std::move(cb));
    }
    const std::string user_payload = safe_json_dump(compact_lines);

    // #5: Inject ONLY active-page Aho-Corasick + Fuzzy Levenshtein glossary matches &
    //     top-3 Okapi BM25 story memory chunks inside `role: "user"` (preserving 100% static system prompt).
    std::ostringstream user_ctx_oss;
    if (!merged_glossary.empty()) {
        const auto active_matches = math_nlp::matchActivePageGlossary(
            active_page_ocr_concat, merged_glossary, 0.25f);
        if (!active_matches.empty()) {
            user_ctx_oss << "[Active Page Glossary]\n";
            for (const auto& [src_term, tgt_term] : active_matches) {
                user_ctx_oss << "- " << src_term << " => " << tgt_term << "\n";
            }
            user_ctx_oss << "\n";
        }
    }
    if (!compacted_summary.empty()) {
        user_ctx_oss << "### Continuity Glossary & Story Context:\n" << compacted_summary << "\n\n";
    }
    if (!story_chunks.empty()) {
        const auto bm25_hits = math_nlp::retrieveTopBm25Chunks(
            active_page_ocr_concat, story_chunks, 3, 1.5f, 0.75f);
        if (!bm25_hits.empty()) {
            user_ctx_oss << "### Relevant Earlier Chapter Memory (BM25):\n";
            for (const auto& chunk_text : bm25_hits) {
                user_ctx_oss << "- " << chunk_text << "\n";
            }
            user_ctx_oss << "\n";
        }
    }
    const std::string user_ctx_prefix = user_ctx_oss.str();
    const std::string user_payload_with_ctx = user_ctx_prefix.empty()
        ? user_payload
        : (user_ctx_prefix + user_payload);

    auto invoke_llm = [&](const std::string& sys_prompt,
                          const std::string& usr_payload,
                          const std::vector<ConversationMessage>& hist) -> std::pair<std::string, bool> {
        if (spec_->protocol == "anthropic") {
            return call_anthropic_messages(
                model_id, sys_prompt, usr_payload, eff_temp, eff_top_p, eff_top_k,
                request_max_tokens, eff_reasoning, resolved_image_uri, hist);
        }
        return call_openai_chat_completion(
            model_id, sys_prompt, usr_payload, eff_temp, eff_top_p, eff_top_k,
            request_max_tokens, eff_freq_pen, eff_reasoning, resolved_image_uri, hist);
    };

    auto decode_compact_map = [&](const std::string& raw) -> std::map<std::string, std::string> {
        auto compact_map = extract_and_clean_translations(raw, compact_blocks, config_.strip_thinking);
        std::map<std::string, std::string> mapped;
        for (const auto& b : normalized_blocks) {
            if (b.source_text.empty()) {
                mapped[b.id] = "";
            }
        }
        for (size_t i = 0; i < non_empty_blocks.size(); ++i) {
            const std::string idx_key = std::to_string(i);
            const auto it = compact_map.find(idx_key);
            if (it != compact_map.end() && !it->second.empty()) {
                const std::string cleaned = strip_echoed_semantic_prefix(it->second);
                mapped[non_empty_blocks[i].id] = !cleaned.empty() ? cleaned : non_empty_blocks[i].source_text;
            } else {
                mapped[non_empty_blocks[i].id] = non_empty_blocks[i].source_text;
            }
        }
        return mapped;
    };

    const auto t_llm_start = std::chrono::steady_clock::now();
    auto [raw_output, vision_used] = invoke_llm(base_system_prompt, user_payload_with_ctx, history_msgs);
    const int64_t llm_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_llm_start).count();
    result.usage = last_call_usage_;
    result.usage.elapsed_ms = llm_ms;
    {
        int64_t extra_prompt = 0;
        int64_t extra_comp = 0;
        if (result.usage.prompt_tokens <= 0) {
            const size_t pchars = base_system_prompt.size() + user_payload_with_ctx.size();
            extra_prompt = std::max<int64_t>(1, static_cast<int64_t>(std::llround(static_cast<double>(pchars) / 3.5)));
            result.usage.prompt_tokens = extra_prompt;
        }
        if (result.usage.completion_tokens <= 0 && !raw_output.empty()) {
            extra_comp = std::max<int64_t>(1, static_cast<int64_t>(std::llround(static_cast<double>(raw_output.size()) / 3.5)));
            result.usage.completion_tokens = extra_comp;
        }
        std::lock_guard<std::mutex> lock(g_llm_telemetry.mutex);
        if (!g_llm_telemetry.has_first_request) {
            g_llm_telemetry.first_request_at = std::chrono::steady_clock::now();
            g_llm_telemetry.has_first_request = true;
        }
        g_llm_telemetry.pages_translated += 1;
        g_llm_telemetry.prompt_tokens += extra_prompt;
        g_llm_telemetry.completion_tokens += extra_comp;
        g_llm_telemetry.total_ms += llm_ms;
    }
    auto translation_map = decode_compact_map(raw_output);

    // Echo-Retry: if a small local model repeats >= 2 lines AND >= 50% of translated lines
    // identically from the previous page while source OCR text differs, retry ONCE with empty history.
    if (options.use_history && prev_turn.has_value() && (!history_msgs.empty() || !compacted_summary.empty())) {
        std::unordered_set<std::string> prev_trans_set;
        for (const auto& pt : prev_turn->translated_lines) {
            const std::string cleaned = util::trim_ascii(pt);
            if (!cleaned.empty()) prev_trans_set.insert(cleaned);
        }
        std::unordered_set<std::string> prev_src_set;
        for (const auto& ps : prev_turn->source_lines) {
            const std::string cleaned = util::trim_ascii(ps);
            if (!cleaned.empty()) prev_src_set.insert(cleaned);
        }

        size_t echo_count = 0;
        size_t total_lines = 0;
        for (const auto& b : non_empty_blocks) {
            const auto it = translation_map.find(b.id);
            const std::string trans = (it != translation_map.end()) ? util::trim_ascii(it->second) : "";
            if (trans.empty()) continue;
            ++total_lines;
            const std::string src_clean = util::trim_ascii(b.source_text);
            if (prev_trans_set.count(trans) && !prev_src_set.count(src_clean)) {
                ++echo_count;
            }
        }

        if (echo_count >= 2 && total_lines > 0 &&
            (static_cast<double>(echo_count) / static_cast<double>(total_lines)) >= 0.50) {
            std::tie(raw_output, vision_used) = invoke_llm(base_system_prompt, user_payload, {});
            translation_map = decode_compact_map(raw_output);
            result.echo_retried = true;
        }
    }

    // Target-aware untranslated source-script leak detector & targeted single retry
    {
        auto is_block_leaked = [&](const std::string& src, const std::string& trans) -> bool {
            if (is_pure_punct_or_digits(src)) return false;
            const std::string t = util::trim_ascii(trans);
            if (t.empty()) return true;
            if (contains_unexpected_source_script(t, src_lang, tgt_lang)) return true;
            if (is_non_cjk_target_lang(tgt_lang) && t == util::trim_ascii(src)) return true;
            return false;
        };

        std::vector<size_t> leaked_indices;
        for (size_t i = 0; i < non_empty_blocks.size(); ++i) {
            const auto it = translation_map.find(non_empty_blocks[i].id);
            const std::string trans = (it != translation_map.end()) ? it->second : "";
            if (is_block_leaked(non_empty_blocks[i].source_text, trans)) {
                leaked_indices.push_back(i);
            }
        }

        if (!leaked_indices.empty()) {
            json retry_lines = json::object();
            std::vector<DialogueBlockInput> retry_blocks;
            retry_blocks.reserve(leaked_indices.size());
            for (size_t idx : leaked_indices) {
                const std::string idx_key = std::to_string(idx);
                const std::string prefix = format_bubble_semantic_prefix(
                    non_empty_blocks[idx].bubble_class,
                    non_empty_blocks[idx].panel_id,
                    non_empty_blocks[idx].speaker_id);
                retry_lines[idx_key] = prefix + non_empty_blocks[idx].source_text;
                DialogueBlockInput rb;
                rb.id = idx_key;
                rb.source_text = non_empty_blocks[idx].source_text;
                retry_blocks.push_back(std::move(rb));
            }
            const auto& tgt_spec = get_target_language_spec(tgt_lang);
            const std::string retry_payload =
                "Translate these remaining lines into " + tgt_spec.name + " (" + tgt_spec.native_name +
                "); do NOT output raw source text. Return ONLY compact JSON with exact keys.\n" +
                safe_json_dump(retry_lines);
            try {
                auto [retry_raw, retry_vis] = invoke_llm(base_system_prompt, retry_payload, {});
                (void)retry_vis;
                auto retry_map = extract_and_clean_translations(retry_raw, retry_blocks, config_.strip_thinking);
                for (size_t idx : leaked_indices) {
                    const std::string idx_key = std::to_string(idx);
                    const auto rit = retry_map.find(idx_key);
                    if (rit != retry_map.end() && !rit->second.empty()) {
                        const std::string cleaned = strip_echoed_semantic_prefix(rit->second);
                        if (!cleaned.empty() && !contains_unexpected_source_script(cleaned, src_lang, tgt_lang)) {
                            translation_map[non_empty_blocks[idx].id] = cleaned;
                        }
                    }
                }
            } catch (...) {
                // Keep best-effort initial translations; remaining leaks are recorded below
            }
        }

        // Record any block that still contains unexpected residual source script after retry
        for (const auto& b : non_empty_blocks) {
            if (is_pure_punct_or_digits(b.source_text)) continue;
            const auto it = translation_map.find(b.id);
            const std::string trans = (it != translation_map.end()) ? it->second : "";
            if (contains_unexpected_source_script(trans, src_lang, tgt_lang)) {
                result.leaked_block_ids.push_back(b.id);
            }
        }
    }

    // Deterministic 15-language post-TL kinship & honorifics safety net (before glossary & conversation save)
    if (eff_honorifics != "keep") {
        for (auto& [bid, translated] : translation_map) {
            if (!translated.empty()) {
                translated = enforce_honorifics_policy_postproc(
                    translated, eff_honorifics, tgt_lang, merged_glossary);
            }
        }
    }

    // Apply deterministic post-translation glossary replacement rules if any source terms remain
    if (!merged_glossary.empty()) {
        for (auto& [bid, translated] : translation_map) {
            if (!translated.empty()) {
                translated = apply_glossary_replacements(translated, merged_glossary);
            }
        }
    }

    // #13: Translation Auto-QC via 3-feature Mahalanobis Distance + LLM Refusal Guard
    {
        std::vector<math_nlp::TranslationQcPair> qc_items;
        qc_items.reserve(non_empty_blocks.size());
        for (const auto& b : non_empty_blocks) {
            const auto it = translation_map.find(b.id);
            const std::string trans = (it != translation_map.end()) ? it->second : b.source_text;
            qc_items.push_back({b.id, b.source_text, trans});
        }
        result.anomaly_block_ids = math_nlp::detectTranslationAnomaliesMahalanobis(qc_items, 3.2f);

        static const std::array<const char*, 7> kRefusalPhrases = {
            "i'm sorry",
            "i cannot",
            "i can't fulfill",
            "as an ai",
            "content policy",
            "cannot assist with",
            "cannot translate this",
        };
        std::unordered_set<std::string> anomaly_set(
            result.anomaly_block_ids.begin(), result.anomaly_block_ids.end());
        for (const auto& item : qc_items) {
            const std::string lower = util::to_lower_ascii(item.translated_text);
            bool is_refusal = false;
            for (const char* phrase : kRefusalPhrases) {
                if (lower.find(phrase) != std::string::npos) {
                    is_refusal = true;
                    break;
                }
            }
            if (is_refusal) {
                result.refusal_detected = true;
                if (anomaly_set.insert(item.id).second) {
                    result.anomaly_block_ids.push_back(item.id);
                }
            }
        }
    }

    result.vision_used = vision_used;
    result.translations = translation_map;
    result.dialogues.reserve(normalized_blocks.size());
    std::vector<std::string> cur_src_lines;
    std::vector<std::string> cur_trans_lines;
    cur_src_lines.reserve(non_empty_blocks.size());
    cur_trans_lines.reserve(non_empty_blocks.size());
    for (const auto& b : normalized_blocks) {
        const auto it = translation_map.find(b.id);
        const std::string trans = (it != translation_map.end()) ? it->second : b.source_text;
        result.dialogues.push_back({b.id, b.source_text, trans});
        if (!b.source_text.empty()) {
            cur_src_lines.push_back(b.source_text);
            cur_trans_lines.push_back(trans);
        }
    }

    // Append cleaned turn (base64 images & <think>...</think> stripped) to per-project Conversation,
    // auto-compact older turns into a 3-section summary if needed, and persist atomically to disk.
    // NEVER persist turns containing LLM refusals into conversation history.
    if (options.use_history && !result.refusal_detected) {
        StoredConversationTurn new_turn;
        new_turn.user_text = strip_base64_data_uris(user_payload);
        new_turn.assistant_text = util::trim_ascii(strip_thinking_tags(strip_base64_data_uris(raw_output)));
        new_turn.source_lines = std::move(cur_src_lines);
        new_turn.translated_lines = std::move(cur_trans_lines);

        std::vector<ConversationMessage> to_compact_msgs;
        std::vector<StoredConversationTurn> to_compact_turns;
        std::string existing_sum;
        bool needs_compact = false;
        std::optional<ProjectConversationState> snapshot_to_save;

        {
            std::lock_guard<std::mutex> lock(g_conversation_mutex);
            auto& state = g_project_conversations[conv_key];
            if (!new_turn.assistant_text.empty()) {
                state.turns.push_back(std::move(new_turn));
            }
            size_t total_chars = 0;
            for (const auto& t : state.turns) {
                total_chars += t.user_text.size() + t.assistant_text.size();
            }
            if (state.turns.size() > kCompactionTurnThreshold ||
                (state.turns.size() > kKeepRecentTurns && total_chars > kCompactionCharThreshold)) {
                needs_compact = true;
                existing_sum = state.compacted_summary;
                const size_t keep = std::min(kKeepRecentTurns, state.turns.size());
                const size_t cut = state.turns.size() - keep;
                for (size_t i = 0; i < cut; ++i) {
                    to_compact_msgs.push_back({"user", state.turns[i].user_text});
                    to_compact_msgs.push_back({"assistant", state.turns[i].assistant_text});
                    to_compact_turns.push_back(state.turns[i]);
                }
            } else if (is_persistable_project_id(conv_key)) {
                snapshot_to_save = state;
            }
        }

        if (needs_compact && !to_compact_msgs.empty()) {
            std::string compacted = compact_conversation_history(model_id, existing_sum, to_compact_msgs);
            if (compacted.empty()) {
                compacted = build_fallback_3section_summary(existing_sum, to_compact_turns);
            }
            // #5: Extract a compact story chunk from the compacted batch for Okapi BM25 memory
            std::string new_story_chunk = extract_markdown_section(compacted, "## Story");
            if (new_story_chunk.empty()) {
                std::ostringstream ch_oss;
                int added = 0;
                for (const auto& t : to_compact_turns) {
                    for (const auto& tl : t.translated_lines) {
                        const std::string s = util::trim_ascii(tl);
                        if (!s.empty()) {
                            if (added > 0) ch_oss << " | ";
                            ch_oss << s.substr(0, 96);
                            if (++added >= 6) break;
                        }
                    }
                    if (added >= 6) break;
                }
                new_story_chunk = ch_oss.str();
            }
            std::lock_guard<std::mutex> lock(g_conversation_mutex);
            auto& state = g_project_conversations[conv_key];
            state.compacted_summary = std::move(compacted);
            if (!new_story_chunk.empty()) {
                state.story_chunks.push_back(std::move(new_story_chunk));
                if (state.story_chunks.size() > 64) {
                    state.story_chunks.erase(
                        state.story_chunks.begin(),
                        state.story_chunks.end() - 64);
                }
            }
            if (state.turns.size() > kKeepRecentTurns) {
                state.turns.erase(state.turns.begin(), state.turns.end() - static_cast<std::ptrdiff_t>(kKeepRecentTurns));
            }
            result.history_compacted = true;
            if (is_persistable_project_id(conv_key)) {
                snapshot_to_save = state;
            }
        }

        if (snapshot_to_save.has_value()) {
            save_conversation_to_disk(conv_key, *snapshot_to_save);
        }
    }

    return result;
}

}  // namespace mangaflow::pipeline
