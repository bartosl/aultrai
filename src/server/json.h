#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aul {

struct JV {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<JV> arr;
    std::vector<std::pair<std::string, JV>> obj;

    const JV* get(const char* k) const {
        for (auto& kv : obj)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    double n(double d) const { return type == NUM ? num : d; }
    bool flag(bool d) const { return type == BOOL ? b : d; }
    std::string s(const char* d = "") const { return type == STR ? str : std::string(d); }
};

std::string jesc(const std::string& s);
std::string jstr(const std::string& s);
size_t utf8_safe_len(const std::string& s);
std::string utf8_clean(const std::string& s);
bool json_parse(const std::string& text, JV& out);
bool json_parse_full(const std::string& text, JV& out);
std::string trim_ws(const std::string& s);
void jstr_hf(const std::string& s, std::string& out);
void tojson_hf(const JV& v, std::string& out);
std::string tojson_hf_str(const JV& v);
std::string jv_json(const JV& v);
std::string jv_type_str(const JV& v);
std::string jvalue_or_string(const std::string& raw);
}
