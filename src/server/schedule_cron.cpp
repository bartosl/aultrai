// Recurring scheduled tasks, part 1a (see schedule.h): cron-lite parsing and
// matching on local wall-clock time.
//
// The matcher never calls mktime/localtime: it works on broken-down local time
// fields and a proleptic-Gregorian day number. That keeps the tests independent
// of the machine timezone and makes the DST behaviour explicit: a repeated wall
// time maps to the same slot key (never fires twice), a skipped one is reached
// by the next tick.
#include "server/schedule.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>

namespace aul {

// ---------------------------------------------------------------- calendar --
// Days since 1970-01-01 for a proleptic Gregorian date and back. Pure integer
// arithmetic (era-based civil calendar), no timezone involved.
static long long days_from_civil(int y, int m, int d) {
    y -= m <= 2;
    const long long era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = (unsigned)(y - era * 400);
    const unsigned doy = (unsigned)((153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1);
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + (long long)doe - 719468;
}

static void civil_from_days(long long z, int& y, int& m, int& d) {
    z += 719468;
    const long long era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = (unsigned)(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = (int)(yoe + era * 400);
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    d = (int)(doy - (153 * mp + 2) / 5 + 1);
    m = (int)(mp + (mp < 10 ? 3 : -9));
    y += m <= 2;
}

static int weekday_from_days(long long days) {
    // 1970-01-01 was a Thursday (4) with 0 = Sunday.
    return (int)(((days % 7) + 11) % 7);
}

long long sched_local_epoch(const SchedLocal& t) {
    return days_from_civil(t.year, t.month, t.day) * 86400 + t.hour * 3600 +
           t.minute * 60 + t.second;
}

SchedLocal sched_local_now() {
    using namespace std::chrono;
    const std::time_t t = system_clock::to_time_t(system_clock::now());
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    SchedLocal l;
    l.year = tm.tm_year + 1900;
    l.month = tm.tm_mon + 1;
    l.day = tm.tm_mday;
    l.hour = tm.tm_hour;
    l.minute = tm.tm_min;
    l.second = tm.tm_sec;
    l.weekday = tm.tm_wday;
    return l;
}

std::string sched_local_iso(const SchedLocal& t) {
    char b[40];
    snprintf(b, sizeof(b), "%04d-%02d-%02d %02d:%02d:%02d", t.year, t.month, t.day, t.hour,
             t.minute, t.second);
    return b;
}

bool sched_parse_local(const std::string& s, SchedLocal& out) {
    int y = 0, mo = 0, d = 0, h = 0, mi = 0;
    // "yyyy-mm-dd HH:MM" (also accepts 'T' and seconds after the minutes).
    if (sscanf(s.c_str(), "%4d-%2d-%2d%*1[T ]%2d:%2d", &y, &mo, &d, &h, &mi) != 5) return false;
    if (y < 1970 || y > 3000 || mo < 1 || mo > 12 || d < 1 || d > 31 || h < 0 || h > 23 ||
        mi < 0 || mi > 59)
        return false;
    out = SchedLocal{};
    out.year = y;
    out.month = mo;
    out.day = d;
    out.hour = h;
    out.minute = mi;
    out.weekday = weekday_from_days(days_from_civil(y, mo, d));
    return true;
}

// ------------------------------------------------------------------- cron ---
static bool parse_hhmm(const std::string& s, int& h, int& m) {
    return sscanf(s.c_str(), "%2d:%2d", &h, &m) == 2 && h >= 0 && h <= 23 && m >= 0 && m <= 59 &&
           s.find_first_not_of("0123456789:") == std::string::npos;
}

bool sched_cron_parse(const JV& j, SchedCron& out, std::string* err) {
    auto fail = [&](const char* e) {
        if (err) *err = e;
        return false;
    };
    if (j.type != JV::OBJ) return fail("cron must be a JSON object");
    out = SchedCron{};
    if (const JV* em = j.get("every_minutes")) {
        const int n = (int)em->n(0);
        if (n < 1 || n > 7 * 24 * 60) return fail("cron.every_minutes must be 1..10080");
        out.kind = CronKind::EveryMinutes;
        out.every_minutes = n;
        return true;
    }
    std::string once;
    if (const JV* o = j.get("once")) once = o->s();
    if (once.empty())
        if (const JV* o = j.get("datetime")) once = o->s();
    if (!once.empty()) {
        SchedLocal t;
        if (!sched_parse_local(once, t)) return fail("cron.once must be 'yyyy-mm-dd HH:MM'");
        char b[24];
        snprintf(b, sizeof(b), "%04d-%02d-%02d %02d:%02d", t.year, t.month, t.day, t.hour, t.minute);
        out.kind = CronKind::Once;
        out.once = b;
        out.hour = t.hour;
        out.minute = t.minute;
        return true;
    }
    int h = 0, m = 0;
    const std::string at = j.get("at") ? j.get("at")->s() : "";
    if (!parse_hhmm(at, h, m)) return fail("cron.at must be 'HH:MM'");
    out.kind = CronKind::Daily;
    out.hour = h;
    out.minute = m;
    if (const JV* d = j.get("days")) {
        if (d->type == JV::ARR) {
            for (const JV& e : d->arr) {
                const int v = (int)e.n(-1);
                if (v < 0 || v > 6) return fail("cron.days entries must be 0..6 (0=Sunday)");
                if (std::find(out.days.begin(), out.days.end(), v) == out.days.end())
                    out.days.push_back(v);
            }
        } else if (d->type == JV::STR) {
            if (!d->str.empty() && d->str != "daily" && d->str != "every")
                return fail("cron.days must be an array or \"daily\"");
        } else {
            return fail("cron.days must be an array or \"daily\"");
        }
    }
    return true;
}

JV sched_cron_jv(const SchedCron& c) {
    JV o;
    o.type = JV::OBJ;
    auto str = [](const std::string& s) {
        JV v;
        v.type = JV::STR;
        v.str = s;
        return v;
    };
    auto num = [](double n) {
        JV v;
        v.type = JV::NUM;
        v.num = n;
        return v;
    };
    if (c.kind == CronKind::EveryMinutes) {
        o.obj.emplace_back("kind", str("every"));
        o.obj.emplace_back("every_minutes", num(c.every_minutes));
        return o;
    }
    if (c.kind == CronKind::Once) {
        o.obj.emplace_back("kind", str("once"));
        o.obj.emplace_back("once", str(c.once));
        return o;
    }
    o.obj.emplace_back("kind", str("daily"));
    char b[8];
    snprintf(b, sizeof(b), "%02d:%02d", c.hour, c.minute);
    o.obj.emplace_back("at", str(b));
    JV d;
    d.type = JV::ARR;
    for (int v : c.days) {
        JV e;
        e.type = JV::NUM;
        e.num = v;
        d.arr.push_back(e);
    }
    o.obj.emplace_back("days", std::move(d));
    return o;
}

std::string sched_cron_json(const SchedCron& c) { return jv_json(sched_cron_jv(c)); }

SchedSlot sched_slot(const SchedCron& c, const SchedLocal& now, long long now_epoch) {
    SchedSlot s;
    if (c.kind == CronKind::EveryMinutes) {
        const long long n = (long long)std::max(1, c.every_minutes) * 60;
        const long long slot = now_epoch > 0 ? (now_epoch / n) * n : 0;
        s.wall = slot;
        s.key = "every:" + std::to_string(slot);
        return s;
    }
    if (c.kind == CronKind::Once) {
        SchedLocal want;
        if (!sched_parse_local(c.once, want)) return s;
        const long long w = sched_local_epoch(want);
        if (w > sched_local_epoch(now)) return s;
        s.wall = w;
        s.key = "once:" + c.once;
        return s;
    }
    const long long today = days_from_civil(now.year, now.month, now.day);
    const long long now_tod = now.hour * 3600 + now.minute * 60 + now.second;
    const long long tod = c.hour * 3600 + c.minute * 60;
    for (int back = 0; back <= 7; back++) {
        const long long d = today - back;
        int y = 0, m = 0, dd = 0;
        civil_from_days(d, y, m, dd);
        const int wd = weekday_from_days(d);
        if (!c.days.empty() && std::find(c.days.begin(), c.days.end(), wd) == c.days.end())
            continue;
        if (back == 0 && now_tod < tod) continue;
        SchedLocal cand;
        cand.year = y;
        cand.month = m;
        cand.day = dd;
        cand.hour = c.hour;
        cand.minute = c.minute;
        cand.weekday = wd;
        s.wall = sched_local_epoch(cand);
        char b[32];
        snprintf(b, sizeof(b), "daily:%04d-%02d-%02dT%02d:%02d", y, m, dd, c.hour, c.minute);
        s.key = b;
        return s;
    }
    return s;
}

SlotState sched_slot_state(const SchedSlot& s, long long now_wall, long long prev_wall,
                           int wait_seconds) {
    if (s.key.empty()) return SlotState::NotDue;
    // First tick that sees the slot (also right after a DST jump): due now,
    // even if the wall-clock difference looks bigger than the wait window.
    if (s.wall > prev_wall) return SlotState::Due;
    if (now_wall - s.wall > wait_seconds) return SlotState::Missed;
    return SlotState::Due;
}

} // namespace aul
