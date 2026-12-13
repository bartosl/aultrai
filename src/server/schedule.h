// Recurring scheduled tasks (cron-lite), part 1: trigger parsing/matching and
// the <config_dir>/schedules.json store. The scheduler thread and the chat/tool
// rounds live in sched_run.cpp; the HTTP API in routes_sched.cpp.
#pragma once
#include "server/json.h"
#include <cstdint>
#include <string>
#include <vector>

namespace aul {

enum class CronKind { Daily, EveryMinutes, Once };

// One trigger. Daily = every day (or a weekday set) at HH:MM; EveryMinutes =
// every N minutes; Once = one local date/time.
struct SchedCron {
    CronKind kind = CronKind::Daily;
    int hour = 7, minute = 0;  // Daily / Once time of day
    std::vector<int> days;     // Daily: 0=Sun..6=Sat; empty = every day
    int every_minutes = 60;   // EveryMinutes
    std::string once;         // Once: "yyyy-mm-dd HH:MM" (local)
};

// Broken-down local wall-clock time. The matcher only looks at these fields,
// so it is timezone-independent in tests and a DST jump cannot fire a slot
// twice: a repeated wall time keeps the same slot key, a skipped one is simply
// reached by the next tick.
struct SchedLocal {
    int year = 1970, month = 1, day = 1, hour = 0, minute = 0, second = 0;
    int weekday = 0; // 0=Sunday
};

SchedLocal sched_local_now();
long long sched_local_epoch(const SchedLocal& t); // wall-clock seconds, no TZ
std::string sched_local_iso(const SchedLocal& t);
bool sched_parse_local(const std::string& s, SchedLocal& out); // "yyyy-mm-dd HH:MM"

bool sched_cron_parse(const JV& j, SchedCron& out, std::string* err);
JV sched_cron_jv(const SchedCron& c);
std::string sched_cron_json(const SchedCron& c);

// The most recent trigger at or before `now`. `key` identifies the slot (a task
// fires once per key); `wall` is the slot's wall-clock second (epoch second for
// EveryMinutes) and drives the late/missed policy.
struct SchedSlot {
    std::string key;
    long long wall = 0;
};
SchedSlot sched_slot(const SchedCron& c, const SchedLocal& now, long long now_epoch);

// + Due    : the slot was just reached (slot > prev_wall) or is still inside
//            the wait window (engine busy up to wait_seconds);
// + Missed : the slot is older than wait_seconds;
// + NotDue : no slot yet.
enum class SlotState { NotDue, Due, Missed };
SlotState sched_slot_state(const SchedSlot& s, long long now_wall, long long prev_wall,
                           int wait_seconds);

// ---- store: <config_dir>/schedules.json (AULTRAI_SCHEDULES_PATH override) ---
// One JSON document {"rev":N,"tasks":[...]}. Writes are atomic (tmp + replace)
// and every mutation bumps the revision under one mutex, like profile.json.
std::string schedules_path();
bool schedules_load(std::string& json, uint64_t& rev, std::string* err);
bool schedules_store(const std::string& json, uint64_t expected_rev, uint64_t& new_rev,
                     std::string* err);

// Validated CRUD used by the API and the scheduler thread. Runtime fields
// (last_run/last_status/last_ms/last_slot/last_file) survive an update.
bool schedules_create(const JV& task, std::string& id, uint64_t& rev, std::string* err);
bool schedules_update(const std::string& id, const JV& task, uint64_t expect_rev,
                      uint64_t& rev, std::string* err);
bool schedules_delete(const std::string& id, uint64_t& rev, std::string* err);
bool schedules_get(const std::string& id, JV& task, std::string* err);
bool schedules_patch(const std::string& id, const JV& patch, std::string* err);

// Path-safe id/conv (they become folders under chats/): [A-Za-z0-9_-], max 64.
std::string sched_safe_name(const std::string& s, const std::string& fallback);

} // namespace aul
