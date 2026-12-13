// Unit tests for scheduled tasks: the cron-lite matcher (local wall clock,
// DST-safe slot keys) and the schedules.json store roundtrip.
// No engine, no GPU, no HTTP: included by server_chat_test.cpp --unit-only.
#include "server/json.h"
#include "server/schedule.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace aul;
namespace fs = std::filesystem;

static void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void unset_env(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

static SchedLocal at(const char* s) {
    SchedLocal t;
    sched_parse_local(s, t);
    return t;
}

// json_parse() appends into an existing JV, so every parse gets a fresh value.
static JV pj(const char* s) {
    JV v;
    json_parse_full(s, v);
    return v;
}

void run_sched_tests(int& g_pass, int& g_fail) {
    auto check = [&](bool ok, const std::string& name) {
        if (ok) {
            g_pass++;
            printf("[ OK ] %s\n", name.c_str());
            return;
        }
        g_fail++;
        printf("[FAIL] %s\n", name.c_str());
    };
    // 2026-12-13 is a Sunday; the weekday comes from the calendar math itself.
    check(at("2026-12-13 12:00").weekday == 0, "calendar: 2026-12-13 is Sunday");
    check(sched_local_epoch(at("2026-12-13 00:00")) -
              sched_local_epoch(at("2026-12-12 00:00")) == 86400,
          "calendar: one day is 86400 wall seconds");
    {
        SchedLocal tmp;
        check(!sched_parse_local("garbage", tmp), "calendar: rejects garbage");
        check(sched_parse_local("2026-12-13T07:05", tmp) && tmp.hour == 7 && tmp.minute == 5,
              "calendar: accepts the T separator");
    }

    // ---- cron parsing ------------------------------------------------------
    {
        SchedCron c;
        std::string err;
        check(sched_cron_parse(pj("{\"at\":\"07:00\",\"days\":[1,2,3,4,5]}"), c, &err) &&
                  c.kind == CronKind::Daily && c.hour == 7 && c.minute == 0 && c.days.size() == 5,
              "cron: daily HH:MM + weekday set");
        check(sched_cron_parse(pj("{\"every_minutes\":30}"), c, &err) &&
                  c.kind == CronKind::EveryMinutes && c.every_minutes == 30,
              "cron: every N minutes");
        check(sched_cron_parse(pj("{\"once\":\"2026-12-13 07:00\"}"), c, &err) &&
                  c.kind == CronKind::Once && c.hour == 7 && c.once == "2026-12-13 07:00",
              "cron: once at datetime");
        check(!sched_cron_parse(pj("{\"at\":\"25:00\"}"), c, &err), "cron: rejects 25:00");
        check(!sched_cron_parse(pj("{\"at\":\"07:00\",\"days\":[7]}"), c, &err),
              "cron: rejects day 7");
        check(!sched_cron_parse(pj("{\"every_minutes\":0}"), c, &err),
              "cron: rejects every_minutes 0");
        check(sched_cron_parse(pj("{\"at\":\"07:00\",\"days\":\"daily\"}"), c, &err) &&
                  c.days.empty(),
              "cron: days \"daily\" = every day");
        check(sched_cron_json(c).find("\"at\":\"07:00\"") != std::string::npos,
              "cron: json roundtrip");
    }

    // ---- daily slot --------------------------------------------------------
    {
        SchedCron c;
        c.kind = CronKind::Daily;
        c.hour = 7;
        c.minute = 0;
        const long long now = sched_local_epoch(at("2026-12-13 06:59"));
        check(sched_slot(c, at("2026-12-13 06:59"), now).key == "daily:2026-12-12T07:00",
              "daily: before 07:00 the slot is yesterday");
        const long long n2 = sched_local_epoch(at("2026-12-13 07:00"));
        check(sched_slot(c, at("2026-12-13 07:00"), n2).key == "daily:2026-12-13T07:00",
              "daily: 07:00 is today's slot");
        const long long n3 = sched_local_epoch(at("2026-12-13 07:14"));
        check(sched_slot(c, at("2026-12-13 07:14"), n3).key == "daily:2026-12-13T07:00",
              "daily: slot key is stable inside the minute window");
    }
    // ---- weekday set -------------------------------------------------------
    {
        SchedCron c;
        c.kind = CronKind::Daily;
        c.hour = 7;
        c.days = {0}; // Sundays only
        const long long now = sched_local_epoch(at("2026-12-14 06:00")); // Monday
        check(sched_slot(c, at("2026-12-14 06:00"), now).key == "daily:2026-12-13T07:00",
              "weekdays: Monday 06:00 -> last Sunday 07:00");
        const long long now2 = sched_local_epoch(at("2026-12-14 08:00"));
        check(sched_slot(c, at("2026-12-14 08:00"), now2).key == "daily:2026-12-13T07:00",
              "weekdays: still the Sunday slot after it ran");
    }
    // ---- every N minutes ---------------------------------------------------
    {
        SchedCron c;
        c.kind = CronKind::EveryMinutes;
        c.every_minutes = 15;
        const SchedSlot a = sched_slot(c, at("2026-12-13 10:00"), 1000);
        const SchedSlot b = sched_slot(c, at("2026-12-13 10:14"), 1799);
        const SchedSlot d = sched_slot(c, at("2026-12-13 10:15"), 1800);
        check(a.wall == 900 && a.key == "every:900", "every: slot floor 900");
        check(b.key == a.key, "every: same slot inside 15 minutes");
        check(d.wall == 1800 && d.key != a.key, "every: next slot at 15 minutes");
    }
    // ---- once --------------------------------------------------------------
    {
        SchedCron c;
        c.kind = CronKind::Once;
        c.once = "2026-12-13 07:00";
        const long long before = sched_local_epoch(at("2026-12-13 06:59"));
        check(sched_slot(c, at("2026-12-13 06:59"), before).key.empty(),
              "once: not reached yet");
        const long long after = sched_local_epoch(at("2026-12-13 07:00"));
        const std::string k = sched_slot(c, at("2026-12-13 07:00"), after).key;
        check(!k.empty() && k == "once:2026-12-13 07:00", "once: reached");
        const long long later = sched_local_epoch(at("2026-12-13 09:00"));
        check(sched_slot(c, at("2026-12-13 09:00"), later).key == k,
              "once: same key later (fires at most once)");
    }
    // ---- DST-safe wall clock ----------------------------------------------
    {
        SchedCron c;
        c.kind = CronKind::Daily;
        c.hour = 1;
        c.minute = 30;
        // Fall back: 01:30 happens twice; both occurrences carry the same wall
        // fields, so the slot key is identical and the task cannot run twice.
        const SchedLocal first = at("2026-10-25 01:30");
        const SchedLocal repeated = first; // identical wall fields, 1 h later in real time
        const long long w1 = sched_local_epoch(first);
        check(sched_slot(c, first, w1).key == sched_slot(c, repeated, w1 + 3600).key,
              "dst: repeated wall time is one slot");
        // Spring forward: 02:30 does not exist; at 03:00 the slot is newly seen.
        SchedCron s;
        s.kind = CronKind::Daily;
        s.hour = 2;
        s.minute = 30;
        const SchedSlot slot = sched_slot(s, at("2026-03-29 03:00"), 0);
        const long long prev = sched_local_epoch(at("2026-03-29 01:59"));
        check(sched_slot_state(slot, sched_local_epoch(at("2026-03-29 03:00")), prev, 600) ==
                  SlotState::Due,
              "dst: skipped wall time is due on the first tick after the jump");
    }
    // ---- wait / missed policy ----------------------------------------------
    {
        SchedSlot s;
        s.key = "daily:2026-12-13T07:00";
        s.wall = 1000;
        check(sched_slot_state(SchedSlot{}, 1000, 1000, 600) == SlotState::NotDue,
              "policy: no slot -> not due");
        check(sched_slot_state(s, 1010, 900, 600) == SlotState::Due,
              "policy: freshly reached slot is due");
        check(sched_slot_state(s, 1000 + 300, 1005, 600) == SlotState::Due,
              "policy: still due while the engine is busy inside 10 min");
        check(sched_slot_state(s, 1000 + 601, 1005, 600) == SlotState::Missed,
              "policy: missed after the wait window");
        check(sched_slot_state(s, 1000 + 601, 990, 600) == SlotState::Due,
              "policy: a slot first seen late is still due (startup/DST)");
    }
    // ---- safe names --------------------------------------------------------
    {
        check(sched_safe_name("../evil id", "x") == "evilid", "safe name strips separators");
        check(sched_safe_name("", "scheduled") == "scheduled", "safe name fallback");
        check(sched_safe_name(std::string(100, 'a'), "x").size() == 64, "safe name caps at 64");
    }

    // ---- store roundtrip ---------------------------------------------------
    {
        std::error_code ec;
        const fs::path dir = fs::temp_directory_path(ec) /
                             ("aultrai_sched_test_" +
                              std::to_string((long long)fs::file_time_type::clock::now()
                                                 .time_since_epoch()
                                                 .count()));
        fs::create_directories(dir, ec);
        const fs::path file = dir / "schedules.json";
        set_env("AULTRAI_SCHEDULES_PATH", file.string().c_str());

        std::string doc, err;
        uint64_t rev = 99;
        check(schedules_load(doc, rev, &err) && rev == 0 && doc.find("\"tasks\"") != std::string::npos,
              "store: fresh load rev 0 with empty tasks");

        JV t;
        json_parse("{\"name\":\"Morning news\",\"prompt\":\"summarize the news\","
                   "\"cron\":{\"at\":\"07:00\",\"days\":[1,2,3,4,5]},"
                   "\"tools\":true,\"mcp\":false,\"conv\":\"my conv!\"}",
                   t);
        std::string id;
        uint64_t r1 = 0;
        check(schedules_create(t, id, r1, &err) && !id.empty() && r1 == 1,
              "store: create task rev 1");
        JV got;
        check(schedules_get(id, got, &err) && got.get("enabled") && got.get("enabled")->b,
              "store: enabled defaults to true");
        check(got.get("conv") && got.get("conv")->s() == "myconv",
              "store: conv is path-safe");
        check(got.get("last_status") && got.get("last_status")->s().empty(),
              "store: runtime fields default empty");

        uint64_t r2 = 0;
        check(!schedules_update(id, t, 0, r2, &err) && err == "revision mismatch",
              "store: stale update rejected");
        JV patch;
        json_parse("{\"last_status\":\"ok\",\"last_ms\":123,\"last_slot\":\"daily:x\"}", patch);
        check(schedules_patch(id, patch, &err), "store: patch runtime fields");
        JV up;
        json_parse("{\"name\":\"Renamed\"}", up);
        check(schedules_update(id, up, UINT64_MAX, r2, &err), "store: update with force");
        check(schedules_get(id, got, &err) && got.get("name")->s() == "Renamed" &&
                  got.get("last_status")->s() == "ok" && (int)got.get("last_ms")->n(0) == 123,
              "store: update keeps runtime fields");

        // The file on disk is the source of truth: parse it directly.
        std::ifstream f(file, std::ios::binary);
        std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        f.close(); // Windows cannot replace an open file
        JV disk;
        check(json_parse(raw, disk) && disk.get("rev") && disk.get("tasks") &&
                  disk.get("tasks")->arr.size() == 1,
              "store: file on disk holds rev + one task");

        JV bad;
        json_parse("{\"name\":\"no prompt\",\"cron\":{\"at\":\"07:00\"}}", bad);
        std::string badid;
        uint64_t rb = 0;
        check(!schedules_create(bad, badid, rb, &err), "store: task without prompt rejected");

        uint64_t rd = 0;
        if (!schedules_delete(id, rd, &err)) printf("       delete error: %s\n", err.c_str());
        check(rd > 0, "store: delete");
        check(!schedules_get(id, got, &err), "store: deleted task is gone");

        unset_env("AULTRAI_SCHEDULES_PATH");
        fs::remove_all(dir, ec);
    }
}
