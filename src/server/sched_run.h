// Recurring scheduled tasks, part 2: the server-side scheduler thread and the
// task run (normal chat pipeline + tool rounds + output file).
#pragma once
#include <string>

namespace aul {

struct App;

// Starts/stops the 15 s scheduler thread. Tasks run only while the server (and
// this thread) is up; the chat engine lock serializes them with user requests.
void sched_start(App& app);
void sched_stop();

// Wakes the thread early (new task, "Run now", settings changed).
void sched_wake();
bool sched_active();

// Queues one immediate run. The run happens on the scheduler thread, so the
// HTTP call returns at once; the UI polls /api/schedules/<id>/last.
bool sched_request_run(const std::string& id);

} // namespace aul
