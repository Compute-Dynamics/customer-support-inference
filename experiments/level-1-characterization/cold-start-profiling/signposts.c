#include <os/log.h>
#include <os/signpost.h>

void cold_start_signpost(int event, int request) {
    static os_log_t log;
    static os_signpost_id_t interval;
    if (log == NULL)
        log = os_log_create("customer_support_inference", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
    if (event == 0) {
        interval = os_signpost_id_generate(log);
        os_signpost_interval_begin(log, interval, "MLX request", "request=%{public}d", request);
    } else if (event == 1) {
        os_signpost_event_emit(log, interval, "MLX first token", "request=%{public}d", request);
    } else {
        os_signpost_interval_end(log, interval, "MLX request", "request=%{public}d", request);
    }
}
