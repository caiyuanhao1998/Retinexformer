# Successful-run counts

The hosted demo records one successful run after image enhancement and output
brightness processing finish. Invalid inputs, failed inference, brightness-only
adjustments, page visits, and downloads do not increment the counter.

The two counters at the right of the hosted demo's title show successful runs
today and over the last 30 days, including today. Dates use `America/Los_Angeles`.
A dash indicates unavailable counts. The totals include recorded activity from
the day tracking started.

Counters are stored in the private dataset `CaiYuanhao/space-success-stats`.
Set `SPACE_STATS_TOKEN` as a Space Secret with a long-lived fine-grained token
that can read and write only that dataset. `SPACE_STATS_REPO` optionally selects
another initialized private dataset with the same schema. Tokens must never be
committed to the repository. The interactive login's expiring OAuth token is not
used as a runtime secret.

If the Secret has another name, set the non-sensitive `SPACE_STATS_TOKEN_NAME`
Variable to that name. Existing deployments use `cyh_track_liuliang`.

Only dates, per-demo counts, instrumentation start times, and random event IDs
for retry deduplication are stored. No images or user identifiers are collected.
Optimistic commits prevent concurrent writers from overwriting one another.
If storage remains unavailable after retries, inference still returns its result
and an anonymous `SUCCESS_COUNT_NOT_SAVED` entry is logged for recovery.

Counters load when the page opens and update after a successful enhancement.
Counts are cached for up to 30 seconds across processes.

Run the persistence and calendar-boundary tests without GPU dependencies:

```sh
python -m unittest discover -s tests -p test_space_success_stats.py -v
```
