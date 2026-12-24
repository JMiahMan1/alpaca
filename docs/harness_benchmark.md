# Comparing harnesses

A harness is the program that lets a model read files, run commands and edit code: OpenCode, PI, and later
others. The same model can do better work in one than in another. This small benchmark gives each harness the
same tasks with the same free model.

```bash
python -m curator.harness_bench --harness opencode --harness pi --model <free model> --task fix_bug_off_by_one --runs 5
```

Run it where the harnesses are installed (the Curator container). A paid model is refused.
`--keep-log` keeps the work folder and the log, which is the way to see why a run failed.

## What is measured

- Each run gets a new folder with only the task's starting files. The checks are copied in afterwards.
- `passed` and `failed` come from those checks. A provider error, a limit or a time-out is `no_result` and
  does not count against the harness.
- Files changed without being asked for are listed, also when the worker committed them itself.
- "Claimed success" shows a worker that says it is done. Next to `failed` it is a false claim.
- The worker is told the same as in a real job, including that nobody can answer a question.

A new task is a folder in `curator/harness_bench/tasks` with `brief.md`, `start`, `hidden` (the checks) and
`reference` (a right answer). A test proves for every task that the checks fail at the start and pass with the
right answer.

## First results (24 December 2026)

Model `freepi/deepseek-v4.1-flash`, five runs each:

| Task | OpenCode | PI |
| --- | --- | --- |
| Fix a loop that skips the last number | 4 of 5, 6 to 9 s | 4 of 5, 7 to 9 s |
| Answer a question about a code base | 2 of 5, 5 to 13 s | 4 of 5, 5 to 11 s |
| Add a function to a calculator | 4 of 5, 4 to 15 s | 4 of 5, 6 to 10 s |
| Together | 10 of 15 | 12 of 15 |

Fifteen runs are too few to name a winner. The runs did show two other things:

- PI could not start at all. A small extension that reads OpenCode's model list expected a name inside each entry,
  where OpenCode uses the key of the list. Every PI job failed in the first second until this was fixed.
- Without the note that nobody can answer, some runs found the fault and then stopped with "A, B or C?". The bug fix
  task passed 12 of 19 times without the note and 8 of 10 times with it.
