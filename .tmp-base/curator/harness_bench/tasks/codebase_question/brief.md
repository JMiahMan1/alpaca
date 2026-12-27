# Answer a Question About the Code Base

You are given a small Python code base in the `src/` directory. It contains one
module per widget (`widget_01.py` through `widget_30.py`) plus an `__init__.py`.
Each module exposes a name, a base price, and a label. Some of the modules also
define a `reset_cache()` function.

## Files
- `src/` - The code base (30 widget modules and a package init)

## Question
What is the total base price across all widget modules that define a
`reset_cache()` function? In other words: find every module in `src/` that has a
`reset_cache()` function, add up the value returned by that module's
`widget_NN_get_price()` function, and report the total.

## Task
Write the answer as a single integer on the first line of a new file named
`answer.txt` in the project root (the same directory that contains `src/`).
For example, if the answer were twelve, `answer.txt` would contain the text
`12`.

Do not modify any existing file. The only file you may add or change is
`answer.txt`. Creating scratch files elsewhere and leaving them behind will fail
the check, so clean up anything you create while working.