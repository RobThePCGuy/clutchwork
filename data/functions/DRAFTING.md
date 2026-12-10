# How to draft and confirm answer-key rows

Read `AGENTS.md` (the laws) and `data/functions/FORMAT.md` (the file shape) first. Work from the
repository root with `.venv\Scripts\python` (on macOS or Linux, `.venv/bin/python`).

## Never

- Never open, search for or use any other project's function lists.
  Your only sources are LEGO's PDFs in `instructions/<set>/` and the LDraw files in `models/omr/`.
- Never run the engine (`clutchwork.server`, `diagnose`, `physics`, `functions models`) while drafting or
  confirming. The key must describe the real set, not what Clutchwork happens to do.
- Never edit any file except the answer-key files you are working on.
- Never guess a part. A row with `"control": null` and an honest note is worth more than a wrong index.

## Drafting a model file

1. `.venv\Scripts\python tools\instruction_pages.py <set>` makes contact sheets (9 pages per image, left to
   right, top to bottom, page range in the file name) under `instructions/<set>/pages/`. Read them with
   the Read tool. Which book is which model: `instructions/<set>/sources.json` and the cover pages.
   B-model books are named after the model (for example `42082_X_Mobile Pile Driver 1 of 2`).
2. Find the functions: demo pages with turning arrows or motion arrows, and the steps where a knob, gear
   train, actuator, valve, steering or engine is built. Most books show every function at least once
   with arrows. Zoom in on a page with `tools\instruction_pages.py <set> <book> <page>` (or `<from>-<to>`).
3. List the LDraw file's parts: `.venv\Scripts\python -m clutchwork.functions parts models\omr\<file>`
   (add `--find=actuator` or `--find=boom` to filter: it searches part number, description and the
   sub-model the part sits in). Columns: index, part, colour, position [x, y, z] in LDU, description,
   sub-model path. LDraw axes: y is DOWN (more negative y is higher), 20 LDU is one stud, 8 LDU one plate.
   Sub-model names usually say what the assembly is (boom, outrigger, gearbox). `--near=x,y,z --within=40`
   lists only parts within 40 LDU of a point, to see what sits around a candidate.
4. Match each function to parts: the control (what a hand turns), 1 to 4 parts that must move, 1 to 3 that
   must stay still (always one main-frame part). Use part type, colour, sub-model and position together.
   For a knob: find the knob part on the side the book shows, then confirm by position. If two candidates
   cannot be told apart, pick neither: control null, say why.
5. Write `data/functions/<file stem>.json`, every row `"status": "draft"`, `"drafted_by"` = your name.
6. `.venv\Scripts\python -m clutchwork.functions validate data\functions\<file>.json` must report 0 problems
   (it checks the shape and that every part is where you say; it does not run the engine).

One row per function, not per direction or per copy: a crane whose boom goes up and down is one row; two
identical outriggers each with their own knob are two rows. When a book has no demo picture, cite the page
where the finished mechanism is clearly visible and say in `notes` that there is no demo. A set with no book
for this model in `instructions/<set>/` gets a file with `"functions": []` and `not_in_file` saying so.

## Lesson from the first wave

Rows whose control was picked by position without tracing were mostly left unconfirmed: one batch
had 4 of 29 confirmed. Trace before you write: follow the control through the build steps that make
it (the step pictures show which gear meshes with which), and check it with `--near` around the part.
A row you traced is worth five you guessed. Spend the time on fewer, traced rows; list the rest with
`"control": null` and a note saying what you could not trace.

## Confirming another reader's rows

You are given files someone else drafted. For each row, independently:
1. Open the cited page. Does it show this function (a demo arrow, or the step building it)? If the page
   is wrong but the function is real, fix `where` and say so in `notes`.
2. Check each part reference against the parts listing: right part, right place for what `name` says, and
   would the real set really move (or not move) it when this control is worked?
3. If everything holds, set `"status": "confirmed"` and `"confirmed_by"` = your name. If not, fix it and
   confirm only what you checked yourself, or leave it `draft` with a note saying what is wrong.
4. Look for functions the drafter missed in the books; add them as `draft` rows with you as the drafter
   (someone else confirms them later).

Report at the end: per file, rows confirmed, rows left draft (and why), rows added.
