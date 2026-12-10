# Contributing

Thanks for helping. Clutchwork gets better one real model at a time, so the most useful thing you can send is a
model that does not move the way the real one does.

## Reporting a model that moves wrong

Open an issue with the "Model moves wrong" form and attach the model file (.ldr, .mpd or .io; zip it if GitHub
refuses the extension). Say what the real model does, what Clutchwork did instead, and which drive you picked. A
screenshot or a link from **Copy link** helps.

Only attach files you are allowed to share. Set files from the LDraw Official Model Repository are fine.

## Changing the code

1. Read `AGENTS.md`: where things are, how to check a change, and the laws every change keeps.
2. Set up:

       python -m venv .venv
       .venv\Scripts\python -m pip install -r requirements.txt

   and put the LDraw parts library at `~/LDraw/ldraw` (or set `LDRAW_LIBRARY`).
3. For an engine change, run `python -m clutchwork.diagnose models` and `python -m clutchwork.functions models`
   before and after, and put the difference in the pull request. Open the sets you changed in the viewer and
   watch them.
4. Keep each pull request to one change. Fix the general rule, never one model by name.

## Adding to the answer key

`data/functions/` says, set by set, what each function of the real model is, which part a hand turns, what must
move and what must stay still, read from LEGO's own building instructions. `data/functions/DRAFTING.md` explains
how to write and confirm rows, and `python -m clutchwork.functions validate` must report 0 problems. A row counts
only after a second reader has checked it against the book page and the model file.

## Licence of contributions

By sending a pull request you agree that your contribution is released under the licence in `LICENSE`.
