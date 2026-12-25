# Handoff, 2026-12-25 (about 1:30 a.m. BCDT)

Replaces the 2026-05-30 handoff, which is in git history (`git log -- HANDOFF.md`). It was out of date.
Results: `FINDINGS.md` (the paper). Work log: `devlog.md`. Site: <https://reservoir.topazcomputing.com/>.

## What this session did

The task was the report's pictures. It is finished, pushed and live.

- `7c9c05c`: redrew all seven diagrams to match the tested code; new preview card; new captions; redrew the Hermes chart.
- `b090e44`: corrected the cross-model recall chart (GPT-2-small used 512 nodes, not 2048; the second Qwen2.5-1.5B seed, 0.83, is shown).
- `6aa0d65`: fixed the random seed in `test_finetune_pipeline_reduces_loss`, which had failed once at random.
- `6060f36` and `0ccd2ef`: brought the site text and `README.md` into line with paper v3 (`3ff1134`), which had changed only the paper.

The full local test suite passed after these changes (199 tests). GitHub's `ci` and `pages` runs passed on `0ccd2ef`.

## What Emma said, and how it was read

All of it was relayed by the personal-branding session on 2026-12-24.

- On the pictures: "if it's going to be a serious correction, probably it'll be best for you to download the reservoir agent,
  open up a project in the reservoir agent, and then have it do stuff." This session was opened for that.
- "There's no way I can find these pictures... If it's waiting for me, I'm never, ever, ever going to see it." So the redraw went
  ahead without waiting for an answer, and the images went to the personal-branding chat, which showed them to Emma.
- "of a strict deadline, like an hour the most" (the start did not arrive) and "it needs to be done tonight". Personal-branding
  read this as 22:47 BCDT. The pictures were live before then.

Emma has not commented on the new pictures in anything this session received. Personal-branding called them good.

## Worth knowing

- `scripts/draw_diagrams.py` draws all seven diagrams, and `scripts/plot_crossmodel.py` draws the cross-model chart from the
  paper's table. Do not run `data_lake/retheme_diagrams.py` or `data_lake/build_residual_reservoir_svg.py`: they overwrite the new
  diagrams with old ones. Emma's original diagrams are in `data_lake/diagrams/`.
- `results/` is gitignored and does not exist on this computer, so most charts cannot be redrawn without rerunning their scripts.
- Paper, site and README are separate texts. A change to one has to be made in the others.
- Run tests with `PYTHONPATH=src python -m pytest`. In one process it takes more than 110 seconds; split into four parallel parts
  it takes about 95.
- Headless Chrome sometimes exits without writing a screenshot. Check that the file exists, and retry with a new profile folder.
- "Luca" in Emma's opening message was never identified. Nothing in this repo mentions it.

## Open

Nothing is half done, and no scripts are running. `queue.md` still says experiments are closed.

1. **arXiv submission.** The personal-branding session has it and said it waits for Emma's word. The PDF and source bundle should be
   built from `b090e44` or later. The contents of the source bundle were not checked.
2. **Five charts with small layout faults.** Legends cover data in `sweep_synthetic`, `sweep_real`, `sweep_scaling` and `silence`;
   a line crosses the budget label in `blank_cycle_kv`. Fixing them means rerunning their scripts, which `queue.md` does not allow
   at present. Emma has not been asked directly.
3. **12-key capacity point.** Leave it as a documented single run, or repeat it with several seeds. `queue.md` lists this as Emma's
   decision.
4. **Old branch `feat/realtime-agent-app` and an idle `reservoir.installer` process.** `queue.md` lists deleting them as Emma's
   decision. This session did not check whether they still exist.

## Next start

1. Start the three crons as `.claude/skills/autonomous-loop/SKILL.md` describes. They were deleted for this stop only.
2. `git fetch`, then read `queue.md`.
3. If paper reviews or an arXiv result have arrived, start there. Otherwise only upkeep is open until Emma decides on items 2 to 4.
