# the TUI's look

The rules every page follows. They are about restraint: a quiet canvas, a short ladder of greys
for everything secondary, and colour spent only where it says something about state. The code
that carries them out is `src/arx/tui/theme.py` (colours), `src/arx/tui/glyphs.py` (glyphs),
`src/arx/tui/widgets.py` (chrome helpers), `src/arx/tui/document.py` (the transcript's
renderables) and `src/arx/tui/app.tcss` (layout).

## 1. Colour

All colour comes from one palette per theme, `night` (the default) and `day`; `ctrl+t` switches.
A token names a role, not a hue, and nothing on screen is painted with anything else.

### Surfaces

| token | night | day | paints |
|---|---|---|---|
| `bg-base` | `#141414` | `#eeeeee` | the canvas, modal fills, table backgrounds |
| `bg-light` | `#242424` | `#dedede` | the user prompt slab, the active chip |
| `bg-dark` | `#1c1c1c` | `#e4e4e4` | output panels, the raw log pane |
| `bg-highlight` | `#242424` | `#dedede` | the rail cursor, an unfocused table's cursor row, a hovered one-line entry |
| `bg-hover` | `#2c2c2c` | `#d0d0d0` | mouse hover on rail items and table rows |
| `bg-visual` | `#363636` | `#c6c6c6` | the focused cursor row, a selected one-line entry |
| `md-code-bg` | `#1c1c1c` | `#e4e4e4` | fenced code in messages |
| `scrollbar-bg` / `scrollbar-fg` | `#111111` / `#242424` | `#eaeaea` / `#dedede` | the transcript's scrollbar |

### Text: the grey ladder

| token | night | day | paints |
|---|---|---|---|
| `text-primary` | `#e1e1e1` | `#262626` | values, titles, open tool headers, output |
| `text-secondary` | `#c8c8c8` | `#444444` | footer keys, the current breadcrumb, the region chip |
| `md-text` | `#c8c8c8` | `#444444` | the agent's prose |
| `gray-bright` | `#787878` | `#626262` | the brightest meta: bullets on open blocks, group labels |
| `gray` | `#6c6c6c` | `#767676` | labels (`Box:`), hints, status strips, folded rows |
| `gray-dim` | `#585858` | `#a5a5a5` | details in parentheses, modal borders, idle states |
| `faint` | `#414141` | `#bebebe` | separators between header chips, filter keys; mixed from `gray-dim` and the canvas |

Secondary text always steps down this ladder. The terminal's own dim attribute is not used for
it (terminals draw it inconsistently); only the footer's separators and markdown quote bars use it.

### Accents

| token | night | day | means |
|---|---|---|---|
| `accent-running` | `#bb9af7` | `#7d4bc6` | live: a running run, a tool call waiting for its result, grading, following |
| `accent-success` | `#9ece6a` | `#378e23` | done well: finished, scored, a running box, the final pick |
| `accent-error` | `#f7768e` | `#cd3048` | failed: a failed call, a failed grade |
| `warning` | `#e0af68` | `#a27612` | needs a look: paused, waiting, a session that exited non-zero |
| `accent-system` | `#7aa2f7` | `#2f64d2` | public scores in the chart |
| `accent-user` | `#c8c8c8` | `#444444` | the prompt arrow and the rail's current-entry bar |
| `accent-tool` | `#787878` | `#626262` | the rail beside an open generic tool |
| `path` | `#ff9e64` | `#c3691e` | file paths in tool headers |

Diff bands (`diff-insert-bg` `#063806` / `#daf2dc`, `diff-delete-bg` `#420e14` / `#f5dade`, with
matching foregrounds), markdown headings (`md-heading-h1` to `h4`), inline code (`md-code`) and
links (`link-fg`) complete the palette. Code is coloured by `syntax.py`, one colour table per
theme laid onto Pygments tokens, and never paints a background of its own.

### Borders

| token | night | day | draws |
|---|---|---|---|
| `prompt-border` | `#323237` | `#c8c8cd` | rounded panes and input boxes |
| `prompt-border-active` | `#505058` | `#a5a5af` | the same, focused |
| `selection-border` | `#3c3c41` | `#b9b9be` | the transcript selection box, section rules, the axis |

## 2. Glyphs

Every glyph is a named constant in `glyphs.py`, and every page takes it from there.

| glyph | name | where |
|---|---|---|
| filled diamond | `BULLET` | before tool and thinking headers; live, done and failed states |
| hollow diamond | `HOLLOW` | idle, paused, a session that exited |
| dotted diamond | `GROUP` | a group of bookkeeping lines folded into one row |
| heavy bar | `RAIL` | the accent rail beside an open block (drawn as a heavy left border) |
| right angle | `PROMPT` | the arrow in an input box and before a user prompt |
| single chevron | `CHEVRON` | between breadcrumbs; in place of the bullet on a focused foldable row |
| small down triangle | `OPEN` | before a section head |
| check and cross | `CHECK`, `CROSS` | finished, done todos |
| light horizontal | `HAIRLINE` | section rules, supervisor section breaks, markdown rules |
| light vertical | `SEPARATOR` | between header chips and status segments |
| ellipsis | `ELLIPSIS` | where anything is cut or folded: `+N lines`, `Thinking` in progress, loading |
| full block and light shade | `FULL_BLOCK`, `LIGHT_SHADE` | the used and unused parts of a budget bar |
| box corners and tees | | the selection box, markdown tables |

No tree connectors: a body sits under its header after one blank row.

## 3. Spacing

- The frame keeps two columns of padding left and right and one row top and bottom, and one blank
  row between header, body and footer. Nothing touches the terminal edge.
- The rail is 24 columns with a hairline on its right; the page starts two columns after it.
- In the transcript each entry has a selection column, a rail column, two columns of padding each
  side, and a two-column bullet, so text starts five columns in. A wrapped header hangs under
  itself, not under the bullet.
- One blank row between entries, none between two one-line entries, so folded tool calls stack
  into a tight list. Only the user prompt has padding rows inside it.
- An open tool or thinking block puts one blank row between its header and its body.
- Modals pad one row on top and two columns each side.

## 4. Weight

Bold marks the one thing to read first: titles, pane titles, section heads, the focused row, tool
verbs, footer and modal keys. Values, labels and prose are never bold. Italic is only for
markdown emphasis and code comments; thinking is faded by colour (70% toward the canvas), not
italicised. Underline is only for links. Labels are lowercase in hints (`open`, `back`) and Title
Case in heads and modal titles; nothing is all caps.

## 5. Selection and focus

- Tables: the focused cursor row is a `bg-visual` band in bold; unfocused, a `bg-highlight` band;
  hover is `bg-hover`. Headers are plain `gray` on the canvas, no zebra, no column rules.
- The rail: the current page carries the `accent-user` bar on its left; the rail cursor adds a
  `bg-highlight` band.
- The transcript: the focused entry gets a thin box in `selection-border`, sides beside it and
  corners in the gap rows above and below, with no horizontal line between the corners. A focused
  one-line entry gets a `bg-visual` band instead; a foldable one shows a chevron in place of its
  bullet. Folding keeps the entry's header where it was on screen.
- Panes and inputs: a rounded `prompt-border` frame that brightens to `prompt-border-active` on
  focus; the prompt arrow goes from `gray-dim` to `accent-user` with it. Focus never tints a pane.

## 6. Chrome

- **Header**: `arx tui` in bold, the breadcrumb (earlier parts `gray-dim`, the current page
  `text-secondary`, chevrons `faint`); on the right the region, how many boxes are up, and a
  state glyph with the number of active runs, joined by a `faint` bar. No background band.
- **Footer**: hints as `KEY:label`, the key bold `text-secondary`, the colon and label `gray`,
  joined by a dim `gray` bar. Keys are spelled `Enter`, `Esc`, `Tab`, `Ctrl+t`.
- **Status strip**: one line under each page in `gray`, the leading figure in `text-secondary`,
  segments joined by a `gray-dim` bar.
- **Modals**: a square `gray-dim` box on the canvas, the title bold on the top border, a centred
  footer of `Key label` pairs joined by an ASCII pipe. The screen behind is dimmed by half.
- **Section heads**: the open triangle and label in bold `gray`, a count in `gray-dim`, a
  `selection-border` hairline to the edge.
- **Chips**: the active one bold `text-primary` on `bg-light`, the others plain `gray`.
- **Facts**: `Label: value` pairs, label `gray`, value `text-primary`, joined by a `gray-dim` bar.

## 7. The transcript

- **Shell**: `Run <command>` with the command coloured as shell (command words blue, options
  amber), or `Run <description>` with the command on a `$` line under it. Output on a `bg-dark`
  panel across the column, stderr in red; a long output keeps its first 40 and last 15 lines around
  `+N lines`, and a long script in the command (a heredoc) shows its first 8 lines the same way.
  The rail is green when it succeeded, red when it failed, violet while running; a running call
  says for how long once Claude Code's heartbeat reports it, and a call that started a background
  task says whether the task is still running.
- **Edit**: `Edit <path> +a/-r`, then the change with no `+`/`-` markers: removed lines on a red
  band with their old numbers, added lines on a green band with their new numbers, context
  unbanded, hunks parted by `N unchanged lines`. Numbers come from Claude Code's patch when the
  result has one and are never invented.
- **Read and Write**: `Read <path> (a-b of N)`, the text on the panel behind a `gray-dim`
  line-number gutter, in code colours.
- **Search and list**: `Search "pattern" in path`, the pattern green, the matches in `gray`, no rail.
- **Todos**: `Todos N items, M done`, each item with a check, a live bullet or a hollow one.
- **Other tools**: the tool name bold and its main argument in `gray`; opened, the full input in
  `gray-dim`, then the result in `gray`.
- **Thinking**: `Thought` (or `Thinking` with an ellipsis at a live tail) in bold `gray`, the body
  faded toward the canvas, a `gray-dim` rail. When Claude withholds the text (the block arrives
  empty) there is no entry; the header says how many blocks were withheld instead.
- **Prose**: no glyph and no rail; markdown with its syntax characters removed, headings in their
  level colour, inline code bold `md-code`, fenced code on an `md-code-bg` band, tables in a
  light box.
- **The prompt**: the first entry is the instruction the run was started with (the task's
  instruction.md, which the supervisor gives Claude on stdin, so it is not in the transcript
  itself): the prompt arrow in `accent-user`, `Prompt (instruction.md, N lines)`, and the text as
  markdown. It is open like every entry and clipped only by the long-output rule. `p` shows the
  same prompt in a modal.
- **User prompts**: a `bg-light` slab with the prompt arrow.
- **Supervisor events**: section breaks across the page: a glyph and the event in bold in its
  state's colour (`Session 2 continued` violet, `Paused` amber, `Finished` green), a hairline, and
  the budget used at that moment with the time of day on the right in `gray`. A `continue` break
  shows under it, after the prompt arrow in `text-secondary`, the message the supervisor sent to
  resume the session, when the event carries it.
- **Bookkeeping**: Claude's init line and its end-of-session result as one-line rows. Claude
  Code's heartbeats (`tool_progress`) and thinking-token counts are never rows, and neither is a
  rate-limit check that let the work go on; a rate limit that held the agent up is one quiet line
  with a hollow warning bullet and the time it lifts. Task notices (`task_started`,
  `task_notification`) belong to the call that started the task and show in its header. Runs of
  any other lines fold into one `GROUP` row.

### Folding

Every entry is shown whole, the way a terminal agent's scrollback shows it; only an output longer
than 60 lines is clipped to its first 40 and last 15 lines around `+N lines`. Enter on a clipped
entry shows it whole; Enter again folds it to its one-line header; Enter again opens it. An
unclipped entry toggles between open and folded. E shows every entry whole; E again returns to
the defaults. Only a `GROUP` row starts folded. A fold belongs to the entry, not to its widget,
so nothing the reader opened or folded changes on its own.

### Following a live run

The page re-reads the transcript every 15 seconds (`transcript_refresh_seconds`), asking only for
the bytes written since the last read, and changes the document in place: an entry that gained
something (a running call that got its result, a heartbeat, a task notice) is redrawn where it
is, keeping its fold, so a call that completes stays open and simply gains its output; new
entries are added at the end; nothing else is touched. A reader at the bottom follows the newest
entry. Anyone else keeps the line they were reading at the same place on screen.

### Scores on the transcript page

A two-line chip at the top right, beside the head: `Best` and `Final` (pick and its public score)
as facts, then how many were submitted, how many are grading in `accent-running`, and when the
scores were read. `s` opens the scores overlay, a wide square modal with the chart and every
submission; the chart is the same widget as the run page's, taller, and `v`, `o` and `w`
work the same way. It stays current while open and closes on `s` or Esc. The head's Budget advances
with each reading of the run's status.

## 8. The run page

Facts on the left: the run in bold with its task in `gray-dim`, then agent and box, the judge,
status, and a budget bar (`FULL_BLOCK` in `accent-running`, green once spent, `LIGHT_SHADE` in
`faint`) with the percentage and `used of budget`. The result line marks the final pick with a
green bullet. On the right, the score chart in a rounded pane, 52 columns by 15 rows.

The chart shows one metric at a time. A task ranks on its public and private scores first,
both in the direction `[judge] higher_is_better` gives, then on whatever it declares under
`[[judge.metrics]]` in task.toml (a reward.json key, a label, a unit and its own direction: time
per prompt, peak GPU memory, speedup). Gates are not metrics. `v` steps through them, starting on
the public score (what the agent sees), and wraps; the choice is one for the whole app, so the run
page, the scores overlay and the runs page follow it together. Each submission with a value is a
diamond: filled in `accent-system` when it set a new best so far in that metric's direction,
hollow in `gray-bright` when it stayed below the line. Over them the best so far is a staircase of
box-drawing characters in `accent-system`: a horizontal run at each best, then at the next best a
corner and a vertical climb up to it (down for a metric where lower is better), and while the run
is live the last run reaches to now. The y axis has round ticks (steps of 1, 2 or 5 times a power
of ten) in the metric's unit, as many as the plot's height allows with a free row between labels,
so every tick is labelled and they are evenly spaced; they sit on `selection-border` tee marks.
The x axis is a bottom-left corner and a `selection-border` rule with round labels under it: hours
since the run started, or the wall clock after `w`. The caption names the metric and its
direction (`peak GPU memory, lower is better`) and, when it fits, what the marks mean. The plot
fills its pane, 10 rows on the run page and taller in the scores overlay. The pane's bottom
border says when the scores were read.

Below, a Views pane lists what the run can be read as, the thing Enter opens: the transcript, the
prompt, the agent's stderr, the oracle log, the proxy log and the raw agent.jsonl, each with how
much of it is cached here. The prompt opens as a wide square modal: where the text came from on
the first line (the run's own copy, the cached copy, or in `warning` the local task's
instruction.md, which may have changed since), then the text as markdown, scrolling inside.

Under it the submissions are a leaderboard with a column per metric. Every value, here and on
the chart's axis alike, is written one way: four significant figures and the unit (`0.94s`,
`12.84 GB`, `3.1x`, a space before any unit but `s`, `x` and `%`), and `-` when missing. The id,
label, status, public and private scores and the shown metric always have a column, the shown
one headed by its full label in bold; the other metrics, by their short names (`short` in
task.toml), then the submit and grading times and a cropped error, follow only as far as the
table's width allows, so it never scrolls sideways. The private column is muted. The best
submission in the shown metric is marked with a green bullet in the first column and its value in
bold `accent-success`, and both keep their colour under the cursor (this table lets a cell's own
colour win over the cursor's). Rows come in time order; `o` ranks them best first in the shown
metric (ties by time) and back.

Only a submission that passed every gate counts: every `gate_*` key of its reward is nonzero, or,
for a task that reports no gates, its `valid` flag is set. One that failed is still listed, its
status `failed gate` in `warning` and its values in `gray-dim`, but it gets no rank (it follows
the ranked ones, with those still grading, in time order), no best mark, and no part in the
chart's best-so-far line or the runs page's best. On the public and private charts it is a hollow
diamond, since its zero still means something; on any other metric's chart it is not drawn.

Enter on a submission opens its detail, a square modal with its state and times, every reward
key (the public and private ones named as such), its error in red and the tail of its grading
log on a code band. Tab moves between the two panes.

On the runs page the last column is the best of each run in the shown metric, headed `best` and
the metric's label; `v` there steps through every metric any listed run ranks on, and a run whose
task lacks the metric shows `-`.

## 9. Out of reach, and the cache

Every reading is cached under arx's dot directory (`~/.config/arx/cache`), so every page opens on
the last known state at once and keeps showing it when a read fails. Scores are read on their own
timer (every 10 seconds, `scores_refresh_seconds`), whichever page shows, and every place that
shows them says when they were read; a reading from the cache says `cached` in `warning`.

The TUI tells three failures apart: AWS (the listing or a box lookup fails), a box (ssh fails or
times out) and a judge (the Modal judge does not answer). While one is out of reach the header's
state chip turns into a hollow bullet and one line in `warning`, for example `box-4c45
unreachable for 3m, showing cached data from 4m ago`, with `(+N more)` when there is more than
one. The Boxes pane's contact column says `ok 5s ago` or `unreachable for 3m` in `warning`, and
the run, transcript and tail pages say the same in their status strips. Every such span is
relative and read one way, at the precision that matters at its size (`45s`, `12m`, `2h 15m`,
`1d 3h`), and the page redraws it every few seconds so it keeps moving while nothing is read. Reads have short
timeouts (8 seconds to connect over ssh, 20 to finish) and run in the background, so nothing on
screen ever waits for the network; the first read that succeeds clears the warning. A box that is
stopped, or a finished run whose judge app was stopped, is not a reachability problem and raises
no warning.

## 10. Where the calm comes from

1. Margins everywhere, and one blank row between every band of chrome.
2. A blank row between entries and between a header and its body, instead of rules.
3. Few borders, all one or two steps off the canvas; panels are told apart by a background step.
4. A near-black (or near-white) canvas and a four-step grey ladder, so meta text recedes by colour.
5. One accent at a time: colour marks state (a rail, a bullet, a status word) and nothing else.
6. Bold for the one thing on a line that should be read first.
