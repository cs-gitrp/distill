# Distill: Design

**Status:** home, Replay, Proof, Logbook and the two failure pages built · 25 Dec 2026 · Replaces the "still house" design of 24 Dec (copper,
cream paper, a serif with one italic word), which looked like any other generated page.

## 1. The idea: you are the small one

Distill is about a very large thing teaching a small thing one job. So the site is that: **two creatures made of beads,
and the visitor plays the small one.**

**One bead is one million parameters, always.** The giant (gpt-oss-20b) has 20,915 beads and the small one (Qwen3.5-2B)
has 2,274. Beads have one size, so the difference between the two on screen is the real difference between the models.
Nothing on the site is drawn at another scale "because it looks better".

| What you see | What it stands for |
|---|---|
| Blue giant, white small one | the original model, an untrained one |
| A bead turns orange | that part of the small one has learnt the job; when it is sent off, the colour drains away |
| A falling pill | one question to the app; orange ones go to the small model |
| A falling scrap | one real token, never a made-up number of them |
| Striped or printed tape | the pass mark; it was there first and can't be moved |
| A string of small beads | a fingerprint: 32 bytes, one bead each, the byte picks colour and size |

**Identity test (hide the logo):** nothing else has a 20,915-bead giant hanging over the page while you do its homework.

**What it must never become:** cream or charcoal with a soft serif and one italic word; copper, brass, gauges, pipes; a
heading over stat cards; grids of rounded boxes; purple gradients and glows; pages that explain instead of letting you do.

## 2. The pages

Each page is one act that can only belong to Distill, done by the visitor.

| Page | The act | What is real in it |
|---|---|---|
| **Home** | Seven chapters: an opening film from one bead to the giant, then you watch, copy, sit the exam, get one question in a hundred, break, and are sent off | The exam cases are the must-pass cases word for word. Missing one of the four that count is a no; getting them all right is still "can't tell", because 3 points need hundreds of questions. The breaking plays a simulated drill: the real rollback code, with answers drawn at random |
| **Replay** | One question is fed to the giant several times: tokens rain on its head, it chews, spits orange words, and the bill grows on its belly. Then the bill is printed | Whole recorded runs, the first ones, with every token and second. Today that is a rehearsal: Qwen3-0.6B on a CPU stood in for the giant, priced as if gpt-oss-20b had answered, and the page says so. The gpt-oss-20b recording replaces it |
| **Proof** | A high jump. The giant's head is "as good as the giant", the bar hangs 3 points lower. Pull the bar: it bends, springs back, the giant says no | Height is measured quality. Three jumps show the lowest, the highest and the measured result; the orange column between them must clear the bar |
| **Logbook** | The string hangs from the headline's full stop. Change a word in an entry: its beads change, the next entry can't hold on, everything below falls | SHA-256 in the browser over the same text Python hashed |
| **No such page** | The wrong address falls on the giant's head. "Never heard of it." Ask it again as often as you like | The address that was asked for |
| **Something broke** | "I slipped." The small one lies on its side, all 2,274 beads of it | One still picture, drawn without WebGL, because the moving one may be what broke |

Still to design, in this language, when their features exist: the board of jobs that could be taken over, the trace of a
single run with personal details removed, live savings, and the approver's own screen.

## 3. Type: it plays the characters

- **Anybody** (OFL), a variable font from very narrow to very wide. The giant speaks in the widest letters
  (`font-stretch: 150%`), the small one in the narrowest (`52%`). Headlines are one line of each. An amount gets wider as
  it grows.
- **Rethink Sans** (OFL) for everything that is read.
- Words are short and spoken: "Nobody has jumped yet.", "All yours. Wake me if it hurts." No exclamation marks.

## 4. Colour

The ground is one flat, strong colour per chapter and changes as you scroll. No gradients, no cards on it.

| | Mint | Pink | Butter | Sky | Navy |
|---|---|---|---|---|---|
| Light | `#b9e4c9` | `#ffc6d6` | `#ffe08a` | `#bfe0ff` | `#0d1440` |
| Dark | `#0a2a20` | `#3a1424` | `#33280a` | `#0c2438` | `#04061a` |

Ink is `#0d1440` in the light theme and a pale tint of the ground in the dark. The giant is `#2f45ff`, learnt is `#ff5a1f`.
Orange is only used for "learnt", "yours" and "answered". The grounds are written twice, in `app/globals.css` and in each
page's own poses; they must stay the same.

## 5. Motion

- Bodies are springs: they squash on landing, dent and ripple where they are touched, blink, and look at what matters (the
  pointer, a falling question, each other). Everything that is grabbed gives and comes back.
- Scrolling only sets where the two should stand. Between chapters they walk there.
- The visitor does every act. When nobody moves for a while in the practice, the giant looks at the right words; it never
  answers for them, and in the exam it gives no help.
- **The aim is 60 frames a second on a GT 730**; `checks/home.mjs` and `checks/pages.mjs` print the rate. One WebGL draw call for each creature, no 3D library; it lowers its own sharpness when
  frames come late. Without WebGL there are two plain shapes and every word still works.
- **Less motion:** no film, nothing falls or swings; each step shows its end state and every control still works.

## 6. How it is put together

`components/stage.ts` moves the two; a page gives it `poses` (where they stand in each chapter) and grounds, through
`useStage`. `lib/beads.ts` draws. What a page adds is its own: `replay/rain.ts`, `logbook/string.ts`, the tape in
`proof/Proof.tsx`.

## 7. Every state

| State | What is shown |
|---|---|
| No result yet | "Nobody has jumped yet.", blank beads beside each condition, "not in yet". The jump button is called a warm-up |
| Passed, failed, too close | "Cleared.", "Not good enough.", "Too close to call.", with the measured range and what it means |
| Data from a rehearsal | Said beside the numbers, with the name of the model that really answered. `runs.json` carries it, so the words change with the recording |
| Several students, one after another | Proof shows the newest and lists every earlier one below it; home says how many there were and what became of them |
| Approved, then rolled back | "… said yes on …. It ended on …, and the giant has the job again", with the reason from the ledger |
| A call that came back empty | "Nothing came back. It still cost money." |
| Nothing to approve | The button is there; the giant shakes its head and the page says why |
| Planned features | Never on the home page. Elsewhere: "Mine comes next", with what it waits for |

**Low windows** (560 px high or less: a phone on its side, a page zoomed to 200%) have a layout of their own: the words
have the left half and scroll like paper, the two have the right half and stay whole. The giant leans in from above while
it speaks. On Proof the bar rests on a post, beside the words; on Replay the player stays on the bottom edge. Where even
that is too narrow (under 640 px wide) the words lie on sheets of the ground, in front of the two.

## 8. Checks before a screen is called done

`node checks/home.mjs` plays the home page through; `node checks/pages.mjs` uses the others. Both check every step for
text that is cut off, accessibility faults (axe), console errors and frame rate, at 360, 390, 820, 1440 and 1920 px and at
two laptop sizes with the browser's bars taken off (1366x625, 1536x730), light and dark; low windows with
`--sizes 844x390,683x384,720x360`; `--still` for reduced motion, `--shots` to look at the pictures, which is not optional.

- [ ] Look at every picture, also the ones in the middle of a movement
- [ ] Keyboard only
- [ ] One, many and no items; very long text
- [ ] Would it stand out among the best-designed products? Could another product use it by changing the logo? If so, again
