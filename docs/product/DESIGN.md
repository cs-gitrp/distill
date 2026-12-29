# Distill: Design

**Status:** home, Replay, Proof, Logbook and the two failure pages built · 26 Dec 2026, refined the same day (rooms, depth, the
pass mark, paper; section 3 onwards) · Replaces the "still house" design of 24 Dec (copper, cream paper, a serif with one
italic word), which looked like any other generated page.

## 1. The idea: you are the small one

Distill is about a very large thing teaching a small thing one job. So the site is that: **two creatures made of beads,
and the visitor plays the small one.**

**One bead is one million parameters, always.** The giant (gpt-oss-20b) has 20,915 beads and the small one (Qwen3.5-2B)
has 2,274. Beads have one size, so the difference between the two on screen is the real difference between the models.
Nothing on the site is drawn at another scale "because it looks better".

| What you see | What it stands for |
|---|---|
| Blue giant, pearl small one | the original model, an untrained one |
| A bead turns orange | that part of the small one has learnt the job; when it is sent off, the colour drains away |
| A piece of paper that falls | one question to the app; orange ones go to the small model |
| White paper | what somebody said or wrote: a message, a bill, an entry, a sheet of conditions |
| A hole in the paper | words that lean on something said before; the piece that fits goes there |
| A falling scrap | one real token, never a made-up number of them |
| A white bar on a measuring staff | the pass mark; it was there first, it is sealed, and it can't be moved |
| A string of small beads | a fingerprint: 32 bytes, one bead each, the byte picks colour and size |

**Identity test (hide the logo):** nothing else has a 20,915-bead giant hanging over the page while you do its homework.

**What it must never become:** cream or charcoal with a soft serif and one italic word; copper, brass, gauges, pipes; a
heading over stat cards; grids of rounded boxes; purple gradients and glows; pages that explain instead of letting you do.

## 2. The pages

Each page is one act that can only belong to Distill, done by the visitor.

| Page | The act | What is real in it |
|---|---|---|
| **Home** | Seven chapters: an opening film from one bead to the giant, then you watch, copy, sit the exam, get one question in a hundred, break, and are sent off | The exam cases are the must-pass cases word for word. Missing one of the four that count is a no; getting them all right is still "can't tell", because 3 points need hundreds of questions. The breaking plays a simulated drill: the real rollback code, with answers drawn at random |
| **Replay** | One question is fed to the giant several times: tokens rain on its head, it chews, speaks, and the bill grows on its belly. The run is a table, every call a dish on it. Then the bill is printed | The first five whole runs of the gpt-oss-20b recording, in the words they were typed in (two of them in Hindi or Hinglish), with every token and second |
| **Proof** | A high jump. The giant's head is "as good as the giant", the bar hangs 3 points lower. Pull the bar: it bends, springs back, the giant says no. The same bar as in the exam on Home | Height is measured quality. Three jumps show the lowest, the highest and the measured result; the orange column between them must clear the bar |
| **Logbook** | The string hangs from the headline's full stop. Change a word in an entry: its beads change, the next entry can't hold on, the pages below hang crooked. A forgery is an orange strip pasted over the words | SHA-256 in the browser over the same text Python hashed |
| **No such page** | The wrong address falls on the giant's head. "Never heard of it." Ask it again as often as you like | The address that was asked for |
| **Something broke** | "I slipped." The small one lies on its side, all 2,274 beads of it | One still picture, drawn without WebGL, because the moving one may be what broke |

Still to design, in this language, when their features exist: the board of jobs that could be taken over, the trace of a
single run with personal details removed, live savings, and the approver's own screen.

## 3. Words and bodies share one room

This is the rule everything else on a screen follows from.

- **The words stand first, the bodies take what is left.** The page measures the boxes of its words (`lib/room.ts`) and a
  pose asks for the room beside, below or above them. A longer sentence, a larger font or a lower window moves the two;
  nothing is placed from the size of the window alone. A jump asks how high it may go, and the pose leaves air for it.
- **Words don't travel.** A chapter is a stretch of the page: its words stand still while it is on screen, go before the two
  walk on, and the next ones come when they have arrived. So no headline slides over a face.
- **Never covered:** what one reads or taps, a face (each knows where the other's eyes are and turns or steps aside), the menu.
- **What may overlap, and only on purpose:** the two, with a shadow that says who is in front; and one huge word per page at
  most, that stands behind the small one and across the giant, and turns navy where it does. It stays readable all along.
- **The menu** lies on two plates of the ground's own colour as it is drawn at that moment. On the ground nobody sees them.
  When a body passes behind, they are two clean tabs.

Every chapter has its own composition, and the camera stays the same:

| Chapter | Who stands where |
|---|---|
| You are the small one | Both under a title as wide as the window |
| Watch me first | The giant close to the lens on the right, its word over its own forehead; the small one looks up; the words at the foot of the page |
| Now you | The giant leans in from above on the left, over the small one's shoulder. All words on the right. The jump has the air between them |
| First the bar | The staff between the words and the two; the bar at its height across the giant |
| One in a hundred | A wide shot: words in the sky, the whole floor to run on |
| Break me | The only near and far. The small one alone with the lens, the giant asleep a long way back; after the fall the other way round |
| The end | The small one asleep on the giant's head |

**Tried in the browser and left**, with the real words and the jump: the two side by side in the practice (the jump covered the
giant's eyes; kept for "Watch me first" and the exam), the small one on the giant's head (whoever is still learning doesn't sit on
top; kept for the end), one word through both at full size (the reading text ended up on the giant; kept smaller, once). As pass
marks: a strap round the giant (a headband that measures nothing) and a beam on two rods (a shop sign, no reason to jump).

**Light** comes from the upper left, in front. Whoever stands in front throws a shadow on the one behind, made of darker
beads; both throw one on the ground, which shrinks when they jump. Each gives the other a little of its colour. The small
one is **pearl, not white**: pure white is only where the light falls, so its beads and its eyes keep their edge.
No blur, no glow, no drop shadow under a box.

**Low windows** (560 px high or less: a phone on its side, a page zoomed to 200%) have a layout of their own: the words
have the left half and scroll like paper, the two have the right half and stay whole. Where even that is too narrow (under
640 px wide) the words lie on sheets of the ground, in front of the two.

## 4. Things: few, and each made of something

| Thing | What it is made of | Where |
|---|---|---|
| **The pass mark** | A bar of white enamel, printed in ink, clamped to a staff that counts the points down from the giant's head, with a lead seal. It comes down from the giant's height before anybody jumps. It is thick, throws a shadow on both, bends where it is pulled and goes back to exactly where it was. Beads in the staff show what became of each question or condition. **It has no colour of its own: it is on nobody's side** | Home (exam), Proof. Drawn once: `components/passmark/` |
| **Paper** | Flat and white, no border and no shadow, with one straight corner where it was spoken from. Vague words are cut out of it, and through the hole one sees the ground | messages, the bill (torn off a roll), the sheet of conditions, the logbook's pages |
| **Pieces** | Loose bits of the same paper, as high as the hole. The one that fits turns orange, a taken one leaves its slot | the practice, the exam |
| **The string** | A plumb line from the headline's full stop. Every page is tied to it through an eyelet; 32 beads are its fingerprint | Logbook |
| **The table** | The run from left to right, each call a dish. The blue bead is where you are | Replay |
| **Buttons** | The outline of the two, lying down: rounder above than below. They stretch under a hand and are pressed flat | everywhere |

Before anything else is added: what is it, why does it look like that, and would it survive next to the two? A pill, ring,
stripe, dash or badge that only fills space goes.

## 5. Type and distance

- **Anybody** (OFL), a variable font from very narrow to very wide. The giant speaks in the widest letters
  (`font-stretch: 150%`), the small one in the narrowest (`52%`). Headlines are one line of each. An amount gets wider as
  it grows. **Rethink Sans** (OFL) for everything that is read.
- **Five sizes** for every page, in `app/globals.css`: `--title` (a page's first words), `--lead` (what the giant says, one
  on a screen), `--say` (what one acts on), `--read`, `--note`. **Four distances:** `--in` one thing, `--near` two that
  belong together, `--next` two thoughts, `--apart` two parts. Both follow the height of the window as well as its width.
- Lines of at most 36 em. No word alone on a last line, no name broken in two (`components/Keep.tsx`), a full stop stays
  with its word. Hindi gets more line height and `lang="hi"`.
- **A long record says its point first.** An entry in the Logbook shows its sentences in the order one would ask for them; its
  numbers and names are folded under "The small print" and stay in the fingerprint. Proof tells the cheaper steps that came
  before training ("First, without training") in the same way.
- Words are short and spoken: "Nobody has jumped yet.", "All yours. Wake me if it hurts." No exclamation marks.

## 6. Colour

The ground is one flat, strong colour per chapter and changes as you scroll. No gradients, no cards on it.

| | Mint | Pink | Butter | Sky | Navy |
|---|---|---|---|---|---|
| Light | `#b9e4c9` | `#ffc6d6` | `#ffe08a` | `#bfe0ff` | `#0d1440` |
| Dark | `#0a2a20` | `#3a1424` | `#33280a` | `#0c2438` | `#04061a` |

Ink is `#0d1440` in the light theme and a pale tint of the ground in the dark. The giant is `#2f45ff`, learnt is `#ff5a1f`.
**Orange only ever means "learnt", "yours" or "answered"**; a forged entry is orange because the visitor wrote it. The pass
mark is neither. Letters on the giant are white with a navy rim, like its eyes, or navy when they are huge.
The grounds are written twice, in `app/globals.css` and in each page's own poses; they must stay the same.

## 7. Motion

- Bodies are springs: they squash on landing, dent and ripple where they are touched, blink, and look at what matters (the
  pointer, a falling question, each other). Everything that is grabbed gives and comes back.
- Scrolling only sets where the two should stand. Between chapters they walk there.
- The visitor does every act. When nobody moves for a while in the practice, the giant looks at the right words; it never
  answers for them, and in the exam it gives no help.
- **The aim is 60 frames a second on a GT 730**; `checks/home.mjs` and `checks/pages.mjs` print the rate. One WebGL draw call for each creature, no 3D library; it lowers its own sharpness when
  frames come late. Without WebGL `lib/flat.ts` draws the same two as smooth bodies, with the bar, and everything still works.
- **Less motion:** no film, nothing falls or swings; each step shows its end state and every control still works. The words change
  at once with the bodies between two chapters that stand still, and next to one that scrolls they go first, as with motion.
- On a phone, where bodies share the height with words that scroll, the two come up only when the last word is out of their way.

## 8. How it is put together

`components/stage.ts` moves the two; a page gives it `poses` (where they stand in each chapter, given the room its words
leave) and grounds, through `useStage`. `lib/beads.ts` draws. What a page adds is its own: `replay/rain.ts`,
`logbook/string.ts`; what two pages share stands beside them: `passmark/`, `Through.tsx` (the huge word), `Keep.tsx`.
`data-words` marks the boxes the two keep clear of, `data-held` words that stand still, `data-arrives` words that come
later, `data-on-body` and `data-through` the few that may lie on a body.

## 9. Every state

| State | What is shown |
|---|---|
| No result yet | "Nobody has jumped yet.", blank beads beside each condition, "not in yet". The jump button is called a warm-up |
| Passed, failed, too close | "Cleared.", "Not good enough.", "Too close to call.", with the measured range and what it means |
| Data from a rehearsal | Said beside the numbers, with the name of the model that really answered. `runs.json` carries it. Today none is: the recording is gpt-oss-20b's own |
| A question in another language, a very long one | Shown as it was typed, with the letters' own line height; the two make room |
| Several students, one after another | Proof shows the newest and lists every earlier one below it; home says how many there were and what became of them |
| Approved, then rolled back | "… said yes on …. It ended on …, and the giant has the job again", with the reason from the ledger |
| A call that came back empty | "Nothing came back. It still cost money." |
| Nothing to approve | The button is there; the giant shakes its head and the page says why |
| Planned features | Never on the home page. Elsewhere: "Mine comes next", with what it waits for |

## 10. Checks before a screen is called done

`node checks/home.mjs` plays the home page through; `node checks/pages.mjs` uses the others. At every step, in the middle of the
film, of each jump, pull and break, and on the whole way down the page, both look at **what is really behind every word**
(`checks/see.mjs`): they stop time, take a picture without the letters, and measure the pixels where the letters were. A word
over a body, a bead, another word or a ground it can't be read on is a fault (4.5:1, large letters 3:1). So is one that is cut
off, alone on a last line or under the menu; accessibility faults (axe), console errors, and frames under 60 a second show too.
Sizes: 1564x880, 1564x730, 1366x625, 1024x768, 1920x1080, 820x1180, 390x844, 360x640, 844x390, light and dark; `--still` for
reduced motion, `--keys` without a mouse, `--shots` for the pictures, which is not optional. `tests/poses.test.ts` moves
sentences of any length through every pose and fails when a body or a face is in the way.

- [ ] Look at every picture, also the ones in the middle of a movement
- [ ] Keyboard only
- [ ] One, many and no items; very long text
- [ ] Would each thing on it survive next to the two?
- [ ] Would it stand out among the best-designed products? Could another product use it by changing the logo? If so, again
