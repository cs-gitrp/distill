import "./alias.mjs";
import assert from "node:assert/strict";
import { test } from "node:test";
const { CHAPTERS, pose } = await import("../components/home/poses.ts");
const { eyes } = await import("../components/stage.ts");
const { Room, touches } = await import("../lib/room.ts");
type Box = import("../lib/room.ts").Box;

const SIZES = [[1564, 880], [1564, 730], [1366, 625], [1920, 1080], [1024, 768], [2560, 1200], [390, 844], [360, 740], [820, 1180]] as const;
/** Words as a page may have them: a column on the left (on a phone the full width), from a line to a lot of text. */
const columns = (W: number, H: number, tall: boolean) =>
  [0.12, 0.3, 0.5].flatMap((high) => (tall ? [0.9] : [0.24, 0.4]).map((wide): Box => ({ left: W * 0.032, top: H * 0.13, right: W * (0.032 + wide), bottom: H * (0.13 + high) })));

test("wherever the words end, both bodies stand clear of them", () => {
  const faults: string[] = [];
  // `copy` has its words right of the two, and `exam` has them left of the staff: they are checked in the browser
  for (const chapter of CHAPTERS.filter((c) => c !== "copy" && c !== "exam"))
    for (const [W, H] of SIZES) {
      const tall = new Room(W, H).tall;
      for (const box of columns(W, H, tall))
        for (const act of [0, 1]) {
          const p = pose(chapter, new Room(W, H, [box], 64), act);
          for (const who of ["big", "small"] as const) if (touches(p[who], box)) faults.push(`${chapter} ${W}x${H}, act ${act}: the ${who} one touches words that end at ${Math.round(box.right)}, ${Math.round(box.bottom)}`);
        }
    }
  assert.deepEqual(faults, []);
});

test("nobody stands in front of the giant's eyes, and its eyes stay on the screen", () => {
  for (const chapter of CHAPTERS)
    for (const [W, H] of SIZES) {
      const box = columns(W, H, new Room(W, H).tall)[1]!;
      const words = chapter === "copy" && W > H ? { ...box, left: W * 0.45, right: W * 0.85 } : box;
      const p = pose(chapter, new Room(W, H, [words], 64), 0);
      if (!p.nearer) assert.ok(!touches(p.small, eyes(p.big)), `${chapter} ${W}x${H}`);
      const e = eyes(p.big);
      assert.ok(e.left > -W * 0.02 && e.right < W * 1.02 && e.top > -1, `${chapter} ${W}x${H}: eyes from ${Math.round(e.left)} to ${Math.round(e.right)}, top ${Math.round(e.top)}`);
    }
});
