import assert from "node:assert/strict";
import { test } from "node:test";
import { low, reach, Room, touches, upright } from "../lib/room.ts";

const words = (left: number, top: number, right: number, bottom: number) => ({ left, top, right, bottom });

test("a body reaches as far as it is wide between two heights, and nowhere above its head", () => {
  const b = { x: 500, y: 500, r: 100 };
  assert.equal(reach(b, 0, 390), 0);
  assert.ok(reach(b, 395, 410) < 50, "near the top of its head it is narrow");
  assert.ok(reach(b, 400, 600) > 100, "it is wider than its radius near the ground");
});

test("words beside a body touch it only where the body is", () => {
  const b = { x: 500, y: 500, r: 100 };
  assert.ok(touches(b, words(200, 480, 420, 520)));
  assert.ok(!touches(b, words(200, 480, 380, 520)));
  assert.ok(touches(b, words(200, 480, 380, 520), 20), "with air around it");
  assert.ok(!touches(b, words(420, 401, 455, 405)), "beside the narrow top of its head there is room");
});

test("a body steps aside for longer words, and stays where it is for short ones", () => {
  const me = { x: 700, y: 500, r: 100 };
  const near = (right: number) => new Room(1500, 800, [words(50, 300, right, 600)]).beside(me, 1, 30);
  assert.equal(near(300).x, 700);
  const pushed = near(700);
  assert.ok(pushed.x > 820 && !touches(pushed, words(50, 300, 700, 600), 25));
});

test("a body that can't step aside goes down until it is clear", () => {
  const room = new Room(1500, 800, [words(50, 100, 1400, 420)]);
  const b = room.below({ x: 700, y: 450, r: 100 }, 20);
  assert.ok(b.y - b.r >= 415 && !touches(b, room.words[0]!, 20));
});

test("a jump ends under the words over its head, or under the menu", () => {
  const me = { x: 700, y: 600, r: 80 };
  assert.equal(new Room(1500, 800, [], 64).above(me, 10), 600 - 80 - 64 - 10);
  assert.equal(new Room(1500, 800, [words(600, 200, 800, 300)], 64).above(me, 10), 600 - 80 - 300 - 10);
  assert.equal(new Room(1500, 800, [words(50, 200, 400, 300)], 64).above(me, 10), 600 - 80 - 64 - 10, "words further away don't count");
  assert.equal(new Room(1500, 800, [words(600, 200, 800, 515)], 64).above(me, 10), 0);
});

test("the words' lower edge is asked for a part of the window", () => {
  const room = new Room(1000, 800, [words(20, 100, 900, 200), words(20, 220, 400, 500)], 64);
  assert.equal(room.under(), 500);
  assert.equal(room.under(450), 200);
  assert.equal(room.under(950), 64);
});

test("phones, tablets held upright and low windows are told apart like in the style sheets", () => {
  assert.deepEqual([upright(390, 844), upright(820, 1180), upright(1024, 768), upright(844, 390)], [true, true, false, false]);
  assert.deepEqual([low(844, 390), low(390, 500), low(1366, 625)], [true, false, false]);
});
