import { big, low, right, SCALE, small, upright, type Pose, type Who } from "../stage";

export const CHAPTERS = ["you", "watch", "copy", "exam", "hundred", "broken", "end"] as const;
export type Chapter = (typeof CHAPTERS)[number];

/** The same colours as in app/globals.css. */
export const GROUND: Record<"light" | "dark", Record<Chapter, string>> = {
  light: { you: "#b9e4c9", watch: "#ffc6d6", copy: "#b9e4c9", exam: "#ffe08a", hundred: "#bfe0ff", broken: "#0d1440", end: "#ffc6d6" },
  dark: { you: "#0a2a20", watch: "#3a1424", copy: "#0a2a20", exam: "#33280a", hundred: "#0c2438", broken: "#04061a", end: "#3a1424" },
};

/** Where both stand in each chapter, for a screen of this size. The small one's radius is always `big.r / SCALE`. */
export function pose(chapter: Chapter, W: number, H: number): Pose {
  const tall = upright(W, H);
  const floor = (r: number) => H - r * 0.86;
  const side = low(W, H) ? right(W, H) : null;

  // bent over you: only its face hangs into the picture, and you look up from the bottom edge
  const over = (more: Partial<Who> = {}, mine: Partial<Who> = {}): Pose => {
    const chin = H * (tall ? 0.235 : side ? 0.42 : 0.265);
    const r = side ? side.r : tall ? W * 0.95 : Math.max(H * 0.95, W * 0.5);
    const eye = chin * 0.27;
    const you = r / SCALE;
    const x = side ? side.x : W / 2;
    return {
      big: big(x, chin - r, r, { up: (chin * 0.47) / r - 1, eye: eye / r, gap: (eye * 1.45) / r, lid: 0.16, tilt: -0.06, pitch: 0.6, ...more }),
      small: side ? small(x, side.floor, you, mine) : small(W / 2, H + you * (tall ? (H > 740 ? -0.25 : 0.25) : 0.28), you, { up: 0.6, ...mine }),
    };
  };
  switch (chapter) {
    case "you": {
      if (side) return { big: big(side.x, H * 0.3 + side.r, side.r, { lid: 0.3, tilt: -0.12 }), small: small(side.me, side.floor, side.you) };
      const r = tall ? W * 0.78 : Math.max(W * 0.4, H * 0.62);
      return tall
        ? { big: big(W * 0.29, H * 0.67 + r, r, { lid: 0.3, gap: 0.165 }), small: small(W * 0.82, floor(r / SCALE), r / SCALE) }
        : { big: big(W * 0.56, H * 0.47 + r, r, { lid: 0.3, tilt: -0.12 }), small: small(W - (r / SCALE) * 1.16, floor(r / SCALE), r / SCALE) };
    }
    case "watch":
      return over({ lid: 0.34, tilt: -0.12 }, { lid: 0 });
    case "copy":
      return over();
    case "exam":
      return over({ lid: 0.05, tilt: -0.18 }, { tilt: 0.2 });
    case "hundred":
    case "broken": {
      if (side && chapter === "broken") return { big: big(side.x, H * 0.4 + side.r, side.r, { lid: 0.2 }), small: small(side.me, side.floor, side.you) };
      const r = tall ? W * 0.56 : Math.min(H * 0.6, W * 0.4);
      return { big: big(W * (tall ? 0.86 : 0.84), H * (tall ? 0.74 : 0.5) + r, r, { lid: 0.2 }), small: small(W * (tall ? 0.24 : chapter === "hundred" ? 0.3 : 0.52), floor(r / SCALE), r / SCALE) };
    }
    case "end": {
      if (side) return { big: big(side.x, H * 0.4 + side.r, side.r, { lid: 1, tilt: 0 }), small: small(side.me, side.floor, side.you, { lid: 1 }) };
      const r = Math.min(W * (tall ? 0.62 : 0.4), H * 0.62);
      return { big: big(W * (tall ? 0.38 : 0.42), H * (tall ? 0.74 : H < 800 ? 0.72 : 0.62) + r, r, { lid: 1, tilt: 0 }), small: small(W * (tall ? 0.85 : 0.74), floor(r / SCALE), r / SCALE, { lid: 1 }) };
    }
  }
}

/** Half the width of the forehead that hangs over the page, at the height of the menu: the menu has to fit on it. */
export function brow(W: number, H: number) {
  const { y, r } = pose("copy", W, H).big;
  return Math.sqrt(Math.max(0, r * r - (52 - y) ** 2)) - 18;
}
