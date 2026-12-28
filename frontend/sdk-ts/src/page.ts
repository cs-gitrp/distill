/** What a web page or a phone app gets instead: everything in there can be read by whoever uses it, and the key would let
 * them send calls on the app's account. */

import type * as real from "./index.js";

export { NotForgotten } from "./forget.js";
export type { About, Id, Options, Outcome, Provider, Run, Whom } from "./index.js";

export type Distill = real.Distill;
export const Distill = class {
  constructor() {
    throw new Error(
      "Distill's key is a secret, and anybody can read what is in a page or an app. Call the model from your server, " +
        "and let the page send it the run's id and the outcome.",
    );
  }
} as unknown as typeof real.Distill;
