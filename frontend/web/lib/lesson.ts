/** One question from the must-pass set, taken apart so it can be answered by pointing. */
export type Case = {
  id: string;
  asked: string;
  /** The app's last answer; what is in braces can be pointed at. */
  answer: string[];
  /** The next message: before the vague words, the vague words, after them. */
  message: [string, string, string];
  right: string;
  teacher_fails?: boolean;
};

export const pick = (piece: string) => (piece.startsWith("{") ? piece.slice(1, -1) : null);
export const plain = (c: Case) => c.answer.map((p) => pick(p) ?? p).join("");
export const said = (c: Case) => c.message.join("");

/** How many questions can show a difference of `margin`, when the two disagree on a share of them. The same sum as
 *  `goldens_needed` in backend/evals: a 95% interval and 80% power. */
export const needed = (disagree = 0.05, margin = 0.03) => Math.ceil(((1.96 + 0.84) ** 2 * disagree) / margin ** 2);
