import { Fragment } from "react";
import { paths, rest } from "@/lib/logbook";
import type { Entry } from "@/lib/types";
import { keep } from "./Keep";
import css from "./fields.module.css";

export const REPO = "https://github.com/cs-gitrp/distill/blob/main/";

/** What an entry says, with its files as links. A link breaks as a whole, and keeps the comma after it. */
export function Said({ text }: { text: string }) {
  const all = paths(text);
  return all.map((p, k) => {
    const mark = /^[;,.)]+/;
    if (!p.path) return <Fragment key={k}>{keep(all[k - 1]?.path ? p.text.replace(mark, "") : p.text)}</Fragment>;
    return <span key={k} className={css.path}><a href={REPO + p.path}>{p.text}</a>{all[k + 1]?.text.match(mark)?.[0]}</span>;
  });
}

/** An entry of the logbook: its sentences first, in the order somebody would ask for them. Numbers, settings and
 *  fingerprints are for whoever checks it, and wait behind one line. */
export function Fields({ entry, without, small }: { entry: Entry; without?: string[]; small?: boolean }) {
  const all = rest(entry, without);
  const [told, print] = [all.filter((f) => !f.small), all.filter((f) => f.small)];
  const list = (fields: typeof all) => fields.map(({ name, says }) => (
    <div key={name}>
      <dt>{name}</dt>
      <dd>{typeof says === "string" ? <Said text={says} /> : <ul>{says.map((s, i) => <li key={i}><Said text={s} /></li>)}</ul>}</dd>
    </div>
  ));
  return (
    <div className={css.fields} data-small={small || undefined}>
      {told.length > 0 && <dl>{list(told)}</dl>}
      {print.length > 0 && (
        <details>
          <summary>The small print</summary>
          <dl>{list(print)}</dl>
        </details>
      )}
    </div>
  );
}
