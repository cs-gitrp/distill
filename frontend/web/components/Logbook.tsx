"use client";
import { useRef, useState } from "react";
import book from "@/data/ledger.json";
import { holds, read, type Line } from "@/lib/ledger";
import { forge, headline, paths, rest, STAMPS } from "@/lib/logbook";
import { day } from "@/lib/still";
import css from "./logbook.module.css";

const REPO = "https://github.com/cs-gitrp/distill/blob/main/";
type Mark = "holds" | "broken" | "after";

/** The ledger as a book. The chain in the margin is checked here, in the browser, from the same texts Python hashed. */
export function Logbook() {
  const [lines, setLines] = useState<Line[]>(book);
  const [marks, setMarks] = useState<Mark[]>([]);
  const [busy, setBusy] = useState(false);
  const [forging, setForging] = useState<number | null>(null);
  const pen = useRef<HTMLTextAreaElement>(null);
  const forged = lines.findIndex((l, i) => l.text !== book[i]!.text);
  const broken = marks.indexOf("broken");
  const done = marks.length === lines.length && !busy;

  const check = async (all = lines) => {
    setBusy(true);
    setMarks([]);
    const quick = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const each = quick ? 0 : Math.max(60, Math.min(420, 2600 / all.length));
    let bad = false;
    for (let i = 0; i < all.length; i++) {
      if (each) await new Promise((r) => setTimeout(r, each));
      const good: boolean = !bad && (await holds(all, i));
      const mark: Mark = good ? "holds" : bad ? "after" : "broken";
      bad ||= !good;
      setMarks((m) => [...m, mark]);
    }
    setBusy(false);
  };
  const restore = () => {
    setLines(book);
    setMarks([]);
    setForging(null);
  };
  const write = (i: number) => {
    const said = pen.current?.value.trim();
    setForging(null);
    if (!said) return;
    const next = lines.map((l, j) => (j === i ? { ...l, text: forge(book[i]!.text, read(book[i]!), said) } : l));
    setLines(next);
    void check(next);
  };

  return (
    <div className={`wrap ${css.room}`}>
      <header className={css.intro}>
        <h1>
          Written in <em>ink</em>
        </h1>
        <div>
          <p className="lead">
            Each test is written here <strong>before it runs</strong>, with the score it has to reach. The result comes after, good or bad. Every entry carries the fingerprint of the one
            before it, so an old page can't be changed quietly.
          </p>
          <div className={css.act}>
            <button className={css.check} onClick={() => check()} disabled={busy}>
              {busy ? "Checking" : "Check the chain"}
            </button>
            {forged >= 0 && (
              <button className={css.plain} onClick={restore} disabled={busy}>
                Put the real words back
              </button>
            )}
            <p role="status" className="small" data-bad={(done && broken >= 0) || undefined}>
              {!done
                ? "Your browser works out every fingerprint again. Or change an entry first, and see."
                : broken < 0
                  ? `All ${lines.length} entries hold. Nothing was changed, removed or moved.`
                  : `Entry ${broken + 1} doesn't fit its fingerprint, so nothing from there on can be trusted.`}
            </p>
          </div>
        </div>
      </header>

      <ol className={css.book}>
        {lines.map((line, i) => {
          const e = read(line);
          return (
            <li key={e.seq} id={`entry-${e.seq}`} data-mark={marks[i]} data-kind={e.kind} data-forged={i === forged || undefined}>
              <div className={css.when}>
                <time dateTime={e.at}>{day(e.at.slice(0, 10))}</time>
                <span className="mono">{e.at.slice(11, 16)} UTC</span>
              </div>
              <div className={css.link} aria-hidden="true">
                <svg viewBox="0 0 28 28">
                  <circle cx="14" cy="14" r="11" />
                  {marks[i] === "holds" && <path d="M8.500 14.500 12.500 18.500 19.500 10" />}
                  {marks[i] === "broken" && <path d="M9.500 9.500 18.500 18.500 M18.500 9.500 9.500 18.500" />}
                </svg>
              </div>
              <article>
                <p className={css.kind}>
                  <span className="stamp">{STAMPS[e.kind]}</span>
                  <span className="small">Entry {e.seq}</span>
                </p>
                {forging === i ? (
                  <form
                    className={css.forge}
                    onSubmit={(ev) => {
                      ev.preventDefault();
                      write(i);
                    }}
                  >
                    <label htmlFor="forge">Change what entry {e.seq} says</label>
                    <textarea
                      id="forge"
                      ref={pen}
                      defaultValue={headline(e)}
                      rows={3}
                      maxLength={600}
                      autoFocus
                      onKeyDown={(k) => {
                        if (k.key === "Escape") setForging(null);
                        if (k.key === "Enter" && !k.shiftKey) {
                          k.preventDefault();
                          write(i);
                        }
                      }}
                    />
                    <div>
                      <button className={css.check}>Write it in and check</button>
                      <button type="button" className={css.plain} onClick={() => setForging(null)}>
                        Leave it
                      </button>
                    </div>
                  </form>
                ) : (
                  <h2>{headline(e)}</h2>
                )}
                <dl>
                  {rest(e).map(([name, text]) => (
                    <div key={name}>
                      <dt>{name}</dt>
                      <dd>
                        {paths(text).map((p, k) =>
                          p.path ? (
                            <a key={k} href={REPO + p.path}>
                              {p.text}
                            </a>
                          ) : (
                            p.text
                          ),
                        )}
                      </dd>
                    </div>
                  ))}
                </dl>
                <footer>
                  <span className="mono" title={line.hash}>
                    {line.hash.slice(0, 4)} {line.hash.slice(4, 8)} {line.hash.slice(8, 12)}
                  </span>
                  {forging !== i && (
                    <button className={css.plain} disabled={busy} onClick={() => setForging(i)}>
                      Forge this entry
                    </button>
                  )}
                </footer>
              </article>
            </li>
          );
        })}
      </ol>
      <p className={`small ${css.end}`}>
        A forger could write a new fingerprint too. Then the next entry, which still carries the old one, gives it away. For the newest entry, the public history on GitHub does that job. What you change here stays in your browser.
      </p>
    </div>
  );
}
