/** What a run gives back can go on working long after it: a generator, a stream, an answer made of one. Whoever goes
 * through it is outside the run, so here every step of it is taken inside. */

type Inside = <T>(step: () => T) => T;

export function follow<T>(made: T, inside: Inside, warn: (message: string) => void): T {
  try {
    return followed(made, inside, warn);
  } catch (e) {
    warn(`distill: a run can't follow what its work gave back, so later calls of it don't belong to it (${(e as Error)?.name})`);
    return made;
  }
}

function followed(made: any, inside: Inside, warn: (message: string) => void): any {
  if (typeof made !== "object" || made === null) return made;
  if (plain(made, Promise)) return made.then((later: unknown) => follow(later, inside, warn));
  if (typeof made.next === "function") {
    for (const step of ["next", "return", "throw"]) {
      const own = made[step];
      if (typeof own !== "function") continue;
      const value = (...said: unknown[]) => inside(() => own.apply(made, said));
      Object.defineProperty(made, step, { value, configurable: true, writable: true });
    }
  } else if (plain(made, ReadableStream)) {
    return read(made, inside);
  } else if (plain(made, Response) && made.body && !made.bodyUsed) {
    const body = read(made.body, inside);
    if (body !== made.body) return new Response(body, made);
  }
  return made;
}

/** Exactly one of these, with nothing added: a copy of anything else would not have all that the app expects of it. */
function plain(made: object, kind: unknown): boolean {
  // Node writes the `constructor` on the streams it makes itself, and in Node 20 only that says what they are
  return made.constructor === kind && Object.keys(made).every((name) => name === "constructor");
}

/** The same stream, but read inside the run, and only when somebody reads it. */
function read(stream: ReadableStream, inside: Inside): ReadableStream {
  if (stream.locked || givesBytes(stream)) return stream;
  const from = stream.getReader();
  return new ReadableStream(
    {
      async pull(to) {
        const { done, value } = await inside(() => from.read());
        if (done) to.close();
        else to.enqueue(value);
      },
      cancel: (why) => inside(() => from.cancel(why)),
    },
    { highWaterMark: 0 },
  );
}

/** What the platform makes of a text or of an answer from the network. No code of the app runs when that is read, and it
 * is best left alone: a copy would be sent without its length. */
function givesBytes(stream: ReadableStream): boolean {
  try {
    stream.getReader({ mode: "byob" }).releaseLock();
    return true;
  } catch {
    return false;
  }
}
