// The same request in turns: straight to the provider, through the server alone, and through the front. One after the
// other within milliseconds, so whatever else the machine does hits all of them. RATE is what Distill gets a second.
// With WARM, the first seconds of one steady stream of requests are not counted. With MARK, each request names its user
// and its conversation, as the app of somebody who may delete things has to, and can be looked for in the store.
import http from "k6/http";
import exec from "k6/execution";
import { Counter, Trend } from "k6/metrics";

const [RATE, SECONDS, ROUNDS] = [Number(__ENV.RATE), Number(__ENV.SECONDS), Number(__ENV.ROUNDS)];
const [WARM, MARK, VUS] = [Number(__ENV.WARM || 0), __ENV.MARK, Number(__ENV.VUS || 1500)];
const WAYS = { direct: 30090, server: 30081, front: 30080 };
const TURNS = __ENV.TURNS.split(" ");
const names = Object.keys(WAYS);
const took = {};
for (const way of names) {
  took[way] = new Trend(way, true);
  for (let r = 0; r < ROUNDS; r++) took[way + r] = new Trend(`${way}_${r}`, true);
}
const SAID = [0, 429, 500, 502, 503, 504]; // 0: no answer at all within a minute
const why = Object.fromEntries(SAID.map((status) => [status, new Counter(`said_${status}`)]));
const ALL = (RATE * TURNS.length) / TURNS.filter((way) => way !== "direct").length;
const failed = Object.fromEntries(names.map((way) => [way, new Counter(`${way}_failed`)]));

export const options = {
  discardResponseBodies: true,
  summaryTrendStats: ["count", "med", "p(95)", "p(99)", "max"],
  scenarios: WARM ? { ask: steady(WARM + SECONDS) } : {
    warm: { executor: "constant-arrival-rate", exec: "warm", rate: ALL, timeUnit: "1s", duration: "10s", preAllocatedVUs: 750 },
    ask: Object.assign(steady(SECONDS), { startTime: "11s" }),
  },
};

function steady(seconds) { // so many requests can be open at once; what can't be sent any more is counted
  const often = { rate: ALL * 4, timeUnit: "4s", duration: `${seconds}s` }; // k6 takes no 62.5 a second
  return Object.assign(often, { executor: "constant-arrival-rate", preAllocatedVUs: VUS, gracefulStop: WARM ? "65s" : "30s" });
}

const text = `take ${__ENV.TAKES} s. ` + "How long does one have to report water damage in the basement? ".repeat(64); // 4 KB
const say = (content) => JSON.stringify({ model: "big", messages: [{ role: "user", content }] });
const [body, warming] = [say(text), say(`warm ${text}`)];
const headers = { "Content-Type": "application/json", Authorization: `Bearer ${__ENV.KEY}` };

function ask(n, what = body) {
  const way = TURNS[n % TURNS.length];
  const whose = MARK ? { "X-Distill-User": `u${n % 500}`, "X-Distill-Conversation": `${MARK}-${what === body ? "" : "warm-"}${n}`, "X-Distill-Sources": "none" } : {};
  const r = http.post(`http://127.0.0.1:${WAYS[way]}/v1/chat/completions`, what, { headers: Object.assign(whose, headers) });
  return [way, r];
}

export function warm() {
  ask(exec.scenario.iterationInTest);
}

export default function () {
  const n = exec.scenario.iterationInTest;
  const now = exec.instance.currentTestRunDuration / 1000 - WARM;
  if (WARM && now < 0) return void ask(n, warming);
  const [way, r] = ask(n);
  if (r.status !== 200) {
    failed[way].add(1);
    return (why[r.status] ?? why[500]).add(1);
  }
  const gone = WARM ? now / SECONDS : n / (ALL * SECONDS);
  const round = Math.min(ROUNDS - 1, Math.floor(gone * ROUNDS));
  took[way].add(r.timings.duration);
  took[way + round].add(r.timings.duration);
}

export function handleSummary(data) {
  return { [__ENV.OUT]: JSON.stringify(data.metrics) };
}
