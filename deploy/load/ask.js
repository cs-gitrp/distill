// The same request in turns: straight to the provider, through the server alone, and through the front. One after the
// other within milliseconds, so whatever else the machine does hits all of them. RATE is what Distill gets a second.
import http from "k6/http";
import exec from "k6/execution";
import { Counter, Trend } from "k6/metrics";

const [RATE, SECONDS, ROUNDS] = [Number(__ENV.RATE), Number(__ENV.SECONDS), Number(__ENV.ROUNDS)];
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
  scenarios: {
    warm: { executor: "constant-arrival-rate", exec: "warm", rate: ALL, timeUnit: "1s", duration: "10s", preAllocatedVUs: 750 },
    ask: {
      executor: "constant-arrival-rate",
      startTime: "11s",
      rate: ALL,
      duration: `${SECONDS}s`,
      preAllocatedVUs: 1500, // so many requests can be open at once; what can't be sent any more is counted
    },
  },
};

const text = `take ${__ENV.TAKES} s. ` + "How long does one have to report water damage in the basement? ".repeat(64); // 4 KB
const body = JSON.stringify({ model: "big", messages: [{ role: "user", content: text }] });
const headers = { "Content-Type": "application/json", Authorization: `Bearer ${__ENV.KEY}` };

function ask(n) {
  const way = TURNS[n % TURNS.length];
  const r = http.post(`http://127.0.0.1:${WAYS[way]}/v1/chat/completions`, body, { headers });
  return [way, r];
}

export function warm() {
  ask(exec.scenario.iterationInTest);
}

export default function () {
  const n = exec.scenario.iterationInTest;
  const [way, r] = ask(n);
  if (r.status !== 200) {
    failed[way].add(1);
    return (why[r.status] ?? why[500]).add(1);
  }
  const round = Math.min(ROUNDS - 1, Math.floor((n / (ALL * SECONDS)) * ROUNDS));
  took[way].add(r.timings.duration);
  took[way + round].add(r.timings.duration);
}

export function handleSummary(data) {
  return { [__ENV.OUT]: JSON.stringify(data.metrics) };
}
