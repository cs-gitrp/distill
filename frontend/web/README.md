# web

The web app (Next.js, PLAN days 17-18): two creatures made of beads at true scale, and the visitor plays the small one.
Designed first, see [DESIGN](../../docs/product/DESIGN.md).

`npm run dev` serves it on port 3210. Checks: `npm test`, `npm run build`, `npm run types`, and the browser checks in
`checks/` (DESIGN, section 8). What it shows comes from `data/`.

`npm run build` also writes into every page what it may load and run (`tools/policy.mjs`). A new kind of thing in a page,
such as a picture from another site or an answer from the gateway, has to be allowed there. `checks/policy.mjs` opens each
built page in a real browser on every change and plants four attacks that have to be stopped.
