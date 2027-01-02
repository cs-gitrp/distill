# Security

Distill stands between an app and its language models. It holds the keys of model providers in memory, and records of what
people asked, with personal details removed. So a hole here matters, also while this is one person's prototype without
customers.

## Reporting a hole

Please use **Security → Report a vulnerability** on this repository. Only the maintainer sees it. Say what you did, what
happened, and what somebody could do with it. Please don't open a public issue, and don't try it on the hosted prototype
with anybody's data but your own. You get an answer within a week. There is no bounty; you are named in the fix if you want.

Only the newest `main` is looked after.

## What we most want to hear about

- one app or customer reading, changing or deleting what belongs to another
- a provider's key, or an app's key, in a log, an answer, an error or a file
- personal details that reach the disk, or a training set, although they should have been removed
- something deleted that is still there or comes back
- a switch to a small model that no person approved, or an exam opened without a plan
- text inside a recorded conversation that makes the Engineer, or a tool, do something

## What is in place

- Every key belongs to one app. The key that approves a switch is another one. Keys are compared in constant time and
  never written down.
- Nothing is stored before the scrubber has seen it. What it still misses is written in [EVALS](docs/product/EVALS.md)
  §2, and until its bars are met no real person's records are taken in.
- Every change is scanned for secrets, and its tests include attacks written by somebody who didn't write the code.
- Our packages are fixed in lock files and checked for known holes each week and with every change to them. Actions and
  images are named by hash.
- Our own models are safetensors or GGUF files and are known by the hash of their weights. The model that finds names is
  published as a PyTorch file only: it is read by the loader that runs no code, at a fixed revision.
- Each page of the web app says itself what it may load and run: only what belongs to the site, and scripts only by hash.
  A browser tries that on every change.

## What isn't

No outside audit, no signed releases, no list of parts (SBOM). Packages that only training jobs on Kaggle use are fixed to
a version in the job itself, and not scanned. The [threat model](docs/product/TRD.md#16-security-and-privacy) says what is
built and what is only planned.
