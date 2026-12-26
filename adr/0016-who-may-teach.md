# ADR-0016: Who may teach is decided by the model, the place it ran, and a signature

**Status:** accepted, 26 Dec 2026

## Context

Distill trains small models on what a big model answered. Some terms forbid that, and until now we kept to our table by
hand (L10). Making a program do it raised three questions:

- A recorded call holds the name the app asked for. It doesn't say where the model ran, and in our rehearsals another
  model answers under that name. The same open weights fall under other terms at a provider than on our own machine.
- Some terms allow training on a condition no program can check: that the new model never competes with the provider
  (Groq), or that its name begins with "Llama". Our table said `yes` to Groq, "only for a model that runs inside the
  tenant's own app".
- The id of a training set covered its text only. The same text under another teacher's name, or allowed only by a
  signature, would have been the same set, and a card for one would have fitted the other.

## Decision

- **Whoever builds a set says once for the whole recording** whose it is, where the model ran, and which model was
  behind a name. Every call is then judged by model and place. One that isn't allowed stops the build.
- **`yes` has no conditions.** What a person has to vouch for is an `ask`, and an `ask` is refused like a `no` until the
  tenant signs. So Groq went from a conditional `yes` to `ask`.
- **A signature is a small file:** tenant, provider, model, legal basis, who, when. It counts for exactly that teacher
  and tenant. With a field missing, or one the program doesn't know, it is refused. It goes into the set's report. It
  can't stand in for reading the terms: a teacher that isn't in the table stays refused.
- **The set's id covers who taught it and on what permission,** not the wording or the date of the page, so reading
  unchanged terms again doesn't make another set.

## Alternatives

- *Have the gateway record the provider with every call.* Better in the end, since nobody has to say it. It changes the
  store and the capture format, and one recording has one provider today. Worth it once an app uses two.
- *Keep the conditional `yes` and print the condition.* Nobody would be stopped by it.

## Consequences

Training on DocuMind's real traffic, which Groq mostly answers, needs a file signed by Chandan first. The self-hosted
teacher needs nothing. The program believes what it is told: a wrong word about where a model ran, or a signature by
somebody who may not sign, gets through, though the report shows it. Terms change, so a row is only as good as its date.
