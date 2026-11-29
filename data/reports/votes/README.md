# Votes: reports

Tracked output of `votes/pipeline/`. The raw replies (`data/raw_voteringar/`) and
the Parquet tables (`data/votes/`) are gitignored and rebuilt by steps 01 and 02.

| File | Step | What it holds |
|---|---|---|
| `fetch_manifest.json` | 01 | Every stored reply: address, parameters, size, SHA-256, fetch time |
| `build_report.json` | 02 | Per session: votes, kinds, where each date and counter-proposal came from, checks |
| `agreement_by_period.csv` | 03 | Agreement per party pair and electoral term |
| `agreement_by_committee.csv` | 03 | The same per term and committee |
| `agreement_by_session.csv` | 03 | The same per session |
| `agreement_summary.json` | 03 | The definition and how many votes each figure rests on |
| `reconcile_sample.json` | 04 | A seeded sample checked against the published results |

## Definitions

A party's position is what most of its members present took: Ja, Nej or Avstår.
Agreement counts main votes on the decision (`votering` huvud, `avser` sakfrågan
or frågan) where at least one party took Ja and one took Nej. `share` is the
share of those votes where both parties took the same position; `share_both_sides`
counts only votes where both voted Ja or Nej, since a party usually abstains in
the main vote when its own counter-proposal lost the preliminary vote.

## What the source does not have

- The open vote data records main votes only. Preliminary votes between two
  counter-proposals are printed in the chamber's protocols, without a party
  breakdown, and nowhere in the vote list.
- Nine vote ids (seven in 2018/19, two in 2019/20) are shared by the vote on the
  decision and the vote on its reasoning. Step 02 splits them from their member
  rows and keys them `<vote id>/<subject>`.

## Reconciliation

Step 04 drew 4 contested main votes per session (seed 20261129), 36 in all, and
checked each against two published records:

- the vote's published page on data.riksdagen.se, the page riksdagen.se shows as
  "Omröstning": 317 party rows (Ja, Nej, Avstår, Frånvarande), the total row and
  the counter-proposal. No differences.
- the chamber's protocol, from the PDFs cached for the classifier's corpus: 20 of
  the 36 were found, with no difference in any party's four counts. The protocol
  is written apart from the vote database, so this is the independent check. Of
  the 16 not found, 4 (25 November 2026) have no cached protocol and 12 sit in a
  layout the parser does not read (margin text or two columns in the decisions
  section).
