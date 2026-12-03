# Maktspråk / Protokollet

The public site at [maktsprak.se](https://maktsprak.se), for a fine-tuned KB-BERT
classifier that reads Swedish Riksdag speeches and names the party speaking. The
reported score counts only politicians who appear in training under no name, so it
measures generalisation to people the model never saw.

This directory is the Next.js frontend of the
[maktsprak](https://github.com/MartinBlomqvistDev/maktsprak) repository. The ETL,
the PDF parser, the training and the search live in the rest of the repository.
The analysis pages read precomputed JSON in `src/data/`, written by
`scripts/build_site_data.py`; the site never queries a database to render a page.
Two routes proxy to services on Cloud Run: `/api/predict` to the FastAPI inference
service and `/api/fraga` to the search service behind Fråga protokollet.

## Design

A newspaper page: white ground and black ink, rules between sections, square
corners, a centred masthead with the menu beneath it and one amber accent. One face,
Schibsted Grotesk (SIL OFL), carries headings, text and figures. The amber sits at
least 20 degrees of hue from every party colour, so no piece of chrome reads as a
party. The eight party colours appear only as data, with their lightness tuned so
that every pair stays apart under simulated colour blindness.

Tokens live in [`src/app/globals.css`](src/app/globals.css); both light and dark
themes are fully specified (`prefers-color-scheme` plus a `data-theme` override for
the manual toggle).

## Stack

- Next.js 16 (App Router), TypeScript, Tailwind v4
- Recharts for the analysis charts
- Route handlers that keep the services' addresses and secrets on the server

## Development

```bash
npm install
cp .env.example .env.local   # every variable is optional locally
npm run dev
npm run lint
npm test
npm run build
```

Without `INFERENCE_SERVICE_URL`, `/api/predict` answers HTTP 501 with a typed "not
connected" response, and the demo on the front page says so. Without
`SEARCH_SERVICE_URL` and `SEARCH_SHARED_SECRET`, `/api/fraga` does the same.

## Routes

| Route | What it shows |
|---|---|
| `/` | The live classifier demo and how the model was built |
| `/partierna` | Each party's most distinctive words (Fightin' Words) |
| `/utveckling` | How the chamber's language shifts year by year |
| `/fraga` | Fråga protokollet: search over the record, quoted verbatim with speaker, party, date and link |
| `/llm` | Which party do frontier language models write like? |
| `/metod` | The speaker-independent split, why a row-based split leaks, and the figures |
| `/riktmarke` | KB-BERT against frontier LLMs on the same held-out set |

## Deploy

Vercel builds the site on every push to `main`, with the environment variables in
`.env.example`.
