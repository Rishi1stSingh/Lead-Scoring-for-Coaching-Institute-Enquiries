# Frontend guide (for the interview)

This folder holds the React + TypeScript dashboard. It talks to the FastAPI backend in the project root. It never calculates a prediction itself.

## How to run

```bash
cd frontend
npm install
npm run dev
```

Open http://127.0.0.1:5173 . The backend must run first on port 8000 (see root README). If the backend is off, the dashboard shows a red banner with a Retry button.

## File map

| File | What it does |
|---|---|
| `src/main.tsx` | Starts React and renders `<App />`. |
| `src/App.tsx` | Header, API health pill, and the two tabs (Dashboard / Add new enquiry). Page choice is simple state, no router. |
| `src/types/api.ts` | TypeScript types that mirror the API JSON exactly. |
| `src/services/api.ts` | Axios calls (`GET /health`, `POST /predict`, `POST /predict-batch`) and friendly error text. Base URL comes from `VITE_API_URL`. |
| `src/data/sampleLeads.ts` | 50 synthetic sample leads for the demo (hand-written cases + training rows). The consumed final-test set is never used. |
| `src/hooks/usePredictions.ts` | Scores all sample leads once via the API. Strips `enquiry_id`/`outcome` before sending. Handles loading and error states. |
| `src/components/StatCard.tsx` | One headline number card. |
| `src/components/Filters.tsx` | Search, course, source, priority and score-range filters. |
| `src/components/LeadTable.tsx` | Enquiry table, sorted by score descending. Click a row to open it. |
| `src/components/LeadDetail.tsx` | Selected lead: score, probability, priority, three reasons, next action, raw values. |
| `src/components/Charts.tsx` | Priority pie chart and average-score-by-course bar chart (Recharts). |
| `src/components/NewEnquiryForm.tsx` | The ten-field form. Validates numbers, shows loading/error/success, displays the API result. |
| `src/pages/DashboardPage.tsx` | Overview page wiring cards, charts, filters, table and detail together. |
| `src/pages/NewEnquiryPage.tsx` | Page holding the form. |

## Data flow in plain words

1. The dashboard loads `SAMPLE_LEADS` (display data only).
2. `usePredictions` sends each lead's ten features to `POST /predict`.
3. The API returns probability, score, priority, three reasons and next action.
4. Cards, charts, table and detail panel show those API results. Nothing is predicted in the browser.

## Environment variable

`VITE_API_URL` sets the API base URL. Default is `http://127.0.0.1:8000`, so the local demo needs no `.env` file. In Vercel production it is set to `https://lead-scoring-for-coaching-institute.onrender.com`. The old name `VITE_API_BASE_URL` is still accepted. See `.env.example`.

## Build check

```bash
npm run build
```

This type-checks with TypeScript and builds the production bundle into `dist/`.
