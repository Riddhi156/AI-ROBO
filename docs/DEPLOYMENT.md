# Deploying to Vercel

The deployed app is `public/` (static), `api/` (Python functions), `advisor/`,
`artifacts/snapshot.json` and `requirements.txt` (NumPy). Training code and data are excluded by
`.vercelignore`.

## 1. Deploy

```powershell
npx vercel login
```
```powershell
npx vercel --prod
```

Accept the defaults (framework preset "Other"). No build command is needed.

## 2. Check

Replace the host with yours:

```powershell
Invoke-RestMethod "https://YOUR-APP.vercel.app/api/portfolio?amount=10000&risk=moderate"
```

## 3. Connect Dialogflow ES

1. Build the agent with your deployed URL:
   ```powershell
   .venv\Scripts\python scripts\build_dialogflow.py https://YOUR-APP.vercel.app
   ```
2. In the [Dialogflow ES console](https://dialogflow.cloud.google.com/) create an agent, open
   **Settings → Export and Import → Restore from ZIP**, and upload `dialogflow/agent.zip`.
3. Open **Fulfillment** and confirm the webhook URL ends in `/api/dialogflow`.
4. To show Google's chat widget on the site, enable **Integrations → Dialogflow Messenger**, then
   set `DIALOGFLOW_AGENT_ID` (the `agent-id` in the embed snippet) in Vercel and redeploy. Enabling
   it lets anyone who has the agent id talk to the agent.

The site's own chat box works without Dialogflow.

## Environment variables (all optional)

| Name | Where | Purpose |
|---|---|---|
| `DIALOGFLOW_WEBHOOK_TOKEN` | Vercel, and locally when building the agent | Rejects webhook calls without this secret |
| `DIALOGFLOW_AGENT_ID` | Vercel | Shows the Dialogflow Messenger widget |
| `SEC_USER_AGENT` | Local training only | `"app-name your-email"`, enables SEC EDGAR data |

## Updating the model

```powershell
.venv\Scripts\python scripts\train.py --refresh
```
```powershell
npx vercel --prod
```

Training runs on your machine because the training libraries and data are too heavy and slow for
a request-time function.

## Before going beyond a demo

- The endpoints are public and unauthenticated. They hold no accounts or money; add authentication
  and rate limiting before adding either.
- Paper holdings live in the visitor's browser (`localStorage`); there is no database.
- Real order execution would need a broker API, user authentication, and regulatory review.
