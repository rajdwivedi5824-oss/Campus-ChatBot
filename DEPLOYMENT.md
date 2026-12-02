# Deployment

## Important: this project is a Streamlit application

The application entry point is `campus-chatbot/app.py` and it starts the UI with
`streamlit run app.py`. It is not a Flask, FastAPI, or ASGI application.

**Vercel's Python Functions runtime cannot run this Streamlit server directly.**
That is why Vercel reports `PYTHON_ENTRYPOINT_NOT_FOUND` when it detects
`app.py`: Streamlit does not export a top-level `app`, `application`, or
`handler` callable for Vercel.

Do not add a dummy Flask/FastAPI variable to `app.py`. That would not convert
the Streamlit app into a Vercel-compatible serverless function.

## Deploy the chatbot with Streamlit Community Cloud

1. Push the repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in
   with the GitHub account that can access this repository.
3. Choose **Create app**.
4. Select repository `rajdwivedi5824-oss/Campus-ChatBot`.
5. Select branch `main`.
6. Set **Main file path** to `campus-chatbot/app.py`.
7. In **Advanced settings**, select Python 3.11.
8. Deploy.

Streamlit Community Cloud installs dependencies from
`campus-chatbot/requirements.txt` because the app's working directory is the
folder containing the selected entry-point file.

The first semantic query downloads the
`sentence-transformers/all-MiniLM-L6-v2` model. Allow the first startup to
finish before testing semantic retrieval.

## Run locally

From the repository root:

```bash
cd campus-chatbot
python -m pip install -r requirements.txt
streamlit run app.py
```

## If Vercel is required

Use Vercel only for a separate static frontend or a separately implemented
HTTP API. Keep the Streamlit application on Streamlit Community Cloud or
another host that supports long-running Streamlit servers. A Vercel deployment
of the static landing page does not deploy the chatbot itself.

## Persistence note

The app stores FAQ edits, conversation logs, unanswered queries, and generated
embedding caches in local files. On hosted platforms with ephemeral filesystems,
runtime changes may be lost when the app restarts or is redeployed. Use an
external database/object store before relying on hosted FAQ edits or durable
conversation analytics.
