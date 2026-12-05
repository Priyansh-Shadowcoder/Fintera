# Fintera — Personal Finance Management

A Flask-based personal finance web application.

## Local setup
1. Create and activate a Python virtual environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Configure the environment variables listed below.
4. Run locally with `python app.py`.

## Required environment variables
- `FLASK_SECRET_KEY` — a long random secret used to sign sessions.
- `FIREBASE_SERVICE_ACCOUNT_JSON` — the complete Firebase service-account JSON as a single-line JSON value.

## Optional environment variables
- `ADMIN_ID` — admin login ID.
- `ADMIN_PASSWORD_HASH` — Werkzeug password hash for the admin password.
- `MAIL_USERNAME`, `MAIL_PASSWORD`, `RECEIVING_EMAIL` — feedback email configuration.
- `PORT` — web server port (provided automatically by most hosts).

**Security:** Never commit `.env` files, Firebase service-account keys, passwords, or other secrets to GitHub.

## Deployment
The included `Procfile` runs the Flask app with Gunicorn. Configure the required environment variables in your hosting provider before starting the service.
