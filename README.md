# Smart City Civil Complaint Management System

A Flask full-stack civic complaint management project with role-based users, SQLite storage, dashboards, complaint workflow tracking, and ML-based complaint analysis.

## Features

- Citizen registration and login
- Citizen complaint submission and tracking
- ML prediction for department, severity, and urgency score
- Automatic department/officer assignment
- Municipal officer dashboard with status updates
- Admin dashboard, user management, complaint reassignment, and reports
- SQLite database created and seeded automatically

## Project Structure

```text
.
├── app.py                  # Root launcher
├── backend/
│   ├── app.py              # Flask backend, routes, auth, database, ML integration
│   ├── complaints.db       # SQLite database, auto-created if missing
│   ├── requirements.txt
│   ├── models/             # Trained ML model/vectorizer artifacts
│   └── ml/                 # Dataset and training script
└── frontend/
    └── templates/          # Flask/Jinja frontend templates
```

## Setup

```bash
pip install -r backend/requirements.txt
```

## Run

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000/
```

To run on another port:

```bash
set PORT=5001
python app.py
```

## Demo Logins

- Admin: `admin@smartcity.local` / `admin123`
- Officer examples:
  - `electricity@smartcity.local` / `officer123`
  - `water@smartcity.local` / `officer123`
  - `roads@smartcity.local` / `officer123`
  - `sanitation@smartcity.local` / `officer123`
  - `publichealth@smartcity.local` / `officer123`

Citizens can register from the UI.

## API Test

```bash
curl -X POST http://127.0.0.1:5000/analyze ^
  -H "Content-Type: application/json" ^
  -d "{\"complaint\":\"Streetlight is not working near the school and the area is unsafe at night.\"}"
```

Expected response shape:

```json
{
  "department": "Electricity",
  "severity": "Medium",
  "urgency_score": 2.63
}
```
