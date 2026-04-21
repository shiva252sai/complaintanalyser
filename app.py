from backend.app import app, init_db


if __name__ == "__main__":
    init_db()
    port = int(__import__("os").environ.get("PORT", "5000"))
    debug = __import__("os").environ.get("FLASK_DEBUG", "0") == "1"
    print(f"Starting Smart City Complaint Management System on http://127.0.0.1:{port}")
    print("Demo admin: admin@smartcity.local / admin123")
    print("Demo officers: electricity@smartcity.local etc. / officer123")
    app.run(host="127.0.0.1", port=port, debug=debug, use_reloader=debug)
