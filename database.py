
import sqlite3

connection = sqlite3.connect("complaints.db")

cursor = connection.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS complaints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id TEXT UNIQUE,
    customer_message TEXT,
    category TEXT,
    priority TEXT,
    sentiment TEXT,
    ai_response TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

connection.commit()
connection.close()

print("Complaint database created successfully!")
