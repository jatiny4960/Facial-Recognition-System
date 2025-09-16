import sqlite3
import numpy as np
import pickle

DB_NAME = "face_recognition.db"

def create_table():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  name TEXT UNIQUE,
                  embedding BLOB)''')
    conn.commit()
    conn.close()

def insert_user(name, embedding):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO users (name, embedding) VALUES (?, ?)", 
              (name, pickle.dumps(embedding)))
    conn.commit()
    conn.close()

def fetch_all_users():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT name, embedding FROM users")
    rows = c.fetchall()
    conn.close()
    return [(name, pickle.loads(embedding)) for name, embedding in rows]
