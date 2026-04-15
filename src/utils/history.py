import json
import os
from datetime import datetime
from pathlib import Path

SESSIONS_DIR = Path("sessions")

def ensure_sessions_dir():
    SESSIONS_DIR.mkdir(exist_ok=True)

def save_session(session_id, messages, chat_history):
    ensure_sessions_dir()
    filepath = SESSIONS_DIR / f"{session_id}.json"
    
    # Structure for JSON-friendly saving
    serializable_history = []
    for turn in chat_history:
        # turn is a ChatTurn object from generation.py
        serializable_history.append({
            "question": turn.question,
            "answer": turn.answer
        })
        
    serializable_messages = []
    for msg in messages:
        m = msg.copy()
        if "sources" in m and m.get("sources"):
            # Simplify Document objects to dicts
            simple_sources = []
            for doc, score in m["sources"]:
                simple_sources.append({
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score)
                })
            m["sources"] = simple_sources
        serializable_messages.append(m)
        
    data = {
        "session_id": session_id,
        "timestamp": datetime.now().isoformat(),
        "messages": serializable_messages,
        "chat_history": serializable_history
    }
    
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def list_sessions():
    if not SESSIONS_DIR.exists():
        return []
    
    sessions = []
    for f in SESSIONS_DIR.glob("*.json"):
        try:
            with open(f, "r", encoding="utf-8") as f_in:
                data = json.load(f_in)
                label = "New Conversation"
                for m in data.get("messages", []):
                    if m["role"] == "user":
                        label = m["content"][:40] + "..." if len(m["content"]) > 40 else m["content"]
                        break
                
                sessions.append({
                    "id": data["session_id"],
                    "label": f"💬 {label}",
                    "timestamp": data.get("timestamp", "")
                })
        except:
            continue
            
    return sorted(sessions, key=lambda x: x["timestamp"], reverse=True)

def load_session(session_id):
    filepath = SESSIONS_DIR / f"{session_id}.json"
    if not filepath.exists():
        return None
    
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
