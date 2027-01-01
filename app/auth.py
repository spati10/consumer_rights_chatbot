import os
import json
import uuid
import hmac
import hashlib
import secrets
import threading
from datetime import datetime, timezone, timedelta
import openpyxl
from openpyxl.styles import Alignment, Border, Side, PatternFill, Font

IST = timezone(timedelta(hours=5, minutes=30))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
EXCEL_PATH = os.path.join(DATA_DIR, "users.xlsx")
AUTH_STORE_PATH = os.path.join(DATA_DIR, "auth_store.json")

_file_lock = threading.Lock()
_active_sessions = {}  # token -> {"user_id", "name", "email"}


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return salt, dk.hex()


def _verify_password(password: str, salt: str, stored_hash: str) -> bool:
    _, computed = _hash_password(password, salt)
    return hmac.compare_digest(computed, stored_hash)


def _load_auth_store() -> dict:
    if not os.path.exists(AUTH_STORE_PATH):
        return {"users": {}}
    with open(AUTH_STORE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_auth_store(store: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(AUTH_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)


def _ensure_excel_exists() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(EXCEL_PATH):
        return
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Registered Users"
    headers = ["User ID", "Full Name", "Email", "Phone", "City / State", "Signup Timestamp (IST)", "Status"]
    ws.append(headers)
    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    for idx, width in enumerate([14, 24, 30, 16, 22, 24, 12], start=1):
        cell = ws.cell(row=1, column=idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[openpyxl.utils.get_column_letter(idx)].width = width
    ws.freeze_panes = "A2"
    wb.save(EXCEL_PATH)


def _append_user_to_excel(user_record: dict) -> None:
    _ensure_excel_exists()
    wb = openpyxl.load_workbook(EXCEL_PATH)
    ws = wb.active
    row_values = [
        user_record["user_id"],
        user_record["name"],
        user_record["email"],
        user_record.get("phone", ""),
        user_record.get("city", ""),
        user_record["created_at"],
        "Active",
    ]
    ws.append(row_values)

    row_idx = ws.max_row
    thin_border = Border(
        left=Side(style="thin", color="D1D5DB"),
        right=Side(style="thin", color="D1D5DB"),
        top=Side(style="thin", color="D1D5DB"),
        bottom=Side(style="thin", color="D1D5DB"),
    )
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    for col_idx in range(1, 8):
        cell = ws.cell(row=row_idx, column=col_idx)
        cell.border = thin_border
        cell.alignment = Alignment(vertical="center")
        if row_idx % 2 == 1:
            cell.fill = zebra_fill

    try:
        wb.save(EXCEL_PATH)
    except PermissionError:
        raise RuntimeError(
            "Could not update data/users.xlsx because the file is currently open in Microsoft Excel. "
            "Please close users.xlsx and try signing up again."
        )


def signup_user(name: str, email: str, password: str, phone: str = "", city: str = "") -> dict:
    email_norm = email.strip().lower()
    if not name.strip() or not email_norm or len(password) < 6:
        raise ValueError("Name, valid email, and a password of at least 6 characters are required.")

    with _file_lock:
        store = _load_auth_store()
        if email_norm in store["users"]:
            raise ValueError("An account with this email already exists. Please log in.")

        salt, pw_hash = _hash_password(password)
        user_id = f"USR-{str(uuid.uuid4())[:8].upper()}"
        created_at = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

        user_record = {
            "user_id": user_id,
            "name": name.strip(),
            "email": email_norm,
            "phone": phone.strip(),
            "city": city.strip(),
            "salt": salt,
            "password_hash": pw_hash,
            "created_at": created_at,
        }

        # Write to external Excel file first so signup always reflects in users.xlsx
        _append_user_to_excel(user_record)

        store["users"][email_norm] = user_record
        _save_auth_store(store)

    token = secrets.token_urlsafe(32)
    session_user = {"user_id": user_id, "name": user_record["name"], "email": email_norm}
    _active_sessions[token] = session_user
    return {"token": token, "user": session_user}


def login_user(email: str, password: str) -> dict:
    email_norm = email.strip().lower()
    with _file_lock:
        store = _load_auth_store()
        user_record = store["users"].get(email_norm)

    if not user_record or not _verify_password(password, user_record["salt"], user_record["password_hash"]):
        raise ValueError("Invalid email or password.")

    token = secrets.token_urlsafe(32)
    session_user = {
        "user_id": user_record["user_id"],
        "name": user_record["name"],
        "email": email_norm,
    }
    _active_sessions[token] = session_user
    return {"token": token, "user": session_user}


def get_session_user(token: str | None) -> dict | None:
    if not token:
        return None
    return _active_sessions.get(token)


def logout_user(token: str | None) -> None:
    if token and token in _active_sessions:
        del _active_sessions[token]
