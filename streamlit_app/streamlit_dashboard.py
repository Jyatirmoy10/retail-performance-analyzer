# streamlit_dashboard.py
# Final updated full app (JSON auth, dataset autodetect, role-based access, export, admin)
import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import shutil
import tempfile
import hashlib
import secrets
from datetime import datetime
from io import BytesIO
import plotly.express as px
import plotly.io as pio
import requests
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet

# Optional forecasting (light)
try:
    from sklearn.linear_model import LinearRegression
except Exception:
    LinearRegression = None

# --------------------------
# Paths and constants
# --------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(APP_DIR, os.pardir))
if not os.path.exists(REPO_ROOT):
    REPO_ROOT = APP_DIR

DATA_DIR = os.path.join(REPO_ROOT, "data")
BACKUP_DIR = os.path.join(DATA_DIR, "backups")
APP_DATA_DIR = APP_DIR  # users.json, config.json stored next to script

USERS_JSON = os.path.join(APP_DATA_DIR, "users.json")
CONFIG_JSON = os.path.join(APP_DATA_DIR, "config.json")
LOGS_JSON = os.path.join(APP_DATA_DIR, "logs.json")

# Candidate dataset names (in order of preference)
CANDIDATE_DATASETS = [
    os.path.join(DATA_DIR, "retail_sales_cleaned_eda.csv"),
    os.path.join(DATA_DIR, "retail_sales_cleaned.csv"),
    os.path.join(DATA_DIR, "retail_sales_dataset.csv"),
]
KPI_SUMMARY = os.path.join(DATA_DIR, "kpi_summary.csv")

DEFAULT_LOGO = "https://cdn-icons-png.flaticon.com/512/3595/3595455.png"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)
os.makedirs(APP_DATA_DIR, exist_ok=True)

# --------------------------
# Safe JSON helpers
# --------------------------
def safe_read_json(path):
    try:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def safe_write_json(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        return True
    except Exception:
        return False

# --------------------------
# Config management
# --------------------------
def default_config():
    # minimal config; active_dataset set if candidate exists
    active = None
    for p in CANDIDATE_DATASETS:
        if os.path.exists(p):
            active = p
            break
    return {
        "active_dataset": active,
        "upload_logs": [],
        "settings": {
            "title": "Retail Analytics Dashboard",
            "logo": DEFAULT_LOGO,
            "session_timeout_min": 30,
            "maintenance_mode": False
        }
    }

def load_config():
    cfg = safe_read_json(CONFIG_JSON)
    if not cfg:
        cfg = default_config()
        safe_write_json(CONFIG_JSON, cfg)
    # ensure keys
    cfg.setdefault("upload_logs", [])
    cfg.setdefault("settings", {})
    settings = cfg["settings"]
    settings.setdefault("title", "Retail Analytics Dashboard")
    settings.setdefault("logo", DEFAULT_LOGO)
    settings.setdefault("session_timeout_min", 30)
    settings.setdefault("maintenance_mode", False)
    cfg["settings"] = settings
    return cfg

def save_config(cfg):
    return safe_write_json(CONFIG_JSON, cfg)

def get_active_data_path():
    cfg = load_config()
    path = cfg.get("active_dataset")
    if path and os.path.exists(path):
        return path
    # fallback to candidates
    for p in CANDIDATE_DATASETS:
        if os.path.exists(p):
            return p
    # fallback to KPI summary if special (but not as main dataset)
    return None

def set_active_dataset(new_path, uploader):
    # backup current active
    active = get_active_data_path()
    if active and os.path.exists(active):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{os.path.splitext(os.path.basename(active))[0]}_backup_{ts}.csv"
        backup_path = os.path.join(BACKUP_DIR, backup_name)
        try:
            shutil.copy2(active, backup_path)
        except Exception:
            pass
    cfg = load_config()
    cfg["active_dataset"] = new_path
    logs = cfg.get("upload_logs", [])
    logs.append({
        "uploader": uploader,
        "file": os.path.basename(new_path),
        "path": new_path,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    cfg["upload_logs"] = logs
    save_config(cfg)
    try:
        st.cache_data.clear()
    except Exception:
        pass

# --------------------------
# Activity logs
# --------------------------
def log_activity(user, action, details=None):
    logs = safe_read_json(LOGS_JSON) or []
    logs.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user": user,
        "action": action,
        "details": details
    })
    safe_write_json(LOGS_JSON, logs)

def load_activity_logs(limit=200):
    logs = safe_read_json(LOGS_JSON) or []
    return logs[-limit:][::-1]

# --------------------------
# Users & password handling
# --------------------------
def hash_password(plain_password, salt=None):
    if salt is None:
        salt = secrets.token_hex(16)
    if isinstance(plain_password, str):
        plain_password = plain_password.encode("utf-8")
    salted = salt.encode("utf-8") + plain_password
    digest = hashlib.sha256(salted).hexdigest()
    return f"{salt}${digest}"

def verify_password(stored_hash, attempt):
    try:
        salt, digest = stored_hash.split("$")
        attempt_hash = hashlib.sha256(salt.encode("utf-8") + attempt.encode("utf-8")).hexdigest()
        return secrets.compare_digest(attempt_hash, digest)
    except Exception:
        return False

def migrate_users_plaintext_to_hashed(users_obj):
    changed = False
    users = users_obj.get("users", {})
    for u, v in list(users.items()):
        # assume hashed if contains $ and salt length 32 hex
        if isinstance(v, str) and "$" in v and len(v.split("$")[0]) == 32:
            continue
        users[u] = hash_password(v)
        changed = True
    users_obj["users"] = users
    return changed

def ensure_users_file():
    if not os.path.exists(USERS_JSON) or os.path.getsize(USERS_JSON) == 0:
        default = {
            "users": {
                "admin": hash_password("admin123"),
                "jeet": hash_password("jeet2025"),
                "manager": hash_password("manager@123"),
                "analyst": hash_password("analyst@123")
            },
            "roles": {
                "admin": "admin",
                "jeet": "admin",
                "manager": "manager",
                "analyst": "user"
            },
            "last_login": {}
        }
        safe_write_json(USERS_JSON, default)
    else:
        obj = safe_read_json(USERS_JSON)
        if obj and migrate_users_plaintext_to_hashed(obj):
            safe_write_json(USERS_JSON, obj)

def load_users():
    ensure_users_file()
    obj = safe_read_json(USERS_JSON)
    obj.setdefault("users", {})
    obj.setdefault("roles", {})
    obj.setdefault("last_login", {})
    return obj

def save_users(obj):
    return safe_write_json(USERS_JSON, obj)

# --------------------------
# Data loading & cleaning
# --------------------------
def standardize_colnames(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df

def find_date_column(df):
    candidates = ["date", "transaction_date", "invoice_date", "order_date"]
    for c in df.columns:
        if c.lower() in candidates:
            return c
    for c in df.columns:
        try:
            conv = pd.to_datetime(df[c], errors='coerce')
            if conv.notna().sum() > 0:
                return c
        except Exception:
            continue
    return None

def clean_loaded_df(df):
    df = standardize_colnames(df)
    date_col = find_date_column(df)
    if date_col:
        df['date'] = pd.to_datetime(df[date_col], errors='coerce')
    else:
        df['date'] = pd.NaT

    mapping_candidates = {
        "total_amount": ["total_amount","total","amount","revenue","totalamount"],
        "quantity": ["quantity","qty"],
        "price_per_unit": ["price_per_unit","price","unit_price","unitprice"],
        "customer_id": ["customer_id","customer","cust_id","client_id"],
        "product_category": ["product_category","category","product","productcategory"],
        "gender": ["gender","sex"],
        "age": ["age"]
    }
    col_map = {}
    for std, opts in mapping_candidates.items():
        for o in opts:
            if o in df.columns:
                col_map[std] = o
                break
    for std, orig in col_map.items():
        if orig != std:
            try:
                df.rename(columns={orig: std}, inplace=True)
            except Exception:
                pass

    # derive total_amount if missing
    if 'total_amount' not in df.columns:
        if 'quantity' in df.columns and 'price_per_unit' in df.columns:
            df['total_amount'] = pd.to_numeric(df['quantity'], errors='coerce') * pd.to_numeric(df['price_per_unit'], errors='coerce')
        else:
            df['total_amount'] = pd.to_numeric(df.get('total_amount', 0), errors='coerce').fillna(0)

    # numeric coercion
    for col in ['quantity','price_per_unit','total_amount','age']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df['gender'] = df.get('gender','Unknown').fillna('Unknown').astype(str)
    df['product_category'] = df.get('product_category','Unknown').fillna('Unknown').astype(str)

    if 'customer_id' not in df.columns:
        df['customer_id'] = pd.RangeIndex(1, len(df)+1)

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df[df['total_amount'].notna()].reset_index(drop=True)
    return df

@st.cache_data
def load_data():
    active = get_active_data_path()
    if not active:
        return pd.DataFrame()
    try:
        df = pd.read_csv(active)
    except Exception:
        return pd.DataFrame()
    df = clean_loaded_df(df)
    return df

# --------------------------
# Upload handler & validation
# --------------------------
REQUIRED_UPLOAD_COLUMNS = ["date", "total_amount", "product_category", "customer_id"]

def validate_uploaded_df(df):
    cols = [c.lower().strip().replace(" ", "_") for c in df.columns]
    missing = [c for c in REQUIRED_UPLOAD_COLUMNS if c not in cols]
    if missing:
        return False, f"Missing required columns: {missing}"
    return True, None

def handle_upload(uploaded_file, uploader_username):
    try:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        tmp.write(uploaded_file.getbuffer())
        tmp.close()
        df_raw = pd.read_csv(tmp.name)
    except Exception as e:
        return False, f"Failed to read uploaded file: {e}"

    ok, msg = validate_uploaded_df(df_raw)
    if not ok:
        return False, msg

    df_clean = clean_loaded_df(df_raw)
    if 'total_amount' not in df_clean.columns:
        return False, "Could not derive 'total_amount'."

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = f"{os.path.splitext(uploaded_file.name)[0]}_{ts}.csv"
    dest_path = os.path.join(DATA_DIR, safe_name)
    try:
        df_clean.to_csv(dest_path, index=False)
    except Exception as e:
        return False, f"Failed to save cleaned dataset: {e}"

    set_active_dataset(dest_path, uploader_username)
    log_activity(uploader_username, "upload_dataset", {"file": os.path.basename(dest_path)})
    return True, dest_path

# --------------------------
# PDF helpers
# --------------------------
def download_image_to_bytes(url):
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return BytesIO(resp.content)
    except Exception:
        return None

def create_pdf_with_logo(title, lines, images=None, table_rows=None, logo_bytes=None):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    story = []
    styles = getSampleStyleSheet()
    if logo_bytes:
        try:
            story.append(Image(logo_bytes, width=60, height=60))
            story.append(Spacer(1,6))
        except Exception:
            pass
    story.append(Paragraph(f"<b>{title}</b>", styles["Title"]))
    story.append(Spacer(1,12))
    for line in lines:
        story.append(Paragraph(line, styles["Normal"]))
    story.append(Spacer(1,12))
    if images:
        for img in images:
            try:
                story.append(Image(BytesIO(img), width=400, height=250))
                story.append(Spacer(1,12))
            except Exception:
                pass
    if table_rows:
        try:
            story.append(Table(table_rows))
        except Exception:
            pass
    doc.build(story)
    buffer.seek(0)
    return buffer

def generate_pdf_report(filtered_df, role, username, filters_summary, kpis_dict, figures_bytes=None, table_rows=None, title="Retail Business Insights Report"):
    logo_bytes = download_image_to_bytes(load_config()["settings"].get("logo", DEFAULT_LOGO))
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta = [
        f"Generated by: {username}",
        f"Role: {role}",
        f"Generated on: {now}",
        ""
    ]
    for k,v in kpis_dict.items():
        meta.append(f"{k}: {v}")
    pdf_buf = create_pdf_with_logo(title, meta, images=figures_bytes, table_rows=table_rows, logo_bytes=logo_bytes)
    log_activity(username, "export_pdf", {"role": role})
    return pdf_buf

# --------------------------
# Session defaults (theme removed)
# --------------------------
def init_session_defaults():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "username" not in st.session_state:
        st.session_state["username"] = None
    if "role" not in st.session_state:
        st.session_state["role"] = None
    if "login_time" not in st.session_state:
        st.session_state["login_time"] = None
    if "last_page" not in st.session_state:
        st.session_state["last_page"] = "Dashboard"
    if "filters" not in st.session_state:
        st.session_state["filters"] = {}
init_session_defaults()

# --------------------------
# Auth UI
# --------------------------
def login_ui():
    cfg = load_config()
    st.set_page_config(page_title=cfg["settings"].get("title","Retail Analytics Dashboard"), layout="wide")
    st.title(cfg["settings"].get("title","Retail Analytics Dashboard"))
    st.markdown("Please login to continue.")
    users_data = load_users()
    users = users_data.get("users", {})
    roles = users_data.get("roles", {})

    col1, col2 = st.columns([3,1])
    with col1:
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
    with col2:
        if st.button("Login"):
            if username in users and verify_password(users[username], password):
                st.session_state["authenticated"] = True
                st.session_state["username"] = username
                st.session_state["role"] = roles.get(username, "user")
                st.session_state["login_time"] = datetime.now()
                users_data.setdefault("last_login", {})[username] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                save_users(users_data)
                log_activity(username, "login", {})
                st.rerun()
            else:
                st.error("Invalid credentials")

    st.markdown("---")
    # do NOT display default credentials on UI (secure)
    # If you want to show them locally for development, set a flag in config and check it here.

def logout_action():
    username = st.session_state.get("username","unknown")
    log_activity(username, "logout", {})
    for k in ["authenticated","username","role","login_time","last_page","filters"]:
        if k in st.session_state:
            del st.session_state[k]
    init_session_defaults()
    st.rerun()

def check_session_timeout():
    cfg = load_config()
    timeout_min = cfg["settings"].get("session_timeout_min", 30)
    if "login_time" in st.session_state and st.session_state["login_time"]:
        elapsed_min = (datetime.now() - st.session_state["login_time"]).total_seconds() / 60.0
        if elapsed_min > timeout_min:
            st.warning("Session timed out. Logging out.")
            logout_action()

# --------------------------
# Forecast helper (simple)
# --------------------------
def forecast_next_months(filtered_df, months_ahead=3):
    if LinearRegression is None:
        return None
    monthly = filtered_df.groupby(filtered_df['date'].dt.to_period('M'))['total_amount'].sum().reset_index()
    if monthly.empty or monthly.shape[0] < 3:
        return None
    monthly['month_ts'] = monthly['date'].dt.to_timestamp()
    monthly = monthly.sort_values('month_ts')
    monthly['idx'] = np.arange(len(monthly))
    X = monthly[['idx']].values
    y = monthly['total_amount'].values
    try:
        model = LinearRegression()
        model.fit(X, y)
        future_idx = np.arange(len(monthly), len(monthly)+months_ahead).reshape(-1,1)
        preds = model.predict(future_idx)
        last_month = monthly['month_ts'].max()
        future_months = [ (last_month + pd.DateOffset(months=i+1)).strftime('%Y-%m') for i in range(months_ahead) ]
        forecast_df = pd.DataFrame({"month": future_months, "predicted_revenue": preds})
        return forecast_df
    except Exception:
        return None

# --------------------------
# Pages: Dashboard, Data Management, Admin, About
# --------------------------
def dashboard_page():
    check_session_timeout()
    cfg = load_config()
    if cfg["settings"].get("maintenance_mode", False) and st.session_state.get("role") != "admin":
        st.warning("Dashboard is in maintenance mode. Contact admin.")
        return

    st.title(cfg["settings"].get("title","Retail Analytics Dashboard"))
    df = load_data()
    if df.empty:
        st.warning("No active dataset found. Upload one in Data Management or place a default CSV in data/ directory.")
        return

    username = st.session_state.get("username","guest")
    role = st.session_state.get("role","user")

    st.sidebar.header("Filters")
    # date selection
    if 'date' in df.columns and df['date'].notna().sum() > 0:
        min_date = df['date'].min().date()
        max_date = df['date'].max().date()
        prev = st.session_state["filters"].get("date_range",[min_date,max_date])
        date_range = st.sidebar.date_input("Date range", value=prev if prev else [min_date,max_date])
        st.session_state["filters"]["date_range"] = date_range
    else:
        date_range = None

    genders = df['gender'].unique().tolist() if 'gender' in df.columns else ['Unknown']
    prev_g = st.session_state["filters"].get("gender", genders)
    gender_filter = st.sidebar.multiselect("Gender", options=genders, default=prev_g)
    st.session_state["filters"]["gender"] = gender_filter

    cats = df['product_category'].unique().tolist() if 'product_category' in df.columns else ['Unknown']
    prev_c = st.session_state["filters"].get("product_category", cats)
    cat_filter = st.sidebar.multiselect("Product Category", options=cats, default=prev_c)
    st.session_state["filters"]["product_category"] = cat_filter

    # Apply filters
    filtered = df.copy()
    if date_range:
        start = pd.to_datetime(date_range[0])
        end = pd.to_datetime(date_range[1])
        filtered = filtered[filtered['date'].between(start, end)]
    if gender_filter:
        filtered = filtered[filtered['gender'].isin(gender_filter)]
    if cat_filter:
        filtered = filtered[filtered['product_category'].isin(cat_filter)]

    if filtered.empty:
        st.warning("No data available for chosen filters.")
        return

    # KPIs
    total_revenue = filtered['total_amount'].sum()
    avg_order_value = filtered['total_amount'].mean() if filtered.shape[0] > 0 else 0
    repeat_rate = filtered['customer_id'].duplicated().mean() * 100
    clv = avg_order_value * 5

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"₹{total_revenue:,.2f}")
    c2.metric("Avg Order Value", f"₹{avg_order_value:,.2f}")
    c3.metric("Repeat Rate", f"{repeat_rate:.1f}%")
    c4.metric("Customer Lifetime Value", f"₹{clv:,.2f}")

    st.divider()
    # charts
    monthly_sales = filtered.groupby(filtered['date'].dt.to_period('M'))['total_amount'].sum().reset_index()
    monthly_sales['date'] = monthly_sales['date'].dt.to_timestamp()
    monthly_sales['date_str'] = monthly_sales['date'].dt.strftime('%Y-%m')
    if not monthly_sales.empty:
        fig_month = px.line(monthly_sales, x='date_str', y='total_amount', markers=True, title="Monthly Revenue Trend")
        fig_month.update_xaxes(tickangle=-45)
        st.plotly_chart(fig_month, use_container_width=True)

    cat_rev = filtered.groupby('product_category')['total_amount'].sum().reset_index().sort_values('total_amount', ascending=False)
    fig_cat = px.bar(cat_rev, x='total_amount', y='product_category', orientation='h', title="Revenue by Category")
    st.plotly_chart(fig_cat, use_container_width=True)

    gender_rev = filtered.groupby('gender')['total_amount'].sum().reset_index()
    fig_gender = px.pie(gender_rev, names='gender', values='total_amount', title="Revenue by Gender")
    st.plotly_chart(fig_gender, use_container_width=True)

    if 'age' in filtered.columns:
        fig_age = px.histogram(filtered, x='age', nbins=20, title="Age distribution")
        st.plotly_chart(fig_age, use_container_width=True)

    st.divider()
    st.subheader("Filtered Data Preview")
    st.dataframe(filtered.head(20))

    # Top customers
    top_customers = filtered.groupby('customer_id')['total_amount'].sum().sort_values(ascending=False).head(10).reset_index()
    if not top_customers.empty:
        fig_top = px.bar(top_customers, x='total_amount', y='customer_id', orientation='h', title="Top 10 Customers by Revenue")
        st.plotly_chart(fig_top, use_container_width=True)

    # Forecast
    fc = forecast_next_months(filtered, months_ahead=3)
    if fc is not None:
        st.markdown("### Sales Forecast (next 3 months - linear trend)")
        fig_fc = px.line(fc, x='month', y='predicted_revenue', markers=True, title="Forecasted Monthly Revenue")
        st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown("---")
    # Exports
    csv_bytes = filtered.to_csv(index=False).encode('utf-8')
    st.download_button("Download Filtered CSV", data=csv_bytes, file_name=f"filtered_{st.session_state.get('username')}_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")
    log_activity(st.session_state.get("username","unknown"), "download_csv", {"rows": filtered.shape[0]})

    kpis = {
        "Total Revenue": f"₹{total_revenue:,.2f}",
        "Avg Order Value": f"₹{avg_order_value:,.2f}",
        "Repeat Rate": f"{repeat_rate:.1f}%",
        "Customer Lifetime Value": f"₹{clv:,.2f}"
    }
    filters_summary = {
        "Gender": ", ".join(gender_filter) if gender_filter else "All",
        "Product Category": ", ".join(cat_filter) if cat_filter else "All",
        "Start Date": str(start.date()) if date_range else "N/A",
        "End Date": str(end.date()) if date_range else "N/A"
    }

    # convert some plotly figures to image bytes for PDF
    fig_bytes = []
    for f in [locals().get("fig_month", None), locals().get("fig_cat", None), locals().get("fig_gender", None)]:
        if f is None:
            continue
        try:
            img = pio.to_image(f, format="png", engine="kaleido")
            fig_bytes.append(img)
        except Exception:
            pass

    st.markdown("### PDF Export (role-based)")
    role = st.session_state.get("role","user")
    if role == "admin":
        if st.button("Export Full PDF"):
            table_rows = [filtered.columns.tolist()] + filtered.head(20).astype(str).values.tolist()
            pdf = generate_pdf_report(filtered, role, st.session_state.get('username'), filters_summary, kpis, figures_bytes=fig_bytes, table_rows=table_rows)
            st.download_button("Download Full PDF", data=pdf, file_name=f"full_report_{st.session_state.get('username')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf", mime="application/pdf")
    elif role == "manager":
        if st.button("Export Manager PDF"):
            pdf = generate_pdf_report(filtered, role, st.session_state.get('username'), filters_summary, kpis, figures_bytes=fig_bytes[:2], table_rows=None)
            st.download_button("Download Manager PDF", data=pdf, file_name=f"manager_report_{st.session_state.get('username')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf", mime="application/pdf")
    else:
        if st.button("Export KPI Summary (PDF)"):
            pdf = generate_pdf_report(filtered, role, st.session_state.get('username'), filters_summary, kpis, figures_bytes=None, table_rows=None, title="KPI Summary")
            st.download_button("Download KPI PDF", data=pdf, file_name=f"kpi_{st.session_state.get('username')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf", mime="application/pdf")

# --------------------------
# Data management page
# --------------------------
def data_management_page():
    st.title("Data Management")
    username = st.session_state.get("username","unknown")
    cfg = load_config()
    active = cfg.get("active_dataset")
    st.markdown(f"**Active dataset:** {os.path.basename(active) if active else 'None'}")
    if cfg.get("upload_logs"):
        st.markdown("### Recent uploads")
        st.table(pd.DataFrame(cfg.get("upload_logs")[-10:]).iloc[::-1])

    users_data = load_users()
    role = users_data.get("roles",{}).get(username,"user")
    if role in ["admin","manager"]:
        uploaded = st.file_uploader("Upload CSV file (Admin / Manager)", type=["csv"])
        if uploaded:
            with st.expander("Preview uploaded file (first 10 rows)"):
                try:
                    preview = pd.read_csv(uploaded, nrows=10)
                    st.dataframe(preview)
                except Exception as e:
                    st.error(f"Cannot preview: {e}")
            confirm = st.checkbox("Confirm and set uploaded file as active dataset")
            if confirm and st.button("Upload & Activate"):
                success, msg = handle_upload(uploaded, username)
                if success:
                    st.success("Uploaded and activated dataset.")
                    st.experimental_rerun()
                else:
                    st.error(f"Upload failed: {msg}")
    else:
        st.info("Only admin and manager can upload datasets.")

    backups = sorted([f for f in os.listdir(BACKUP_DIR) if f.endswith(".csv")], reverse=True)
    if backups:
        st.markdown("### Backups")
        sel = st.selectbox("Select backup to restore", backups)
        if st.button("Restore backup"):
            path = os.path.join(BACKUP_DIR, sel)
            set_active_dataset(path, username)
            st.success(f"Restored {sel} as active dataset")
            st.experimental_rerun()

# --------------------------
# Admin panel
# --------------------------
def admin_panel():
    st.title("Admin Panel — Users & Settings")
    users_data = load_users()
    users = users_data.get("users", {})
    roles = users_data.get("roles", {})
    last_login = users_data.get("last_login", {})

    st.subheader("Users")
    dfu = pd.DataFrame({
        "username": list(users.keys()),
        "role": [roles.get(u,"user") for u in users],
        "last_login": [last_login.get(u,"Never") for u in users]
    })
    st.dataframe(dfu)

    with st.expander("Add new user"):
        new_user = st.text_input("New username", key="new_user")
        new_pass = st.text_input("New password", type="password", key="new_pass")
        new_role = st.selectbox("Role", ["admin","manager","user"], key="new_role")
        if st.button("Create user"):
            if not new_user:
                st.warning("Enter username")
            elif new_user in users:
                st.warning("User exists")
            else:
                users[new_user] = hash_password(new_pass)
                roles[new_user] = new_role
                users_data["users"] = users
                users_data["roles"] = roles
                save_users(users_data)
                log_activity(st.session_state.get("username","admin"), "create_user", {"user": new_user})
                st.success(f"Created {new_user}")
                st.experimental_rerun()

    with st.expander("Change password"):
        if users:
            sel = st.selectbox("Select user", list(users.keys()), key="chg_sel")
            npw = st.text_input("New password", type="password", key="chg_pw")
            if st.button("Update password"):
                users[sel] = hash_password(npw)
                users_data["users"] = users
                save_users(users_data)
                log_activity(st.session_state.get("username","admin"), "change_password", {"user": sel})
                st.success("Password updated")
                st.experimental_rerun()

    with st.expander("Delete user"):
        if users:
            sel_del = st.selectbox("Select user to delete", list(users.keys()), key="del_sel")
            if st.button("Delete user"):
                users.pop(sel_del, None)
                roles.pop(sel_del, None)
                users_data["users"] = users
                users_data["roles"] = roles
                save_users(users_data)
                log_activity(st.session_state.get("username","admin"), "delete_user", {"user": sel_del})
                st.success(f"Deleted {sel_del}")
                st.experimental_rerun()

    st.markdown("---")
    st.subheader("Settings")
    cfg = load_config()
    settings = cfg.get("settings", {})
    title = st.text_input("Dashboard title", value=settings.get("title","Retail Analytics Dashboard"))
    logo = st.text_input("Logo URL", value=settings.get("logo", DEFAULT_LOGO))
    timeout = st.number_input("Session timeout (minutes)", min_value=1, max_value=240, value=int(settings.get("session_timeout_min",30)))
    maintenance = st.checkbox("Maintenance mode", value=settings.get("maintenance_mode", False))
    if st.button("Save Settings"):
        settings["title"] = title
        settings["logo"] = logo
        settings["session_timeout_min"] = int(timeout)
        settings["maintenance_mode"] = bool(maintenance)
        cfg["settings"] = settings
        save_config(cfg)
        log_activity(st.session_state.get("username","admin"), "update_settings", {"settings": settings})
        st.success("Settings saved")
        st.experimental_rerun()

    st.markdown("---")
    st.subheader("Activity logs")
    logs = load_activity_logs(200)
    if logs:
        st.dataframe(pd.DataFrame(logs))
    else:
        st.write("No logs yet.")

# --------------------------
# About
# --------------------------
def about_page():
    st.title("About")
    cfg = load_config()
    st.markdown(f"## {cfg['settings'].get('title','Retail Analytics Dashboard')}")
    st.markdown("""
**Purpose:** Interactive dashboard for retail sales analysis, dataset management and role-based reporting.

**Capabilities included:**
- Data cleaning & standardization
- KPI metrics and interactive charts
- Role-based authentication (admin/manager/user)
- Admin user management and settings
- Dataset upload, validation, backup, activation
- CSV and PDF exports
- Simple forecasting (linear trend) for next 3 months
- Activity logs
""")
    st.markdown("---")
    st.write("Files used/created in this app:")
    st.write(f"- {USERS_JSON}")
    st.write(f"- {CONFIG_JSON}")
    st.write(f"- {LOGS_JSON}")
    st.write(f"- data/ directory and backups/")

# --------------------------
# Deployment helpers: requirements/Procfile write (optional)
# --------------------------
def write_deployment_files():
    reqs = [
        "streamlit",
        "pandas",
        "numpy",
        "plotly",
        "kaleido",
        "reportlab",
        "requests",
        "scikit-learn"
    ]
    root_req = os.path.join(REPO_ROOT, "requirements.txt")
    try:
        with open(root_req, "w") as f:
            f.write("\n".join(reqs))
    except Exception:
        pass
    proc = os.path.join(REPO_ROOT, "Procfile")
    try:
        with open(proc, "w") as f:
            f.write('web: streamlit run streamlit_app/streamlit_dashboard.py --server.port $PORT')
    except Exception:
        pass

write_deployment_files()

# --------------------------
# App controller
# --------------------------
def app():
    init_session_defaults()
    cfg = load_config()
    st.set_page_config(page_title=cfg["settings"].get("title","Retail Analytics Dashboard"), layout="wide")

    if not st.session_state.get("authenticated", False):
        login_ui()
        return

    check_session_timeout()

    username = st.session_state.get("username")
    role = st.session_state.get("role","user")
    last_login = load_users().get("last_login",{}).get(username,"Never")

    st.sidebar.image(load_config()["settings"].get("logo", DEFAULT_LOGO), width=80)
    st.sidebar.markdown(f"**User:** {username}")
    st.sidebar.markdown(f"**Role:** {role}")
    st.sidebar.markdown(f"**Last login:** {last_login}")
    st.sidebar.markdown("---")

    pages = ["Dashboard","Data Management","About"]
    if role == "admin":
        pages.insert(2, "Admin Panel")
    page = st.sidebar.radio("Navigation", pages, index=pages.index(st.session_state.get("last_page","Dashboard")) if st.session_state.get("last_page") in pages else 0)
    st.session_state["last_page"] = page

    if st.sidebar.button("Logout"):
        logout_action()
        return

    if page == "Dashboard":
        dashboard_page()
    elif page == "Data Management":
        data_management_page()
    elif page == "Admin Panel":
        if role != "admin":
            st.warning("Admin only.")
        else:
            admin_panel()
    elif page == "About":
        about_page()
    else:
        st.warning("Page not available.")

if __name__ == "__main__":
    app()
