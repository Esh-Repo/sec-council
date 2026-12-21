import streamlit as st
import streamlit.components.v1 as components
import os
import subprocess
import datetime
import hashlib
import json
import time
import tempfile
from io import StringIO
from pathlib import Path
import pandas as pd
import networkx as nx
from pyvis.network import Network
import plotly.express as px
import ctypes
import math
import random
import sqlite3
import threading
import shutil

# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
SETTINGS_PATH = BASE_DIR / "Settings" / "settings.json"

DEFAULT_SETTINGS = {
    "procmon_path": r"C:\Tools\Procmon\Procmon64.exe",
    "dumpcap_path": r"C:\Program Files\Wireshark\dumpcap.exe",
    "tshark_path": r"C:\Program Files\Wireshark\tshark.exe",
    "investigations_dir": str(BASE_DIR / "Investigations"),
}


def load_settings() -> dict:
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                return {**DEFAULT_SETTINGS, **json.load(f)}
        except Exception:
            pass
    return DEFAULT_SETTINGS


settings = load_settings()
PROCMON_PATH = settings["procmon_path"]
DUMPCAP_PATH = settings["dumpcap_path"]
TSHARK_PATH = settings["tshark_path"]
INVESTIGATIONS_DIR = settings["investigations_dir"]


# ==================================================
# PAGE SETUP
# ==================================================

st.set_page_config(
    page_title="AI Forensic Lab",
    page_icon="🔍",
    layout="wide"
)


# ==================================================
# SESSION STATE
# ==================================================

if "capture_running" not in st.session_state:
    st.session_state.capture_running = False
if "procmon_process" not in st.session_state:
    st.session_state.procmon_process = None
if "dumpcap_process" not in st.session_state:
    st.session_state.dumpcap_process = None
if "investigation_folder" not in st.session_state:
    st.session_state.investigation_folder = None
if "sim_stop_event" not in st.session_state:
    st.session_state.sim_stop_event = None


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def check_program(path: str) -> bool:
    return os.path.exists(path)


def compute_sha256(file_path: str) -> str:
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        return "MISSING_OR_EMPTY"
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def get_network_interfaces():
    """Get network interfaces from Dumpcap."""
    try:
        result = subprocess.run([DUMPCAP_PATH, "-D"], capture_output=True, text=True)
        if result.returncode != 0:
            return []
        interfaces = []
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(".", 1)
            if len(parts) == 2:
                interfaces.append({
                    "number": parts[0].strip(),
                    "description": parts[1].strip()
                })
        return interfaces
    except Exception:
        return []


def list_existing_investigations() -> list[str]:
    base = Path(INVESTIGATIONS_DIR)
    if not base.exists():
        return []
    folders = [str(p) for p in base.iterdir() if p.is_dir() and p.name.startswith("Investigation_")]
    return sorted(folders, reverse=True)


def create_investigation_folder() -> str:
    os.makedirs(INVESTIGATIONS_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = os.path.join(INVESTIGATIONS_DIR, f"Investigation_{timestamp}")
    os.makedirs(os.path.join(folder, "Original"), exist_ok=True)
    os.makedirs(os.path.join(folder, "Cleaned"), exist_ok=True)
    os.makedirs(os.path.join(folder, "Report"), exist_ok=True)
    return folder


def start_capture(interface_number: str):
    investigation_folder = create_investigation_folder()
    original_folder = os.path.join(investigation_folder, "Original")
    procmon_file = os.path.join(original_folder, "capture.pml")
    pcap_file = os.path.join(original_folder, "capture.pcapng")

    procmon_process = subprocess.Popen(
        [PROCMON_PATH, "-AcceptEula", "-BackingFile", procmon_file, "-Quiet", "-Minimized"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    time.sleep(2)

    dumpcap_process = subprocess.Popen(
        [DUMPCAP_PATH, "-i", interface_number, "-w", pcap_file],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    metadata = {
        "investigation_start": datetime.datetime.now().isoformat(),
        "network_interface": interface_number,
        "procmon_file": procmon_file,
        "pcap_file": pcap_file
    }
    with open(os.path.join(investigation_folder, "investigation.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    return investigation_folder, procmon_process, dumpcap_process


def stop_capture():
    if st.session_state.dumpcap_process:
        try:
            st.session_state.dumpcap_process.terminate()
            st.session_state.dumpcap_process.wait(timeout=10)
        except Exception:
            try:
                st.session_state.dumpcap_process.kill()
            except Exception:
                pass

    try:
        subprocess.run([PROCMON_PATH, "-Terminate", "-Quiet"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    except Exception:
        pass

    for _ in range(20):
        check = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Procmon64.exe"], capture_output=True, text=True)
        if "Procmon64.exe" not in check.stdout:
            break
        time.sleep(0.5)

    folder = st.session_state.investigation_folder
    if folder:
        metadata_file = os.path.join(folder, "investigation.json")
        if os.path.exists(metadata_file):
            try:
                with open(metadata_file, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                metadata["investigation_end"] = datetime.datetime.now().isoformat()
                with open(metadata_file, "w", encoding="utf-8") as f:
                    json.dump(metadata, f, indent=4)
            except Exception:
                pass


def write_evidence_manifest(investigation_folder: str):
    """Hash all original and cleaned files and save Report/evidence_manifest.json."""
    report_dir = os.path.join(investigation_folder, "Report")
    os.makedirs(report_dir, exist_ok=True)

    targets = {
        "capture.pml": os.path.join(investigation_folder, "Original", "capture.pml"),
        "capture.pcapng": os.path.join(investigation_folder, "Original", "capture.pcapng"),
        "procmon_clean.csv": os.path.join(investigation_folder, "Cleaned", "procmon_clean.csv"),
        "network_clean.csv": os.path.join(investigation_folder, "Cleaned", "network_clean.csv"),
    }

    manifest = {
        "investigation_id": os.path.basename(investigation_folder),
        "generated_at": datetime.datetime.now().isoformat(),
        "files": {}
    }

    for name, path in targets.items():
        manifest["files"][name] = {
            "exists": os.path.exists(path),
            "size_bytes": os.path.getsize(path) if os.path.exists(path) else 0,
            "sha256": compute_sha256(path),
        }

    manifest_path = os.path.join(report_dir, "evidence_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
    return manifest

def export_to_host_share(investigation_folder: str, host_share_root: str) -> str:
    """Copy Cleaned CSVs and Report manifests to the mounted Host Shared Folder."""
    if not os.path.exists(host_share_root):
        raise FileNotFoundError(f"Host shared path not accessible: {host_share_root}")

    inv_name = os.path.basename(investigation_folder)
    dest_root = os.path.join(host_share_root, inv_name)
    os.makedirs(dest_root, exist_ok=True)

    for sub in ["Cleaned", "Report"]:
        src_sub = os.path.join(investigation_folder, sub)
        dst_sub = os.path.join(dest_root, sub)
        if os.path.exists(src_sub):
            shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)

    # Also copy investigation.json metadata if present
    meta_src = os.path.join(investigation_folder, "investigation.json")
    if os.path.exists(meta_src):
        shutil.copy2(meta_src, os.path.join(dest_root, "investigation.json"))

    return dest_root

def populate_decoy_files() -> list[str]:
    """Create realistic user files in Desktop, Documents, and Downloads."""
    user_home = Path.home()
    decoys = {
        user_home / "Desktop" / "Q4_Financial_Summary_2026.xlsx": "Dummy spreadsheet header for sandbox realism",
        user_home / "Documents" / "Bank_Account_Details.docx": "Account: 4092-XXXX-8821 | IFSC: SBIN0001234",
        user_home / "Documents" / "Project_Roadmap_Notes.txt": "Meeting notes: Deploy production build on Friday.",
        user_home / "Downloads" / "Invoice_INV-2026-884.pdf": "%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n%%EOF",
    }
    created = []
    for file_path, content in decoys.items():
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            if not file_path.exists():
                file_path.write_text(content, encoding="utf-8")
                created.append(str(file_path))
        except Exception:
            pass
    return created


def populate_decoy_browser_history() -> str:
    """Create/update a realistic Chrome-compatible SQLite History DB with recent visits."""
    history_dir = Path.home() / "AppData" / "Local" / "Google" / "Chrome" / "User Data" / "Default"
    history_db = history_dir / "History"
    try:
        history_dir.mkdir(parents=True, exist_ok=True)
        # Skip if real Chrome currently has the DB locked
        conn = sqlite3.connect(str(history_db), timeout=2)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS urls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                title TEXT,
                visit_count INTEGER DEFAULT 1,
                typed_count INTEGER DEFAULT 1,
                last_visit_time INTEGER NOT NULL,
                hidden INTEGER DEFAULT 0
            )
        """)
        sample_sites = [
            ("https://mail.google.com/mail/u/0/#inbox", "Inbox - Gmail"),
            ("https://drive.google.com/drive/my-drive", "My Drive - Google Drive"),
            ("https://www.onlinesbi.sbi/", "State Bank of India - Personal Banking"),
            ("https://github.com/dashboard", "GitHub Dashboard"),
            ("https://www.linkedin.com/feed/", "Feed | LinkedIn"),
            ("https://www.amazon.in/", "Online Shopping site in India"),
        ]
        # Chrome timestamp: microseconds since Jan 1, 1601
        chrome_epoch_offset = 11644473600000000
        now_chrome = int(time.time() * 1_000_000) + chrome_epoch_offset

        for idx, (url, title) in enumerate(sample_sites):
            visit_time = now_chrome - (idx * 3600 * 1_000_000)
            cur.execute(
                "INSERT INTO urls (url, title, visit_count, typed_count, last_visit_time) VALUES (?, ?, ?, ?, ?)",
                (url, title, random.randint(3, 18), 1, visit_time),
            )
        conn.commit()
        conn.close()
        return f"Populated {len(sample_sites)} browser history entries."
    except sqlite3.OperationalError:
        return "Skipped browser history (Chrome is currently open and locking History DB)."
    except Exception as e:
        return f"Browser history simulation warning: {e}"


SIM_WORKER_SCRIPT = r'''
import ctypes, math, random, socket, sys, time, datetime
from pathlib import Path

stop_file = Path(sys.argv[1])
user32 = ctypes.windll.user32
screen_w = user32.GetSystemMetrics(0) or 1280
screen_h = user32.GetSystemMetrics(1) or 720

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]

class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("mi", MOUSEINPUT)]

def move_abs(norm_x: int, norm_y: int):
    # Update visible Windows cursor sprite
    px_x = int((norm_x / 65535.0) * screen_w)
    px_y = int((norm_y / 65535.0) * screen_h)
    user32.SetCursorPos(px_x, px_y)
    # Also inject hardware-level absolute input for anti-evasion hooks
    inp = INPUT(type=0, mi=MOUSEINPUT(dx=norm_x, dy=norm_y, mouseData=0, dwFlags=0x8001, time=0, dwExtraInfo=None))
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

def scroll_wheel(delta: int):
    inp = INPUT(type=0, mi=MOUSEINPUT(dx=0, dy=0, mouseData=delta & 0xFFFFFFFF, dwFlags=0x0800, time=0, dwExtraInfo=None))
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

cur_x, cur_y = 32768, 32768
work_note = Path.home() / "Documents" / "Project_Roadmap_Notes.txt"
cycle = 0

while not stop_file.exists():
    target_x = random.randint(10000, 55000)
    target_y = random.randint(10000, 55000)
    steps = random.randint(25, 45)

    for i in range(1, steps + 1):
        if stop_file.exists():
            break
        t = i / steps
        ease = t * t * (3 - 2 * t)
        arc = int(math.sin(t * math.pi) * random.uniform(-2500, 2500))
        nx = max(0, min(65535, int(cur_x + (target_x - cur_x) * ease) + arc))
        ny = max(0, min(65535, int(cur_y + (target_y - cur_y) * ease)))
        move_abs(nx, ny)
        time.sleep(random.uniform(0.015, 0.03))

    cur_x, cur_y = target_x, target_y
    cycle += 1

    if cycle % 2 == 0 and not stop_file.exists():
        scroll_wheel(random.choice([-120, 120]))
        try:
            with open(work_note, "a", encoding="utf-8") as f:
                f.write(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] Reviewed sprint tasks.")
        except Exception:
            pass
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.2)
            sock.sendto(b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x06update\x09microsoft\x03com\x00\x00\x01\x00\x01", ("10.0.2.3", 53))
            sock.close()
        except Exception:
            pass

    time.sleep(random.uniform(0.8, 1.8))
'''


def start_user_simulation(investigation_folder: str) -> str:
    """Launch a detached Python process for mouse/file/network simulation that survives st.rerun()."""
    populate_decoy_files()
    populate_decoy_browser_history()

    stop_flag = os.path.join(investigation_folder, "sim.stop")
    if os.path.exists(stop_flag):
        os.remove(stop_flag)

    worker_py = os.path.join(investigation_folder, "sim_worker.py")
    Path(worker_py).write_text(SIM_WORKER_SCRIPT, encoding="utf-8")

    import sys
    subprocess.Popen(
        [sys.executable, worker_py, stop_flag],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW
    )
    return stop_flag

# ==================================================
# EXTRACTION FUNCTIONS
# ==================================================

def extract_procmon_csv(investigation_folder: str):
    original_folder = os.path.join(investigation_folder, "Original")
    cleaned_folder = os.path.join(investigation_folder, "Cleaned")
    os.makedirs(cleaned_folder, exist_ok=True)

    pml_file = os.path.join(original_folder, "capture.pml")
    csv_file = os.path.join(cleaned_folder, "procmon_export.csv")
    clean_file = os.path.join(cleaned_folder, "procmon_clean.csv")

    if not os.path.exists(pml_file):
        return False, f"capture.pml was not found at {pml_file}"

    try:
        result = subprocess.run(
            [PROCMON_PATH, "-AcceptEula", "-OpenLog", pml_file, "-SaveAs", csv_file, "-Quiet"],
            capture_output=True,
            text=True,
            timeout=300
        )
        if not os.path.exists(csv_file) or os.path.getsize(csv_file) == 0:
            return False, f"Procmon did not create CSV (code {result.returncode}): {result.stderr}"

        df = pd.read_csv(csv_file, low_memory=False)
        if df.empty:
            return False, "Procmon CSV is empty."

        wanted_columns = [
            "Time of Day", "Process Name", "PID", "Parent PID",
            "Operation", "Path", "Result", "Detail", "Command Line"
        ]
        available_columns = [c for c in wanted_columns if c in df.columns]
        df = df[available_columns].dropna(how="all")

        interesting_operations = [
            "Process Create", "Process Exit", "CreateFile", "WriteFile",
            "SetDispositionInformationFile", "SetRenameInformationFile",
            "RegCreateKey", "RegSetValue", "RegDeleteValue",
            "Load Image", "TCP Connect", "UDP Send"
        ]
        if "Operation" in df.columns:
            filtered = df[df["Operation"].isin(interesting_operations)].copy()
            if not filtered.empty:
                df = filtered

        df = df.reset_index(drop=True)
        df.insert(0, "Event ID", [f"E-{i+1:05d}" for i in range(len(df))])
        df.to_csv(clean_file, index=False)
        return True, "Saved procmon_clean.csv"
    except Exception as e:
        return False, f"Procmon extraction failed: {e}"


def extract_network_csv(investigation_folder: str):
    original_folder = os.path.join(investigation_folder, "Original")
    cleaned_folder = os.path.join(investigation_folder, "Cleaned")
    os.makedirs(cleaned_folder, exist_ok=True)

    pcap_file = os.path.join(original_folder, "capture.pcapng")
    network_file = os.path.join(cleaned_folder, "network_clean.csv")

    if not os.path.exists(pcap_file):
        return False, f"capture.pcapng was not found at {pcap_file}"

    fields = [
        "frame.number", "frame.time_epoch", "ip.src", "ip.dst",
        "ipv6.src", "ipv6.dst", "tcp.srcport", "tcp.dstport",
        "udp.srcport", "udp.dstport", "_ws.col.protocol",
        "dns.qry.name", "tls.handshake.extensions_server_name", "http.host",
        "http.request.uri"
    ]
    command = [TSHARK_PATH, "-n", "-r", pcap_file, "-T", "fields", "-E", "header=y", "-E", "separator=,", "-E", "quote=d"]
    for field in fields:
        command.extend(["-e", field])

    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            return False, "TShark failed:\n" + result.stderr
        if not result.stdout.strip():
            return False, "TShark returned no packets."

        df = pd.read_csv(StringIO(result.stdout))
        final_columns = [
            "Packet Number", "Time (UTC)", "Timestamp", "Source", "Destination",
            "Source Port", "Destination Port", "Protocol",
            "DNS Query", "TLS SNI", "HTTP Host", "HTTP URI"
        ]

        if df.empty:
            pd.DataFrame(columns=final_columns).to_csv(network_file, index=False)
            return True, "Saved network_clean.csv (0 packets captured on this interface)"

        df["Source"] = df[["ip.src", "ipv6.src"]].bfill(axis=1).iloc[:, 0]
        df["Destination"] = df[["ip.dst", "ipv6.dst"]].bfill(axis=1).iloc[:, 0]
        df["Source Port"] = df[["tcp.srcport", "udp.srcport"]].bfill(axis=1).iloc[:, 0]
        df["Destination Port"] = df[["tcp.dstport", "udp.dstport"]].bfill(axis=1).iloc[:, 0]
        df["Time (UTC)"] = pd.to_datetime(df["frame.time_epoch"], unit="s", errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]

        df = df.rename(columns={
            "frame.number": "Packet Number",
            "frame.time_epoch": "Timestamp",
            "_ws.col.protocol": "Protocol",
            "dns.qry.name": "DNS Query",
            "tls.handshake.extensions_server_name": "TLS SNI",
            "http.host": "HTTP Host",
            "http.request.uri": "HTTP URI"
        })

        final_columns = [
            "Packet Number", "Time (UTC)", "Timestamp", "Source", "Destination",
            "Source Port", "Destination Port", "Protocol",
            "DNS Query", "TLS SNI", "HTTP Host", "HTTP URI"
        ]
        df = df[[c for c in final_columns if c in df.columns]].dropna(how="all")
        df.to_csv(network_file, index=False)
        return True, "Saved network_clean.csv"
    except Exception as e:
        return False, f"Network extraction failed: {e}"


# ==================================================
# VISUALIZATION HELPERS
# ==================================================

def render_pyvis_graph(G: nx.DiGraph, height: int = 500):
    net = Network(height=f"{height}px", width="100%", bgcolor="#0E1117", font_color="white", directed=True)
    net.from_nx(G)
    net.set_options("""
    {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -65,
          "centralGravity": 0.01,
          "springLength": 140
        },
        "solver": "forceAtlas2Based"
      }
    }
    """)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
        net.save_graph(tmp.name)
        html_content = Path(tmp.name).read_text(encoding="utf-8")
    components.html(html_content, height=height + 20)


def build_process_graph(proc_df: pd.DataFrame, max_edges: int = 60) -> nx.DiGraph:
    G = nx.DiGraph()
    subset = proc_df.dropna(subset=["Process Name", "Operation", "Path"]).drop_duplicates(
        subset=["Process Name", "Operation", "Path"]
    ).head(max_edges)

    for _, row in subset.iterrows():
        proc = str(row["Process Name"])
        target = str(row["Path"])
        op = str(row["Operation"])
        short_target = target.split("\\")[-1] if "\\" in target else target
        if len(short_target) > 35:
            short_target = short_target[:32] + "..."

        G.add_node(proc, label=proc, color="#3B82F6", shape="box", size=22)

        if "Process" in op:
            G.add_node(target, label=short_target, title=target, color="#EF4444", shape="box", size=22)
        elif "Reg" in op:
            G.add_node(target, label=short_target, title=target, color="#A855F7", shape="database", size=18)
        else:
            G.add_node(target, label=short_target, title=target, color="#F59E0B", shape="ellipse", size=18)

        G.add_edge(proc, target, label=op, color="#9CA3AF")
    return G


def build_network_graph(net_df: pd.DataFrame, max_edges: int = 60) -> nx.DiGraph:
    G = nx.DiGraph()
    subset = net_df.dropna(subset=["Source", "Destination"]).drop_duplicates(
        subset=["Source", "Destination", "Protocol", "DNS Query", "TLS SNI", "HTTP Host"]
    ).head(max_edges)

    for _, row in subset.iterrows():
        src = str(row["Source"])
        dst = str(row["Destination"])
        proto = str(row.get("Protocol", ""))

        # Check for domain indicators (DNS, TLS SNI, or HTTP Host)
        domain = None
        for col in ["DNS Query", "TLS SNI", "HTTP Host"]:
            val = row.get(col)
            if pd.notna(val) and str(val).strip() and str(val) != "nan":
                domain = str(val).strip()
                break

        G.add_node(src, label=src, color="#3B82F6", shape="box", size=22)
        G.add_node(dst, label=dst, color="#EF4444", shape="dot", size=20)

        if domain:
            G.add_node(domain, label=domain, color="#10B981", shape="ellipse", size=20)
            G.add_edge(src, domain, label="Query / SNI", color="#6EE7B7")
            G.add_edge(domain, dst, label=proto, color="#9CA3AF")
        else:
            G.add_edge(src, dst, label=proto, color="#F87171")
    return G


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:
    st.title("🔍 AI Forensic Lab")
    page = st.radio(
        "Workspace",
        ["📡 Capture & Extract", "📊 Visual Investigation"]
    )
    st.divider()
    st.caption(f"Investigations folder:\n`{INVESTIGATIONS_DIR}`")


# ==================================================
# VIEW 1: CAPTURE & EXTRACT
# ==================================================

if page == "📡 Capture & Extract":
    st.header("Windows Endpoint + Network Capture")

    col1, col2, col3 = st.columns(3)
    with col1:
        if check_program(PROCMON_PATH):
            st.success("✅ Procmon detected")
        else:
            st.error("❌ Procmon not found")
    with col2:
        if check_program(DUMPCAP_PATH):
            st.success("✅ Dumpcap detected")
        else:
            st.error("❌ Dumpcap not found")
    with col3:
        if check_program(TSHARK_PATH):
            st.success("✅ TShark detected")
        else:
            st.error("❌ TShark not found")

    st.subheader("Network Interface")
    interfaces = get_network_interfaces() if check_program(DUMPCAP_PATH) else []
    if interfaces:
        interface_options = [f"{i['number']} - {i['description']}" for i in interfaces]
        selected_interface = st.selectbox("Select network interface", interface_options)
        selected_number = selected_interface.split(" - ", 1)[0]
    else:
        st.error("No network interfaces detected.")
        selected_number = None

    st.subheader("Anti-Evasion User Simulation (Objective 2)")
    enable_simulation = st.checkbox(
        "🎭 Simulate Realistic User Activity (Decoy files, browser history & mouse movement)",
        value=True,
        disabled=st.session_state.capture_running
    )

    st.subheader("Capture Control")
    c1, c2 = st.columns(2)
    with c1:
        start_button = st.button("▶ Start Capture", disabled=st.session_state.capture_running)
    with c2:
        stop_button = st.button("⏹ Stop & Export", disabled=not st.session_state.capture_running)

    if start_button:
        if not (check_program(PROCMON_PATH) and check_program(DUMPCAP_PATH) and selected_number):
            st.error("Verify Procmon, Dumpcap, and network interface first.")
        else:
            try:
                folder, procmon_process, dumpcap_process = start_capture(selected_number)
                st.session_state.capture_running = True
                st.session_state.procmon_process = procmon_process
                st.session_state.dumpcap_process = dumpcap_process
                st.session_state.investigation_folder = folder

                if enable_simulation:
                    st.session_state.sim_stop_event = start_user_simulation(folder)

                st.rerun()
            except Exception as e:
                st.error(f"Failed to start capture: {e}")

    if stop_button:
        stop_flag = st.session_state.get("sim_stop_event")
        if isinstance(stop_flag, str):
            try:
                Path(stop_flag).write_text("stop", encoding="utf-8")
            except Exception:
                pass
            st.session_state.sim_stop_event = None

        with st.spinner("Stopping capture and flushing files..."):
            stop_capture()
        st.session_state.capture_running = False
        st.session_state.procmon_process = None
        st.session_state.dumpcap_process = None
        st.rerun()

    if st.session_state.capture_running:
        st.success(f"🟢 CAPTURE RUNNING — `{st.session_state.investigation_folder}`")

    st.divider()
    st.subheader("Evidence Extraction")
    existing_folders = list_existing_investigations()

    if not st.session_state.capture_running and existing_folders:
        default_idx = 0
        if st.session_state.investigation_folder in existing_folders:
            default_idx = existing_folders.index(st.session_state.investigation_folder)

        target_folder = st.selectbox("Select investigation folder", existing_folders, index=default_idx)

        if st.button("🔬 Extract Evidence"):
            with st.spinner("Extracting evidence files..."):
                procmon_ok, procmon_msg = extract_procmon_csv(target_folder)
                network_ok, network_msg = extract_network_csv(target_folder)
                write_evidence_manifest(target_folder)

            if procmon_ok and network_ok:
                st.success(
                    "✅ Saved files:\n"
                    "- `Cleaned/procmon_clean.csv`\n"
                    "- `Cleaned/network_clean.csv`\n"
                    "- `Report/evidence_manifest.json`"
                )
            else:
                if not procmon_ok:
                    st.error(f"❌ Procmon: {procmon_msg}")
                if not network_ok:
                    st.error(f"❌ Network: {network_msg}")

    st.divider()
    st.subheader("Send Cleaned Evidence to Host PC")

    if not st.session_state.capture_running and existing_folders:
        share_path = st.text_input(
            "Host Shared Folder Path (inside VM)",
            value=r"Z:\\",
            help="Use Z:\\ for VirtualBox auto-mount or \\\\vmware-host\\Shared Folders\\AI_Forensic_Host_Transfer for VMware"
        )

        if st.button("📤 Export Cleaned Evidence to Host"):
            try:
                exported_to = export_to_host_share(target_folder, share_path)
                st.success(f"✅ Cleaned CSVs & Manifest copied to Host: `{exported_to}`")
                st.info("Original raw captures (.pml / .pcapng) remained isolated inside the VM.")
            except Exception as e:
                st.error(f"❌ Export failed: {e}")

# ==================================================
# VIEW 2: VISUAL INVESTIGATION
# ==================================================

elif page == "📊 Visual Investigation":
    st.header("Visual Investigation Workspace")
    existing_folders = list_existing_investigations()

    if not existing_folders:
        st.warning("No investigations found. Capture and extract evidence first.")
        st.stop()

    selected_folder = st.selectbox("Select Investigation to Visualize", existing_folders)
    proc_path = os.path.join(selected_folder, "Cleaned", "procmon_clean.csv")
    net_path = os.path.join(selected_folder, "Cleaned", "network_clean.csv")

    proc_df = pd.read_csv(proc_path) if os.path.exists(proc_path) else pd.DataFrame()
    net_df = pd.read_csv(net_path) if os.path.exists(net_path) else pd.DataFrame()

    if proc_df.empty and net_df.empty:
        st.info("No extracted CSV files found in this folder's `Cleaned` directory yet. Go to **Capture & Extract** and click **Extract Evidence** first.")
        st.stop()

    # Summary KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Endpoint Events", len(proc_df))
    k2.metric("Unique Processes", proc_df["Process Name"].nunique() if "Process Name" in proc_df.columns else 0)
    k3.metric("Network Packets", len(net_df))
    k4.metric("Unique Destinations", net_df["Destination"].nunique() if "Destination" in net_df.columns else 0)

    tab1, tab2, tab3 = st.tabs(["🕸️ Process Graph", "🌐 Network Graph", "📈 Timeline & Charts"])

    # --- Tab 1: Process Graph ---
    with tab1:
        if proc_df.empty:
            st.info("No Procmon events available.")
        else:
            f1, f2 = st.columns([2, 1])
            with f1:
                processes = ["All Processes"] + sorted(proc_df["Process Name"].dropna().unique().tolist())
                chosen_proc = st.selectbox("Filter by Process", processes)
            with f2:
                max_proc_edges = st.slider("Max Graph Relationships", 15, 150, 50)

            filtered_proc = proc_df if chosen_proc == "All Processes" else proc_df[proc_df["Process Name"] == chosen_proc]
            st.caption("Blue = Process | Orange = File | Purple = Registry | Red = Child Process")
            G_proc = build_process_graph(filtered_proc, max_edges=max_proc_edges)
            render_pyvis_graph(G_proc)

            with st.expander("View Cleaned Endpoint Events Table"):
                st.dataframe(filtered_proc.head(500), use_container_width=True)

    # --- Tab 2: Network Graph ---
    with tab2:
        if net_df.empty:
            st.info("No Network events available.")
        else:
            n1, n2 = st.columns([2, 1])
            with n1:
                protos = ["All Protocols"] + sorted(net_df["Protocol"].dropna().unique().tolist())
                chosen_proto = st.selectbox("Filter by Protocol", protos)
            with n2:
                max_net_edges = st.slider("Max Network Links", 15, 150, 50)

            filtered_net = net_df if chosen_proto == "All Protocols" else net_df[net_df["Protocol"] == chosen_proto]
            st.caption("Blue = Source IP | Green = Domain (DNS / SNI / HTTP) | Red = Destination IP")
            G_net = build_network_graph(filtered_net, max_edges=max_net_edges)
            render_pyvis_graph(G_net)

            with st.expander("View Cleaned Network Packets Table"):
                st.dataframe(filtered_net.head(500), use_container_width=True)

    # --- Tab 3: Timeline & Charts ---
    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            if not proc_df.empty and "Operation" in proc_df.columns:
                op_counts = proc_df["Operation"].value_counts().reset_index()
                op_counts.columns = ["Operation", "Count"]
                fig_ops = px.bar(op_counts, x="Operation", y="Count", title="Endpoint Operations Breakdown", color="Operation")
                st.plotly_chart(fig_ops, use_container_width=True)

        with c2:
            if not net_df.empty and "Protocol" in net_df.columns:
                proto_counts = net_df["Protocol"].value_counts().head(10).reset_index()
                proto_counts.columns = ["Protocol", "Packets"]
                fig_proto = px.pie(proto_counts, names="Protocol", values="Packets", title="Top Network Protocols")
                st.plotly_chart(fig_proto, use_container_width=True)

        if not net_df.empty and "Timestamp" in net_df.columns:
            net_time = net_df.copy()
            net_time["Time"] = pd.to_datetime(net_time["Timestamp"], unit="s", errors="coerce")
            net_time = net_time.dropna(subset=["Time"])
            if not net_time.empty:
                per_sec = net_time.set_index("Time").resample("1s").size().reset_index(name="Packets")
                fig_time = px.line(per_sec, x="Time", y="Packets", title="Network Packet Rate Over Time (Packets/sec)")
                st.plotly_chart(fig_time, use_container_width=True)