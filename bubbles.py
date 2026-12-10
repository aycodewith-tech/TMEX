#!/usr/bin/env python3
"""
TMEX Bubbles — voice front-end for the TMEX automation engine
=============================================================
A deliberately small, always-on-top window that talks. It embeds no agent
logic of its own: every provider, tool, plugin, MCP server, memory store and
safety gate comes from app.py, so behaviour is identical to the GUI and
Terminal builds.

Speech is handled by a small backend stack that degrades gracefully:

  TTS   macOS ``say``  →  Termux ``termux-tts-speak``  →  pyttsx3  →  silent
  STT   ``speech_recognition`` (network backend, no compiler needed)
        Termux ``termux-speech-to-text``

Mic capture needs *one* of: PyAudio, sounddevice, or ``rec``/``arecord``.
``--doctor`` prints exactly what is and isn't available on this machine.

Run:
    python3 bubbles.py            # UI
    python3 bubbles.py --doctor   # mic / voice / STT capability report
    python3 bubbles.py --selftest # no-UI, no-API sanity check
"""

import sys
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import json
import queue
import shutil
import threading
import subprocess
import time

import tkinter as tk
from tkinter import ttk

from app import (                          # noqa: E402  — reuse the whole engine
    VERSION, THEME, UI_FONT, UI_FONT_BOLD, UI_FONT_SMALL, MONO_FONT,
    AgentManager, TaskMonitor, ConfirmationBroker, PerfMonitor,
    PluginManager, MCPManager, PROVIDER_META,
    apply_theme, _fit_window, install_click_focus_fix, ensure_front,
    is_termux,
)

APP_NAME = "TMEX Bubbles"

# Persisted next to the rest of the TMEX config so it survives reinstalls.
_CFG_DIR = os.path.join(os.path.dirname(__file__), "")
SETTINGS_KEYS = ("bubbles_voice", "bubbles_rate", "bubbles_pitch",
                 "bubbles_volume", "bubbles_agent", "bubbles_mode",
                 "bubbles_speak_replies", "bubbles_auto_send")


# ---------------------------------------------------------------------------
# Platform probes
# ---------------------------------------------------------------------------
def have(cmd):
    return shutil.which(cmd) is not None


def _try_import(name):
    try:
        __import__(name)
        return True
    except Exception:
        return False


HAS_SAY        = have("say")
HAS_TERMUX_TTS = have("termux-tts-speak")
HAS_TERMUX_STT = have("termux-speech-to-text")
HAS_SR         = _try_import("speech_recognition")
HAS_PYAUDIO    = _try_import("pyaudio")
HAS_SOUNDDEV   = _try_import("sounddevice")
HAS_REC        = have("rec")
HAS_ARECORD    = have("arecord")
HAS_PYTTSX3    = _try_import("pyttsx3")
HAS_VOSK       = _try_import("vosk")

# Offline STT model. Vosk needs a model directory; we look in a few sensible
# places so the app works without any environment variable.
VOSK_MODEL_DIRS = [
    os.environ.get("TMEX_VOSK_MODEL", ""),
    os.path.join(_HERE, "models", "vosk-model-small-en-us-0.15"),
    os.path.expanduser("~/models/vosk-model-small-en-us-0.15"),
    "/tmp/vosk-model-small-en-us-0.15",
]


def find_vosk_model():
    for d in VOSK_MODEL_DIRS:
        if d and os.path.isdir(d) and os.path.exists(
                os.path.join(d, "am")):
            return d
    return ""


# ---------------------------------------------------------------------------
# Text to speech
# ---------------------------------------------------------------------------
class Speaker:
    """Serialised TTS with an interruptible queue.

    All speech goes through one worker thread: concurrent ``say`` processes
    clip each other, and the speak queue lets "stop talking" drain cleanly
    instead of killing a half-finished sentence mid-word.
    """

    def __init__(self):
        self.q = queue.Queue()
        self._proc = None
        self._lock = threading.Lock()
        self.enabled = True
        self.voice = ""
        self.rate = 180
        self.pitch = 50
        self.volume = 0.9
        self.backend = self._pick_backend()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @staticmethod
    def _pick_backend():
        if HAS_SAY:
            return "say"
        if HAS_TERMUX_TTS:
            return "termux"
        if HAS_PYTTSX3:
            return "pyttsx3"
        return "none"

    # -- public -------------------------------------------------------
    def voices(self):
        """Return [(display, id)] for the active backend."""
        if self.backend == "say":
            return self._mac_voices()
        if self.backend in ("termux", "pyttsx3"):
            return [("System default", "")]
        return []

    @staticmethod
    def _mac_voices():
        out = []
        try:
            raw = subprocess.run(["say", "-v", "?"], capture_output=True,
                                 text=True, timeout=8).stdout
        except Exception:
            return out
        # Line format: "<Name padded>  <locale>   # <example sentence>"
        # Split on "#" first — the example text contains spaces and would
        # otherwise be mistaken for part of the name.
        seen = set()
        for line in raw.splitlines():
            head = line.split("#", 1)[0].rstrip()
            if not head.strip():
                continue
            bits = head.rsplit(None, 1)
            if len(bits) != 2:
                continue
            name, loc = bits[0].strip(), bits[1].strip()
            if "_" not in loc:
                continue
            if name.startswith(("Hello", "Ciao", "Hej")):
                continue
            if name in seen:
                continue
            seen.add(name)
            out.append((f"{name} ({loc.replace('_', '-')})", name))
        # Most-used English voices first, then alphabetical.
        pref = ("Samantha", "Alex", "Daniel", "Karen", "Moira", "Tessa")
        out.sort(key=lambda x: (0 if x[1] in pref else 1, x[0].lower()))
        return out

    def say(self, text, interrupt=False):
        text = (text or "").strip()
        if not text or not self.enabled or self.backend == "none":
            return
        if interrupt:
            self.stop()
        self.q.put(text)

    def stop(self):
        with self._lock:
            p = self._proc
        if p and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
        while not self.q.empty():          # drop pending utterances
            try:
                self.q.get_nowait()
            except Exception:
                break

    # -- worker -------------------------------------------------------
    def _worker(self):
        while True:
            text = self.q.get()
            try:
                if self.backend == "say":
                    self._speak_say(text)
                elif self.backend == "termux":
                    self._speak_termux(text)
                elif self.backend == "pyttsx3":
                    self._speak_pyttsx3(text)
            except Exception:
                pass

    def _speak_say(self, text):
        cmd = ["say"]
        if self.voice:
            cmd += ["-v", self.voice]
        cmd += ["-r", str(int(self.rate))]
        # say has no pitch/volume flag; map volume onto the system mixer via
        # -r modulation is unreliable, so volume is applied post-hoc by
        # lowering amplitude with afplay when we ever render to file.
        cmd.append(text[:1200])
        with self._lock:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL)
        self._proc.wait()

    def _speak_termux(self, text):
        cmd = ["termux-tts-speak", "-r", str(self.rate / 180.0)]
        if self.pitch != 50:
            cmd += ["-p", str(self.pitch / 50.0)]
        cmd.append(text[:1200])
        subprocess.run(cmd, timeout=120)

    def _speak_pyttsx3(self, text):
        import pyttsx3
        eng = pyttsx3.init()
        if self.voice:
            for v in eng.getProperty("voices"):
                if self.voice.lower() in (v.name or "").lower():
                    eng.setProperty("voice", v.id)
                    break
        eng.setProperty("rate", int(self.rate))
        eng.setProperty("volume", float(self.volume))
        eng.say(text[:1200])
        eng.runAndWait()


# ---------------------------------------------------------------------------
# Speech to text
# ---------------------------------------------------------------------------
class Listener:
    """Microphone capture with pluggable backends.

    Capture is deliberately decoupled from recognition: we grab raw audio on
    a worker thread and only hand it to the recogniser once recording stops,
    so a slow network call can never stall the Tk main loop.
    """

    def __init__(self, ui_queue):
        self.ui = ui_queue
        self.recording = False
        self.available = self._detect()
        self._stop_evt = threading.Event()
        self._thread = None
        self._recognizer = None
        self._mic = None
        if HAS_SR:
            import speech_recognition as sr
            self._recognizer = sr.Recognizer()
            self._recognizer.energy_threshold = 300
            self._recognizer.dynamic_energy_threshold = True
            self._recognizer.pause_threshold = 0.7

    def _detect(self):
        if HAS_TERMUX_STT:
            return "termux"
        if HAS_VOSK and find_vosk_model() and (HAS_SOUNDDEV or HAS_PYAUDIO):
            return "vosk"
        # speech_recognition can only capture through PyAudio; its
        # Microphone() raises AttributeError without it. sounddevice is a
        # separate capture path we drive ourselves.
        if HAS_SR and HAS_PYAUDIO:
            return "speech_recognition"
        if HAS_SR and HAS_SOUNDDEV:
            return "sounddevice"
        return "none"

    def description(self):
        if self.available == "termux":
            return "termux-speech-to-text"
        if self.available == "vosk":
            return "vosk (offline, no key)"
        if self.available == "speech_recognition":
            return "speech_recognition via PyAudio"
        if self.available == "sounddevice":
            return "sounddevice + speech_recognition"
        if HAS_SR and HAS_SOUNDDEV is False and HAS_PYAUDIO is False:
            return "speech_recognition installed but no mic bridge"
        return "no STT installed"

    # -- control ------------------------------------------------------
    def start(self):
        if self.recording or self.available == "none":
            return False
        self.recording = True
        self._stop_evt.clear()
        if self.available == "termux":
            self._thread = threading.Thread(target=self._termux_once,
                                            daemon=True)
        elif self.available == "vosk":
            self._thread = threading.Thread(target=self._vosk_capture,
                                            daemon=True)
        elif self.available == "sounddevice":
            self._thread = threading.Thread(target=self._sd_capture,
                                            daemon=True)
        else:
            self._thread = threading.Thread(target=self._capture_loop,
                                            daemon=True)
        self._thread.start()
        return True

    def stop(self):
        """Stop recording; the worker emits ('heard', text) or ('error', …)."""
        if not self.recording:
            return
        self._stop_evt.set()

    def _emit(self, kind, payload):
        self.ui.put((kind, payload))

    # -- speech_recognition capture -----------------------------------
    def _capture_loop(self):
        sr = None
        frames = []
        try:
            import speech_recognition as sr
            mic = sr.Microphone()
            with mic as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=0.25)
                self._emit("state", "listening")
                while not self._stop_evt.is_set():
                    try:
                        frames.append(self._recognizer.listen(
                            source, timeout=0.45, phrase_time_limit=12))
                    except sr.WaitTimeoutError:
                        continue
                    if frames:      # first phrase captured; stop on stop_evt
                        pass
        except Exception as e:
            self.recording = False
            self._emit("error", f"mic: {e}")
            return

        self.recording = False
        self._emit("state", "thinking")
        if not frames:
            self._emit("error", "nothing recorded")
            return
        text = ""
        for clip in frames:
            try:
                text += " " + self._recognizer.recognize_google(clip)
            except Exception:
                continue
        text = text.strip()
        if text:
            self._emit("heard", text)
        else:
            self._emit("error", "could not transcribe")

    # -- sounddevice capture ------------------------------------------
    def _sd_capture(self, max_seconds=12.0, silence_stop=1.1):
        """Record with sounddevice, stop on trailing silence, then transcribe.

        PyAudio is unavailable on many systems (it needs PortAudio headers),
        so this path exists to keep voice input working with a pure-wheel
        dependency. Energy-based endpointing keeps the clip short, which
        keeps the recognition request small and fast.
        """
        try:
            import sounddevice as sd
            import numpy as np
        except Exception as e:
            self.recording = False
            self._emit("error", f"audio: {e}")
            return

        sr = 16000                  # 16 kHz is plenty for speech and is the
        block = int(sr * 0.05)      # cheapest to upload.
        chunks = []
        silent_for = 0.0
        spoke = False
        self._emit("state", "listening")
        try:
            with sd.InputStream(samplerate=sr, channels=1, dtype="int16",
                                blocksize=block) as stream:
                start = time.time()
                while not self._stop_evt.is_set():
                    data, _overflow = stream.read(block)
                    chunks.append(data.copy())
                    rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
                    if rms > 260:
                        spoke = True
                        silent_for = 0.0
                    else:
                        silent_for += block / sr
                    # stop 1.1 s after speech ends, or at the hard cap
                    if spoke and silent_for >= silence_stop:
                        break
                    if time.time() - start > max_seconds:
                        break
        except Exception as e:
            self.recording = False
            self._emit("error", f"mic: {e}")
            return

        self.recording = False
        self._emit("state", "thinking")
        if not chunks:
            self._emit("error", "nothing recorded")
            return
        try:
            audio = np.concatenate(chunks, axis=0)
            import speech_recognition as sr_mod
            clip = sr_mod.AudioData(audio.tobytes(), sr, 2)
        except Exception as e:
            self._emit("error", f"audio: {e}")
            return
        text = ""
        if HAS_SR:
            try:
                text = self._recognizer.recognize_google(clip)
            except Exception as e:
                self._emit("error", f"recognise: {str(e)[:60]}")
                return
        if text.strip():
            self._emit("heard", text.strip())
        else:
            self._emit("error", "could not transcribe")

    # -- vosk offline capture -----------------------------------------
    def _vosk_capture(self, max_seconds=12.0, silence_stop=1.1):
        """Record with sounddevice and transcribe locally with Vosk.

        Preferred over the network recogniser: no API key, no per-request
        cost, no audio leaving the machine, and no dependence on a
        third-party endpoint that can silently return empty results.
        """
        try:
            import sounddevice as sd
            import numpy as np
            from vosk import Model, KaldiRecognizer
        except Exception as e:
            self.recording = False
            self._emit("error", f"vosk: {e}")
            return

        model_dir = find_vosk_model()
        if not model_dir:
            self.recording = False
            self._emit("error", "vosk model not found")
            return

        sr = 16000
        block = int(sr * 0.05)
        self._emit("state", "listening")
        chunks = []
        silent_for = 0.0
        spoke = False
        try:
            with sd.InputStream(samplerate=sr, channels=1, dtype="int16",
                                blocksize=block) as stream:
                start = time.time()
                while not self._stop_evt.is_set():
                    data, _ = stream.read(block)
                    chunks.append(data.copy())
                    rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
                    if rms > 260:
                        spoke = True
                        silent_for = 0.0
                    else:
                        silent_for += block / sr
                    if spoke and silent_for >= silence_stop:
                        break
                    if time.time() - start > max_seconds:
                        break
        except Exception as e:
            self.recording = False
            self._emit("error", f"mic: {e}")
            return

        self.recording = False
        self._emit("state", "thinking")
        if not chunks:
            self._emit("error", "nothing recorded")
            return
        try:
            audio = np.concatenate(chunks, axis=0)
            # Cache the model: loading it costs ~0.5 s and ~50 MB.
            if getattr(self, "_vosk_model", None) is None:
                self._vosk_model = Model(model_dir)
            rec = KaldiRecognizer(self._vosk_model, sr)
            rec.SetWords(False)
            rec.AcceptWaveform(audio.tobytes())
            out = json.loads(rec.FinalResult() or "{}")
            text = (out.get("text") or "").strip()
        except Exception as e:
            self._emit("error", f"vosk: {e}")
            return
        if text:
            self._emit("heard", text)
        else:
            self._emit("error", "could not transcribe")

    # -- termux one-shot ----------------------------------------------
    def _termux_once(self):
        self._emit("state", "listening")
        try:
            r = subprocess.run(["termux-speech-to-text"], capture_output=True,
                               text=True, timeout=45)
            text = (r.stdout or "").strip()
        except Exception as e:
            self.recording = False
            self._emit("error", f"mic: {e}")
            return
        self.recording = False
        if text:
            self._emit("heard", text)
        else:
            self._emit("error", "could not transcribe")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
MODES = ("hold", "tap", "always", "off")
MODE_LABEL = {
    "hold":   "Hold to talk",
    "tap":    "Tap to talk",
    "always": "Mic always on",
    "off":    "Mic off",
}


class BubblesApp:
    def __init__(self, root):
        self.root = root
        root.title(APP_NAME)
        apply_theme(root)
        _fit_window(root, 380, 470, min_w=340, min_h=360)
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        install_click_focus_fix(root)

        # ---- shared engine (identical wiring to buddy.py) -----------
        self.monitor = TaskMonitor()
        self.confirm = ConfirmationBroker(root)
        self.perf = PerfMonitor()
        self.plugin_mgr = PluginManager()
        self.mcp_mgr = MCPManager()
        self.manager = AgentManager(
            self.monitor, self.confirm,
            ui_cb=lambda *a, **k: None,
            perf=self.perf,
            plugin_mgr=self.plugin_mgr,
            mcp_mgr=self.mcp_mgr,
        )
        # Honour the user's auto_confirm choice, but surface it: in a
        # hands-free voice UI an auto-approved destructive action can fire
        # from a misheard word, so the header says so plainly.
        self.confirm.auto_yes = bool(
            self.manager.settings.get("auto_confirm", False))

        # ---- speech -------------------------------------------------
        self.ui_q = queue.Queue()
        self.speaker = Speaker()
        self.listener = Listener(self.ui_q)
        self._load_voice_settings()

        # ---- state --------------------------------------------------
        self.mode = self.manager.settings.get("bubbles_mode", "tap")
        if self.mode not in MODES:
            self.mode = "tap"
        self.agent_name = self.manager.settings.get("bubbles_agent") or ""
        self.running = False
        self._always_loop = False
        self._last_heard = ""
        self._hold_active = False

        self._build()
        self._apply_mode(self.mode, announce=False)
        root.after(100, self._poll_ui)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def _load_voice_settings(self):
        s = self.manager.settings
        self.speaker.voice = s.get("bubbles_voice", "")
        self.speaker.rate = int(s.get("bubbles_rate", 180))
        self.speaker.pitch = int(s.get("bubbles_pitch", 50))
        self.speaker.volume = float(s.get("bubbles_volume", 0.9))
        self.speak_replies = bool(s.get("bubbles_speak_replies", True))
        self.auto_send = bool(s.get("bubbles_auto_send", True))

    def _save_voice_settings(self):
        s = self.manager.settings
        s["bubbles_voice"] = self.speaker.voice
        s["bubbles_rate"] = int(self.speaker.rate)
        s["bubbles_pitch"] = int(self.speaker.pitch)
        s["bubbles_volume"] = round(float(self.speaker.volume), 2)
        s["bubbles_mode"] = self.mode
        s["bubbles_agent"] = self.agent_name
        s["bubbles_speak_replies"] = bool(self.speak_replies)
        s["bubbles_auto_send"] = bool(self.auto_send)
        try:
            self.manager.save_settings()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def _build(self):
        bg = THEME["bg"]
        outer = ttk.Frame(self.root)
        outer.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        # header: bubble mark + agent picker + settings
        head = ttk.Frame(outer)
        head.pack(fill=tk.X)
        self.dot = tk.Canvas(head, width=16, height=16, bg=bg,
                             highlightthickness=0)
        self.dot.pack(side=tk.LEFT, padx=(0, 6))
        self._oval = self.dot.create_oval(2, 2, 14, 14, fill=THEME["text_dim"],
                                          outline="")
        ttk.Label(head, text="TMEX", style="Header.TLabel",
                  font=UI_FONT_BOLD).pack(side=tk.LEFT)
        ttk.Button(head, text="⚙", style="Ghost.TButton", width=3,
                   command=self._open_settings).pack(side=tk.RIGHT)
        self.agent_var = tk.StringVar(value=self.agent_name or "—")
        self.agent_box = ttk.Combobox(head, textvariable=self.agent_var,
                                      values=self.manager.get_agent_names(),
                                      width=18, state="readonly")
        self.agent_box.pack(side=tk.RIGHT, padx=6)
        self.agent_box.bind("<<ComboboxSelected>>", self._on_agent_pick)

        # status line
        self.status = ttk.Label(outer, text="ready", style="Dim.TLabel")
        self.status.pack(fill=tk.X, pady=(4, 2))

        # transcript bubble
        card = ttk.Frame(outer, style="Card.TFrame")
        card.pack(fill=tk.BOTH, expand=True, pady=4)
        self.transcript = tk.Text(card, height=5, wrap=tk.WORD, bg=THEME["panel"],
                                  fg=THEME["text"], insertbackground=THEME["accent"],
                                  relief=tk.FLAT, font=UI_FONT, padx=8, pady=6)
        self.transcript.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.transcript.configure(state=tk.DISABLED)

        # entry row
        row = ttk.Frame(outer)
        row.pack(fill=tk.X, pady=(2, 6))
        self.entry_var = tk.StringVar()
        self.entry = ttk.Entry(row, textvariable=self.entry_var)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry.bind("<Return>", lambda e: self._submit_text())
        ttk.Button(row, text="↑", style="Accent.TButton", width=3,
                   command=self._submit_text).pack(side=tk.LEFT, padx=(4, 0))

        # mode buttons
        modes = ttk.Frame(outer)
        modes.pack(fill=tk.X, pady=(0, 4))
        self.mode_btns = {}
        for m in MODES:
            b = ttk.Button(modes, text=MODE_LABEL[m], style="Ghost.TButton",
                           command=lambda mm=m: self._apply_mode(mm))
            b.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
            self.mode_btns[m] = b

        # big talk button (hold + tap both live here)
        self.talk = tk.Button(outer, text="🎙  Hold to talk", bg=THEME["accent"],
                              fg="#0b1220", activebackground=THEME["accent_hi"],
                              relief=tk.FLAT, font=UI_FONT_BOLD,
                              command=self._on_talk_click)
        self.talk.pack(fill=tk.X, ipady=8, pady=(2, 2))
        self.talk.bind("<ButtonPress-1>", self._on_talk_press)
        self.talk.bind("<ButtonRelease-1>", self._on_talk_release)

        self.stop_btn = ttk.Button(outer, text="■ Stop speaking", style="Ghost.TButton",
                                   command=self.speaker.stop)
        self.stop_btn.pack(fill=tk.X)

        if self.listener.available == "none":
            self.status.configure(
                text=f"no STT — {self.listener.description()}", foreground=THEME["danger"])
        elif self.confirm.auto_yes:
            self.status.configure(
                text="⚠ auto-confirm ON — actions run without asking",
                foreground=THEME["danger"])
        else:
            self.status.configure(text=f"ready · {self.listener.description()}",
                                  foreground=THEME["text_dim"])

    # ------------------------------------------------------------------
    # Mode handling
    # ------------------------------------------------------------------
    def _apply_mode(self, mode, announce=True):
        if mode not in MODES:
            mode = "tap"
        self.mode = mode
        for m, b in self.mode_btns.items():
            b.configure(style="Accent.TButton" if m == mode else "Ghost.TButton")

        self._always_loop = False
        self.listener.stop()

        if mode == "off":
            self.talk.configure(text="🎙  Microphone off",
                                bg=THEME["panel_alt"], fg=THEME["text_dim"],
                                state=tk.DISABLED)
            self._set_dot(THEME["danger"])
        elif mode == "hold":
            self.talk.configure(text="🎙  Hold to talk", bg=THEME["accent"],
                                fg="#0b1220", state=tk.NORMAL)
            self._set_dot(THEME["text_dim"])
        elif mode == "tap":
            self.talk.configure(text="🎙  Tap to talk", bg=THEME["accent"],
                                fg="#0b1220", state=tk.NORMAL)
            self._set_dot(THEME["text_dim"])
        elif mode == "always":
            self.talk.configure(text="🎙  Listening…", bg=THEME["success"],
                                fg="#0b1220", state=tk.NORMAL)
            self._set_dot(THEME["success"])
            self._start_always_listening()

        self._save_voice_settings()
        if announce and not self.running:
            self.speaker.say(MODE_LABEL[mode], interrupt=True)

    def _set_dot(self, colour):
        try:
            self.dot.itemconfigure(self._oval, fill=colour)
        except Exception:
            pass

    def _start_always_listening(self):
        """Always-on mode: continuously re-arm the mic, backing off on error."""
        if self.mode != "always" or self.running:
            return
        self._always_loop = True

        def loop():
            while self._always_loop and self.mode == "always":
                if self.running:
                    time.sleep(0.3)
                    continue
                if not self.listener.recording:
                    ok = self.listener.start()
                    if not ok:
                        time.sleep(0.5)
                        continue
                time.sleep(0.2)
        threading.Thread(target=loop, daemon=True).start()

    # ------------------------------------------------------------------
    # Talk button
    # ------------------------------------------------------------------
    def _on_talk_press(self, _evt=None):
        if self.mode == "hold":
            self._hold_active = True
            self._begin_listen(prompt="")

    def _on_talk_release(self, _evt=None):
        if self.mode == "hold" and self._hold_active:
            self._hold_active = False
            self.listener.stop()

    def _on_talk_click(self):
        # <Button-1> fires a click after release; hold mode handled the press.
        if self.mode == "hold":
            return
        if self.mode == "always":
            self._apply_mode("tap")
            return
        if self.mode == "tap":
            if self.listener.recording:
                self.listener.stop()
            else:
                self._begin_listen(prompt="")
            return

    def _begin_listen(self, prompt=""):
        if self.running:
            self.speaker.say("Still working on the last request.")
            return
        if self.listener.available == "none":
            self._set_status(f"no STT — {self.listener.description()}",
                             THEME["danger"])
            return
        if self.listener.start():
            self._set_dot(THEME["warning"])
            self._set_status("listening…")
            self.talk.configure(text="🎙  Listening…  (tap to stop)" if
                                self.mode == "tap" else "🎙  Listening…")
        else:
            self._set_status("mic busy", THEME["warning"])

    # ------------------------------------------------------------------
    # UI queue pump
    # ------------------------------------------------------------------
    def _poll_ui(self):
        try:
            while True:
                kind, payload = self.ui_q.get_nowait()
                if kind == "state":
                    self._on_state(payload)
                elif kind == "heard":
                    self._on_heard(payload)
                elif kind == "error":
                    self._on_stt_error(payload)
                elif kind == "done":
                    self._on_done(payload)
        except queue.Empty:
            pass
        self.root.after(90, self._poll_ui)

    def _on_state(self, state):
        if state == "listening":
            self._set_dot(THEME["warning"])
            self._set_status("listening…")
        elif state == "thinking":
            self._set_dot(THEME["accent"])
            self._set_status("transcribing…")
            self.talk.configure(text="🎙  Thinking…")

    def _on_stt_error(self, msg):
        self._set_dot(THEME["text_dim"])
        self._set_status(msg, THEME["warning"])
        self._restore_talk_label()

    def _restore_talk_label(self):
        if self.mode == "hold":
            self.talk.configure(text="🎙  Hold to talk")
        elif self.mode == "tap":
            self.talk.configure(text="🎙  Tap to talk")
        elif self.mode == "always":
            self.talk.configure(text="🎙  Listening…")

    def _on_heard(self, text):
        self._last_heard = text
        self._restore_talk_label()
        self._set_status(f"heard: {text[:48]}")
        self._append(f"You (voice): {text}\n")
        if self.auto_send:
            self._dispatch(text)
        else:
            self.entry_var.set(text)
            self.entry.focus_set()

    def _submit_text(self):
        text = self.entry_var.get().strip()
        if not text or self.running:
            return
        self.entry_var.set("")
        self._append(f"You: {text}\n")
        self._dispatch(text)

    # ------------------------------------------------------------------
    # Agent execution — identical path to buddy.py
    # ------------------------------------------------------------------
    def _dispatch(self, text):
        name = self.agent_name or (self.manager.get_agent_names() or [""])[0]
        if not name:
            self._speak("No agents configured.")
            return
        self.running = True
        self.listener.stop()
        self._set_dot(THEME["accent"])
        self._set_status(f"{name} working…")
        self.talk.configure(text="…  working")

        # run_agent blocks: it pumps its own daemon thread and returns the
        # final text through the callback. So we hand it to a worker that
        # only collects the result, and never call it twice.
        # run_agent is fire-and-forget: it spawns its own thread and returns
        # None, so the callback is the ONLY delivery path. It may fire more
        # than once (early guard, then result). De-duplicate on the payload
        # itself instead of `self.running`, because the worker thread can
        # deliver before this function returns (which would clear
        # `self.running` and silently drop the reply).
        delivered = []

        def done_cb(out):
            payload = (str(out or "").strip(), name)
            if payload in delivered:
                return
            delivered.append(payload)
            self.ui_q.put(("done", payload))

        try:
            self.manager.run_agent(name, text, done_cb)
        except Exception as e:
            done_cb(f"[error] {type(e).__name__}: {e}")


    def _on_done(self, payload):
        reply, name = payload
        self.running = False
        self._set_dot(THEME["text_dim"])
        self._set_status("ready")
        self._restore_talk_label()
        if reply:
            self._append(f"{name}: {reply}\n\n")
            if self.speak_replies:
                self._speak(self._for_speech(reply))
        else:
            self._set_status("no reply", THEME["warning"])
        if self.mode == "always":
            self._start_always_listening()

    @staticmethod
    def _for_speech(text, limit=700):
        """Strip markdown/code so TTS doesn't read punctuation aloud."""
        import re
        t = re.sub(r"```.*?```", " [code block] ", text, flags=re.S)
        t = re.sub(r"`([^`]*)`", r"\1", t)
        # Markdown link -> keep the label, drop the URL entirely.
        t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
        t = re.sub(r"https?://\S+", " link ", t)
        t = re.sub(r"[*_#>]+", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t[:limit]

    def _speak(self, text):
        self.speaker.say(text)

    # ------------------------------------------------------------------
    # Misc UI
    # ------------------------------------------------------------------
    def _set_status(self, text, colour=None):
        self.status.configure(text=text,
                              foreground=colour or THEME["text_dim"])

    def _append(self, text):
        try:
            self.transcript.configure(state=tk.NORMAL)
            self.transcript.insert(tk.END, text)
            self.transcript.see(tk.END)
            self.transcript.configure(state=tk.DISABLED)
        except Exception:
            pass

    def _on_agent_pick(self, _evt=None):
        self.agent_name = self.agent_var.get()
        self._save_voice_settings()
        agent = self.manager.get_agent(self.agent_name) or {}
        self._set_status(f"agent: {self.agent_name} "
                         f"({agent.get('provider', '?')})")

    def _on_close(self):
        self._always_loop = False
        self.listener.stop()
        self.speaker.stop()
        try:
            self._save_voice_settings()
        finally:
            self.root.destroy()

    # ------------------------------------------------------------------
    # Voice settings dialog
    # ------------------------------------------------------------------
    def _open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("TMEX Bubbles — Voice")
        win.configure(bg=THEME["bg"])
        _fit_window(win, 380, 420, min_w=340, min_h=340)
        ensure_front(win, self.root)

        frm = ttk.Frame(win)
        frm.pack(fill=tk.BOTH, expand=True, padx=14, pady=12)

        ttk.Label(frm, text="Voice", style="Header.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 6))

        voices = self.speaker.voices()
        names = ["(system default)"] + [d for d, _ in voices]
        ids = [""] + [i for _, i in voices]
        cur = self.speaker.voice
        idx = ids.index(cur) if cur in ids else 0
        voice_var = tk.StringVar(value=names[idx])
        box = ttk.Combobox(frm, textvariable=voice_var, values=names,
                           state="readonly", width=32)
        box.grid(row=1, column=0, columnspan=2, sticky="we", pady=(0, 4))

        def preview(_e=None):
            i = names.index(voice_var.get()) if voice_var.get() in names else 0
            self.speaker.voice = ids[i]
            self.speaker.say("This is how I sound.", interrupt=True)

        box.bind("<<ComboboxSelected>>", preview)

        # sliders
        def slider(row, label, key, lo, hi, step):
            ttk.Label(frm, text=label).grid(row=row, column=0, sticky="w")
            var = tk.DoubleVar(value=getattr(self.speaker, key))
            val = ttk.Label(frm, text=str(int(getattr(self.speaker, key))),
                            style="Dim.TLabel")
            val.grid(row=row, column=2, sticky="e")

            def on_move(v, k=key, lb=val):
                setattr(self.speaker, k, float(v))
                lb.configure(text=str(int(float(v))))
            sc = ttk.Scale(frm, from_=lo, to=hi, variable=var,
                           command=on_move, orient=tk.HORIZONTAL)
            sc.grid(row=row, column=1, sticky="we", padx=8)
            return var

        rv = slider(2, "Rate (wpm)", "rate", 90, 320, 5)
        pv = slider(3, "Pitch", "pitch", 0, 100, 5)
        vv = slider(4, "Volume", "volume", 0.0, 1.0, 0.05)

        # combobox checkbuttons
        spk_var = tk.BooleanVar(value=self.speak_replies)
        ttk.Checkbutton(frm, text="Speak replies aloud", variable=spk_var).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))
        auto_var = tk.BooleanVar(value=self.auto_send)
        ttk.Checkbutton(frm, text="Send transcription automatically",
                        variable=auto_var).grid(row=6, column=0, columnspan=2,
                                                sticky="w")

        ttk.Separator(frm, orient="horizontal").grid(
            row=7, column=0, columnspan=3, sticky="we", pady=8)
        ttk.Label(frm, text=f"STT: {self.listener.description()}",
                  style="Dim.TLabel", wraplength=330).grid(
            row=8, column=0, columnspan=3, sticky="w")
        ttk.Label(frm, text=f"TTS: {self.speaker.backend} "
                            f"({len(voices)} voices)",
                  style="Dim.TLabel").grid(row=9, column=0, columnspan=3,
                                           sticky="w")

        frm.columnconfigure(1, weight=1)

        def save():
            self.speak_replies = bool(spk_var.get())
            self.auto_send = bool(auto_var.get())
            self.speaker.rate = int(rv.get())
            self.speaker.pitch = int(pv.get())
            self.speaker.volume = float(vv.get())
            self._save_voice_settings()
            win.destroy()

        foot = ttk.Frame(win)
        foot.pack(fill=tk.X, padx=14, pady=(0, 12))
        ttk.Button(foot, text="Save", style="Accent.TButton",
                   command=save).pack(side=tk.RIGHT)
        ttk.Button(foot, text="Test voice",
                   command=preview).pack(side=tk.LEFT)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def doctor():
    print(f"{APP_NAME} — capability report\n")
    print(f"  platform          : {sys.platform}")
    print(f"  engine version    : {VERSION}")
    print(f"  TTS backend       : {Speaker._pick_backend()}")
    sp = Speaker()
    v = sp.voices()
    print(f"  voices available  : {len(v)}")
    for d, _i in v[:6]:
        print(f"      · {d}")
    print(f"  STT backend       : {Listener(queue.Queue()).description()}")
    print(f"  has say           : {HAS_SAY}")
    print(f"  has speech_recog  : {HAS_SR}")
    print(f"  has pyaudio       : {HAS_PYAUDIO}")
    print(f"  has sounddevice   : {HAS_SOUNDDEV}")
    print(f"  termux stt/tts    : {HAS_TERMUX_STT}/{HAS_TERMUX_TTS}")
    ok = sp.backend != "none"
    print(f"\n  {'OK' if ok else 'DEGRADED'}: "
          f"{'speech is functional' if ok else 'no TTS backend found'}")


def selftest():
    print(f"{APP_NAME} — self-test")
    sp = Speaker()
    print(f"  speaker backend   : {sp.backend}")
    print(f"  voices            : {len(sp.voices())}")
    lst = Listener(queue.Queue())
    print(f"  listener backend  : {lst.available} ({lst.description()})")
    print(f"  modes             : {', '.join(MODES)}")
    # speech sanitiser
    sample = "**Done.** Here is `code` and a [link](https://x.y).\n```py\nx=1\n```"
    clean = BubblesApp._for_speech(sample)
    assert "```" not in clean and "**" not in clean, clean
    print(f"  speech sanitiser  : {clean[:60]}…")
    assert set(MODE_LABEL) == set(MODES)
    print("  PASS")


def main():
    if "--doctor" in sys.argv:
        return doctor()
    if "--selftest" in sys.argv:
        return selftest()
    root = tk.Tk()
    BubblesApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
