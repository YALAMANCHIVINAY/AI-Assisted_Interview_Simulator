import streamlit as st
import random
import re
import plotly.graph_objects as go
from sentence_transformers import SentenceTransformer, util
import speech_recognition as sr
import json
import os
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av
import numpy as np
import io
import wave
def frames_to_wav_bytes(frames, sample_rate=48000):
    pcm = []
    for f in frames:
        arr = f.to_ndarray()
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        pcm.append(arr.astype(np.int16))

    if not pcm:
        return None

    audio = np.concatenate(pcm)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())

    return buf.getvalue()
# Detect if app is running on Streamlit Cloud
IS_CLOUD = bool(os.getenv("STREAMLIT_CLOUD"))
from datetime import datetime

st.set_page_config(page_title="VinSol-AI", page_icon="microphone", layout="centered")

DATA_FILE = "users_data.json"

if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, "w") as f:
        json.dump({}, f)

def load_users():
    with open(DATA_FILE, "r") as f:
        return json.load(f)

def save_users(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;900&display=swap');
    .main {background: linear-gradient(135deg, #0a001f 0%, #1a0033 40%, #2d1b69 100%); font-family: 'Inter', sans-serif; padding: 0; margin: 0; min-height: 100vh;}
    .title {font-size: 11rem; font-weight: 900; background: linear-gradient(90deg, #c084fc, #f472b6, #38bdf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-align: center; letter-spacing: -8px; margin: 120px 0 20px 0; line-height: 0.9;}
    .subtitle {font-size: 2.8rem; color: #e0e7ff; text-align: center; font-weight: 300; letter-spacing: 3px; margin-bottom: 100px;}
    .question-card {background: rgba(139,92,246,0.15); backdrop-filter: blur(20px); border: 1px solid rgba(139,92,246,0.35); border-radius: 40px; padding: 80px 60px; font-size: 3rem; line-height: 1.5; color: #f0f9ff; text-align: center; max-width: 1100px; margin: 60px auto; box-shadow: 0 30px 100px rgba(139,92,246,0.3);}
    .answer-box {background: rgba(15,25,45,0.75); border-left: 8px solid #22d3ee; border-radius: 24px; padding: 40px; font-size: 1.8rem; color: #e0f2fe; margin: 50px auto; max-width: 1100px; line-height: 1.8;}
    .feedback-card {background: linear-gradient(90deg, rgba(34,197,94,0.22), rgba(22,163,74,0.1)); border-left: 10px solid #22d3ee; border-radius: 24px; padding: 50px; font-size: 2.1rem; color: #ccfbf1; max-width: 1100px; margin: 70px auto; box-shadow: 0 25px 80px rgba(0,0,0,0.45);}
    .metrics-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 40px; max-width: 1100px; margin: 80px auto;}
    .metric-item {background: rgba(255,255,255,0.08); padding: 45px 20px; border-radius: 32px; text-align: center; border: 1px solid rgba(255,255,255,0.12); box-shadow: 0 20px 60px rgba(0,0,0,0.4);}
    .metric-num {font-size: 6rem; font-weight: 900; background: linear-gradient(90deg, #22d3ee, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
    .metric-name {font-size: 1.7rem; color:#94a3b8; margin-top:15px;}
    .final-score {font-size: 10rem; font-weight: 900; background: linear-gradient(90deg, #22d3ee, #34d399, #10b981); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-align: center; margin: 100px 0;}
    .progress-container {height: 14px; background: rgba(255,255,255,0.12); border-radius: 7px; overflow: hidden; max-width: 900px; margin: 60px auto;}
    .progress-bar {height: 100%; background: linear-gradient(90deg, #8b5cf6, #ec4899); border-radius: 7px;}
    .stButton>button {background: linear-gradient(90deg, #8b5cf6, #ec4899) !important; color: white !important; font-size: 2.1rem !important; font-weight: 700 !important; padding: 26px 110px !important; border-radius: 60px !important; border: none !important; box-shadow: 0 30px 80px rgba(139,92,246,0.7) !important; margin: 50px auto !important; display: block !important;}
    .stButton>button:hover {transform: translateY(-18px) !important; box-shadow: 0 60px 120px rgba(139,92,246,0.9) !important;}
</style>
""", unsafe_allow_html=True)

QUESTIONS = {
    "Software Engineer": [
        "Tell me about yourself and your background in software development.",
        "Describe a challenging technical problem you solved recently.",
        "Explain Object-Oriented Programming principles with examples.",
        "How do you ensure code quality in your projects?"
    ],
    "Data Scientist": [
        "Tell me about a machine learning project you worked on.",
        "How do you handle missing or noisy data?",
        "Explain overfitting and how to prevent it.",
        "What evaluation metrics do you use for classification vs regression?"
    ],
    "Product Manager": [
        "How do you prioritize features in a product roadmap?",
        "Describe a product you successfully launched from idea to market.",
        "How do you work cross-functionally with engineering and design?",
        "What key metrics define success for your product?"
    ],
    "UX Designer": [
        "Walk me through your end-to-end design process.",
        "How do you conduct effective user interviews?",
        "What’s your experience building and maintaining design systems?",
        "How do you handle conflicting feedback from stakeholders?"
    ]
}

@st.cache_resource
def load_models():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    recognizer = sr.Recognizer()
    return model, recognizer
model, recognizer = load_models()

if "stage" not in st.session_state:
    st.session_state.stage = "auth"
if "current_user" not in st.session_state:
    st.session_state.current_user = None

def auth():
    st.markdown("<div class='title'>VinSol-AI</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Real Voice • Real-Time AI Feedback • Real Growth</div>", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Login", "Register"])

    with tab1:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
            if submitted:
                users = load_users()
                if email in users and users[email]["password"] == password:
                    st.session_state.current_user = email
                    saved = users[email].get("interview_data")
                    if saved:
                        for k, v in saved.items():
                            st.session_state[k] = v
                        st.session_state.stage = "results"
                    else:
                        st.session_state.stage = "welcome"
                        for k in ["user","role","questions","current_q","responses","last_answer"]:
                            if k in st.session_state: del st.session_state[k]
                    st.rerun()
                else:
                    st.error("Invalid email or password")

    with tab2:
        with st.form("register_form"):
            name_reg = st.text_input("Full Name")
            email_reg = st.text_input("Email", key="reg_email")
            password_reg = st.text_input("Password", type="password", key="reg_pass")
            submitted_reg = st.form_submit_button("Register")
            if submitted_reg:
                users = load_users()
                if email_reg in users:
                    st.error("Email already registered")
                elif name_reg.strip() and email_reg.strip() and password_reg:
                    users[email_reg] = {
                        "name": name_reg.strip(),
                        "password": password_reg,
                        "interview_data": None,
                        "registered_at": datetime.now().isoformat()
                    }
                    save_users(users)
                    st.success("Registered successfully! Please login.")
                else:
                    st.error("All fields required")

def welcome():
    st.markdown("<div class='title'>VinSol-AI</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Real Voice • Real-Time AI Feedback • Real Growth</div>", unsafe_allow_html=True)
    name = st.text_input("", placeholder="Enter your full name", label_visibility="collapsed", value=load_users().get(st.session_state.current_user, {}).get("name", ""))
    role = st.selectbox("", list(QUESTIONS.keys()), label_visibility="collapsed")
    if st.button("Start Interview"):
        if not name.strip():
            st.error("Please enter your name")
        else:
            st.session_state.update({"user":name.strip(),"role":role,"questions":random.sample(QUESTIONS[role],4),"current_q":0,"responses":[],"last_answer":None,"stage":"interview"})
            st.rerun()

def speak(text):
    js = f'<script>speechSynthesis.speak(new SpeechSynthesisUtterance("{text.replace(chr(34),"\\\"")}"))</script>'
    st.components.v1.html(js, height=0)

def transcribe_audio():
    # Block microphone usage on Streamlit Cloud
    if IS_CLOUD:
        return "[Voice recording is disabled on Streamlit Cloud. Please type your answer.]"

    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
            st.info("Recording... speak now")
            audio = recognizer.listen(source, timeout=3)

        return recognizer.recognize_google(audio)

    except sr.WaitTimeoutError:
        return "[No speech detected]"
    except sr.UnknownValueError:
        return "[Could not understand audio]"
    except Exception:
        return "[Microphone error]"
    
def analyze_answer(question, answer):
    answer = answer.strip().lower()
    if len(answer) < 30:
        return {"relevance":5,"confidence":15,"clarity":20,"score":13,"feedback":"Answer too short — please speak for at least 45 seconds."}

    q_emb = model.encode(question, convert_to_tensor=True)
    a_emb = model.encode(answer, convert_to_tensor=True)
    relevance = max(0, min(100, int(util.cos_sim(q_emb, a_emb)[0][0].item() * 100)))

    words = len(answer.split())
    fillers = len(re.findall(r'\b(um|uh|like|you know|so|well|basically|literally|sort of|kind of|right|okay|actually)\b', answer))
    pauses = answer.count('...') + answer.count('--') + answer.count('——')
    has_example = bool(re.search(r'\b(example|case|project|worked on|built|created|implemented)\b', answer))
    has_star = len(re.findall(r'\b(situation|task|action|result|challenge|goal|achieved|impact)\b', answer)) >= 3
    has_technical_terms = len(re.findall(r'\b(api|algorithm|database|system|architecture|performance|debug|deploy|scale|cache|index|query)\b', answer))

    clarity = 90 - (fillers * 5) - (pauses * 7) - (20 if words < 70 else 0)
    confidence = 55 + (35 if words > 140 else (words - 60) * 0.6) + (20 if has_example else 0) - fillers * 3
    clarity = max(15, min(98, clarity))
    confidence = max(20, min(98, int(confidence)))
    score = int(0.5 * relevance + 0.25 * confidence + 0.25 * clarity)

    feedback_pool = []

    if relevance >= 95: feedback_pool.append(random.choice(["Masterfully on-point — you understood the question perfectly!","Laser-focused relevance — exceptional understanding.","Flawless alignment — textbook perfect!"]))
    elif relevance >= 88: feedback_pool.append(random.choice(["Outstanding relevance — hit every key point.","Extremely well-targeted — superb focus.","Superb understanding shown."]))
    elif relevance >= 80: feedback_pool.append(random.choice(["Strong relevance — clear connection.","Very good alignment.","Solid grasp of the question."]))
    elif relevance >= 65: feedback_pool.append(random.choice(["Decent relevance — mostly on track.","Fair connection — could be tighter.","Some good points, slight drift."]))
    elif relevance >= 45: feedback_pool.append(random.choice(["Partially relevant — some off-topic.","Answer wandered significantly.","Missed the core — needs refocusing."]))
    else: feedback_pool.append(random.choice(["Largely off-topic — refocus on question.","Did not address what was asked.","Completely missed the point."]))

    if has_star: feedback_pool.append("Excellent use of STAR method — very professional!")
    if has_example and words > 120: feedback_pool.append(random.choice(["Rich examples — interviewers love this!","Fantastic storytelling with cases.","Strong real-world examples!"]))
    elif has_example: feedback_pool.append("Good use of examples.")
    elif words >= 180: feedback_pool.append(random.choice(["Incredible depth — went above and beyond!","Extremely thorough — impressive!","Masterclass in depth."]))
    elif words >= 130: feedback_pool.append("Great depth and detail.")
    elif words >= 90: feedback_pool.append("Solid content — add one example.")
    elif words >= 60: feedback_pool.append("Good start — expand with example.")
    else: feedback_pool.append("Too brief — aim for 60–90 seconds.")

    if fillers == 0 and pauses == 0: feedback_pool.append("Perfect fluency — zero fillers!")
    elif fillers <= 1: feedback_pool.append("Exceptional delivery — smooth!")
    elif fillers <= 3: feedback_pool.append(f"Very fluent — only {fillers} filler{'s' if fillers != 1 else ''}.")
    elif fillers <= 7: feedback_pool.append(f"Moderate fillers ({fillers}) — pause instead of 'um'.")
    else: feedback_pool.append(f"Many fillers ({fillers}) — practice confident pauses.")

    if pauses >= 4: feedback_pool.append(f"Too many long pauses ({pauses}) — keep momentum.")
    elif pauses >= 2: feedback_pool.append("A few long pauses — smooth out.")
    else: feedback_pool.append("Great pacing and flow!")

    if confidence >= 90: feedback_pool.append(random.choice(["Owned the room!","Commanding presence!","Radiated confidence!"]))
    elif confidence >= 75: feedback_pool.append("Strong, confident tone.")
    elif confidence >= 60: feedback_pool.append("Good confidence — keep building.")
    else: feedback_pool.append("Project more confidence — you know your stuff!")

    if has_technical_terms >= 5: feedback_pool.append("Excellent technical vocabulary!")
    if score >= 92: feedback_pool.append(random.choice(["Hire immediately!","Top 1% material.","Star hire."]))
    elif score >= 85: feedback_pool.append(random.choice(["Exceptional candidate!","Final round material.","Highly impressive."]))
    elif score >= 75: feedback_pool.append("Strong performer.")
    elif score >= 60: feedback_pool.append("Good effort — polish needed.")
    else: feedback_pool.append("Room for improvement — great potential!")

    random.shuffle(feedback_pool)
    final_feedback = " • ".join(feedback_pool[:6])

    return {"relevance":relevance,"confidence":confidence,"clarity":clarity,"score":score,"feedback":final_feedback}

def interview():
    st.markdown(f"<div style='text-align:center;font-size:3.8rem;color:#e0e7ff;margin:60px 0;'>Welcome, {st.session_state.user}</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='text-align:center;font-size:5.5rem;font-weight:900;background:linear-gradient(90deg,#8b5cf6,#ec4899);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:60px;'>{st.session_state.role} Interview</div>", unsafe_allow_html=True)

    progress = st.session_state.current_q / 4
    st.markdown(f"<div class='progress-container'><div class='progress-bar' style='width:{progress*100}%'></div></div>", unsafe_allow_html=True)
    st.markdown(f"<div style='text-align:center;color:#94a3b8;font-size:1.9rem;margin:40px;'>Question {st.session_state.current_q+1} / 4</div>", unsafe_allow_html=True)

    q = st.session_state.questions[st.session_state.current_q]
    st.markdown(f"<div class='question-card'>{q}</div>", unsafe_allow_html=True)
    speak(q)

    if IS_CLOUD:
        st.info("Voice recording is disabled on Streamlit Cloud. Please type your answer below.")
    else:
        st.markdown("### 🎙️ Record your answer")
ctx = webrtc_streamer(
    key=f"webrtc_{st.session_state.current_q}",
    mode=WebRtcMode.SENDONLY,
    audio_receiver_size=256,
    media_stream_constraints={"audio": True, "video": False},
)

if "audio_frames" not in st.session_state:
    st.session_state.audio_frames = []

if ctx.audio_receiver:
    try:
        frames = ctx.audio_receiver.get_frames(timeout=1)
        st.session_state.audio_frames.extend(frames)
    except Exception:
        pass

if st.button("Stop & Transcribe", key="stop_transcribe"):
    wav_bytes = frames_to_wav_bytes(st.session_state.audio_frames, sample_rate=48000)
    st.session_state.audio_frames = []

    if wav_bytes is None:
        st.session_state.last_answer = "[No speech detected]"
    else:
        r = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio_data = r.record(source)
        try:
            st.session_state.last_answer = r.recognize_google(audio_data)
        except sr.UnknownValueError:
            st.session_state.last_answer = "[Could not understand audio]"
        except Exception:
            st.session_state.last_answer = "[Speech error]"

    st.rerun()

    if st.session_state.last_answer and st.session_state.last_answer not in ["[No speech detected]", "[Could not understand audio]", "[Speech error]"]:
        st.markdown(f"<div class='answer-box'><strong>Your Answer:</strong><br><br>{st.session_state.last_answer}</div>", unsafe_allow_html=True)

        if not any(r.get("answer","").lower() == st.session_state.last_answer.lower() for r in st.session_state.responses):
            result = analyze_answer(q, st.session_state.last_answer)
            st.session_state.responses.append({**result, "question": q, "answer": st.session_state.last_answer})
            st.markdown(f"<div class='feedback-card'>{result['feedback']}</div>", unsafe_allow_html=True)

            st.markdown("<div class='metrics-grid'>", unsafe_allow_html=True)
            for label, key in [("Relevance","relevance"), ("Confidence","confidence"), ("Clarity","clarity"), ("Overall Score","score")]:
                val = result[key]
                st.markdown(f"""
                <div class='metric-item'>
                    <div class='metric-num'>{val}{'%' if key!='score' else ''}</div>
                    <div class='metric-name'>{label}</div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        if st.session_state.current_q < 3:
            if st.button("Next Question", key="next"):
                st.session_state.current_q += 1
                st.session_state.last_answer = None
                st.rerun()
        else:
            if st.button("Submit Interview", key="submit"):
                interview_data = {
                    k: st.session_state[k]
                    for k in ["user", "role", "questions", "responses", "current_q"]
                }
                users = load_users()
                users[st.session_state.current_user]["interview_data"] = interview_data
                save_users(users)
                st.session_state.stage = "results"
                st.rerun()


def results():
    st.markdown("<div class='title'>Interview Completed</div>", unsafe_allow_html=True)
    avg = round(sum(r["score"] for r in st.session_state.responses) / len(st.session_state.responses))
    st.markdown(f"<div class='final-score'>{avg}/100</div>", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["3D Performance Sphere", "Classic Radar Chart"])

    with tab1:
        relevance = [r["relevance"] for r in st.session_state.responses]
        confidence = [r["confidence"] for r in st.session_state.responses]
        clarity = [r["clarity"] for r in st.session_state.responses]
        score = [r["score"] for r in st.session_state.responses]

        fig = go.Figure(data=[
            go.Scatter3d(x=relevance, y=confidence, z=clarity, mode='lines+markers',
                          line=dict(color='#8b5cf6', width=8),
                          marker=dict(size=10, color=score, colorscale='Viridis', showscale=True)),
            go.Scatter3d(x=relevance, y=confidence, z=clarity, mode='markers',
                          marker=dict(size=15, color=score, colorscale='Plasma', opacity=0.9))
        ])

        fig.update_layout(
            scene=dict(
                xaxis=dict(title="Relevance", range=[0,100], backgroundcolor="rgb(10,0,31)", gridcolor="rgba(139,92,246,0.2)"),
                yaxis=dict(title="Confidence", range=[0,100], backgroundcolor="rgb(10,0,31)", gridcolor="rgba(139,92,246,0.2)"),
                zaxis=dict(title="Clarity", range=[0,100], backgroundcolor="rgb(10,0,31)", gridcolor="rgba(139,92,246,0.2)"),
                bgcolor="rgb(10,0,31)",
                camera=dict(eye=dict(x=1.6, y=1.6, z=1.4))
            ),
            height=700,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    with tab2:
        categories = ['Relevance','Confidence','Clarity','Score']
        values = [
            st.session_state.responses[0]["relevance"],
            st.session_state.responses[0]["confidence"],
            st.session_state.responses[0]["clarity"],
            st.session_state.responses[0]["score"],
            st.session_state.responses[0]["relevance"]
        ]
        for i in range(1, len(st.session_state.responses)):
            values += [
                st.session_state.responses[i]["relevance"],
                st.session_state.responses[i]["confidence"],
                st.session_state.responses[i]["clarity"],
                st.session_state.responses[i]["score"],
                st.session_state.responses[i]["relevance"]
            ]

        fig2 = go.Figure()

        for i, r in enumerate(st.session_state.responses):
            vals = [r["relevance"], r["confidence"], r["clarity"], r["score"], r["relevance"]]
            fig2.add_trace(go.Scatterpolar(
                r=vals,
                theta=categories + [categories[0]],
                fill='toself',
                name=f'Q{i+1}',
                line_color=['#8b5cf6', '#ec4899', '#22d3ee', '#a78bfa'][i],
                fillcolor=['rgba(139,92,246,0.3)', 'rgba(236,72,153,0.3)', 'rgba(34,211,238,0.3)', 'rgba(167,139,250,0.3)'][i]
            ))

        fig2.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0,100]),
                bgcolor="rgba(10,0,31,0.9)"
            ),
            showlegend=True,
            height=600,
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Performance Summary")
    for i, r in enumerate(st.session_state.responses):
        st.markdown(f"**Q{i+1}** • **{r['score']}/100**")
        st.caption(r['feedback'])

    if st.button("New Session"):
        users = load_users()
        users[st.session_state.current_user]["interview_data"] = None
        save_users(users)
        for k in ["user","role","questions","current_q","responses","last_answer","stage"]:
            if k in st.session_state: del st.session_state[k]
        st.session_state.stage = "welcome"
        st.rerun()

    if st.button("Logout"):
        st.session_state.current_user = None
        for k in list(st.session_state.keys()):
            if k not in ["current_user"]:
                del st.session_state[k]
        st.session_state.stage = "auth"
        st.rerun()

if st.session_state.stage == "auth":
    auth()
elif st.session_state.stage == "welcome":
    welcome()
elif st.session_state.stage == "interview":
    interview()
elif st.session_state.stage == "results":
    results()