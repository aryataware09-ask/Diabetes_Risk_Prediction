import os
import glob
import pickle
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Automatically locate the .pkl model file in the current directory
def load_ml_model():
    pkl_files = glob.glob("*.pkl")
    if not pkl_files:
        raise FileNotFoundError("No .pkl file found in the current directory. Place your model .pkl file next to app.py.")
    model_path = pkl_files[0]
    try:
        return joblib.load(model_path), model_path
    except Exception:
        with open(model_path, "rb") as f:
            return pickle.load(f), model_path

model, model_filename = load_ml_model()

# Exact 17 features extracted from your SVC model
FEATURE_NAMES = [
    "age",
    "gender",
    "city",
    "bmi",
    "family_history_diabetes",
    "physical_activity_level",
    "diet_type",
    "smoking_status",
    "alcohol_consumption",
    "hours_sleep_per_night",
    "stress_level",
    "fasting_blood_sugar",
    "hba1c_level",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "waist_circumference_cm",
    "income_bracket"
]

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MedPulse AI | Clinical Diabetes & Metabolic Diagnostics</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
    <style>
        :root {
            --primary: #0284c7;
            --primary-dark: #0369a1;
            --secondary: #0d9488;
            --accent: #6366f1;
            --bg-gradient: linear-gradient(135deg, #e0f2fe 0%, #f0fdfa 50%, #eef2ff 100%);
            --card-bg: rgba(255, 255, 255, 0.95);
            --text-main: #0f172a;
            --text-muted: #475569;
            --border: #cbd5e1;
            --shadow-lg: 0 20px 25px -5px rgba(15, 23, 42, 0.08), 0 8px 10px -6px rgba(15, 23, 42, 0.05);
            --shadow-glow: 0 10px 30px -5px rgba(2, 132, 199, 0.25);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        body {
            background: var(--bg-gradient);
            color: var(--text-main);
            min-height: 100vh;
            padding-bottom: 50px;
        }

        /* Hospital Top Banner */
        .hero-header {
            background: linear-gradient(120deg, rgba(15, 23, 42, 0.88), rgba(2, 132, 199, 0.85)),
                        url('https://images.unsplash.com/photo-1519494026892-80bbd2d6fd0d?auto=format&fit=crop&w=1600&q=80') center/cover no-repeat;
            color: white;
            padding: 36px 24px 70px;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.15);
        }

        .hero-inner {
            max-width: 1280px;
            margin: 0 auto;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 20px;
        }

        .brand-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(255, 255, 255, 0.16);
            backdrop-filter: blur(8px);
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.5px;
            margin-bottom: 12px;
            border: 1px solid rgba(255,255,255,0.25);
        }

        .hero-title h1 {
            font-size: 2.1rem;
            font-weight: 800;
            letter-spacing: -0.5px;
            margin-bottom: 6px;
        }

        .hero-title p {
            color: #e0f2fe;
            font-size: 0.98rem;
            max-width: 620px;
        }

        .hospital-card-mini {
            display: flex;
            align-items: center;
            gap: 14px;
            background: rgba(255, 255, 255, 0.12);
            backdrop-filter: blur(10px);
            padding: 12px 18px;
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.2);
        }

        .hospital-card-mini img {
            width: 56px;
            height: 56px;
            border-radius: 12px;
            object-fit: cover;
            border: 2px solid #38bdf8;
        }

        /* Main Container */
        .container {
            max-width: 1280px;
            margin: -42px auto 0;
            padding: 0 20px;
        }

        .grid-layout {
            display: grid;
            grid-template-columns: 1.35fr 1fr;
            gap: 26px;
            align-items: start;
        }

        @media (max-width: 992px) {
            .grid-layout {
                grid-template-columns: 1fr;
            }
        }

        .card {
            background: var(--card-bg);
            border-radius: 22px;
            padding: 28px;
            box-shadow: var(--shadow-lg);
            border: 1px solid rgba(255, 255, 255, 0.8);
        }

        .section-heading {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--primary-dark);
            margin: 22px 0 14px;
            padding-bottom: 8px;
            border-bottom: 2px solid #e0f2fe;
        }

        .section-heading:first-of-type {
            margin-top: 0;
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
        }

        @media (max-width: 680px) {
            .form-grid {
                grid-template-columns: 1fr 1fr;
            }
        }

        .form-group {
            display: flex;
            flex-direction: column;
        }

        .form-group label {
            font-size: 0.8rem;
            font-weight: 700;
            color: var(--text-muted);
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .form-group input, .form-group select {
            padding: 10px 12px;
            border-radius: 11px;
            border: 1.5px solid var(--border);
            background: #f8fafc;
            font-size: 0.92rem;
            font-weight: 600;
            color: var(--text-main);
            transition: all 0.2s ease;
        }

        .form-group input:focus, .form-group select:focus {
            outline: none;
            border-color: var(--primary);
            background: #ffffff;
            box-shadow: 0 0 0 4px rgba(2, 132, 199, 0.14);
        }

        .btn-submit {
            margin-top: 26px;
            width: 100%;
            padding: 15px;
            border: none;
            border-radius: 14px;
            background: linear-gradient(135deg, #0284c7, #0d9488);
            color: white;
            font-size: 1.05rem;
            font-weight: 700;
            cursor: pointer;
            box-shadow: var(--shadow-glow);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
        }

        .btn-submit:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 32px -5px rgba(13, 148, 136, 0.4);
        }

        /* Dashboard Right Panel */
        .dashboard-banner {
            position: relative;
            border-radius: 16px;
            overflow: hidden;
            height: 155px;
            margin-bottom: 20px;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.12);
        }

        .dashboard-banner img {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }

        .dashboard-banner-overlay {
            position: absolute;
            inset: 0;
            background: linear-gradient(to top, rgba(15, 23, 42, 0.85), rgba(15, 23, 42, 0.15));
            display: flex;
            flex-direction: column;
            justify-content: flex-end;
            padding: 18px;
            color: white;
        }

        .status-box {
            border-radius: 18px;
            padding: 22px;
            color: white;
            margin-bottom: 20px;
            box-shadow: 0 12px 24px -6px rgba(0, 0, 0, 0.18);
            animation: fadeIn 0.45s ease-out;
        }

        .status-0 { background: linear-gradient(135deg, #059669, #10b981); }
        .status-1 { background: linear-gradient(135deg, #d97706, #f59e0b); }
        .status-2 { background: linear-gradient(135deg, #dc2626, #e11d48); }
        .status-idle { background: linear-gradient(135deg, #1e293b, #334155); }

        .status-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }

        .status-pill {
            background: rgba(255,255,255,0.22);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
        }

        .status-title {
            font-size: 1.55rem;
            font-weight: 800;
            margin-bottom: 6px;
        }

        /* Vitals KPI Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            margin-bottom: 20px;
        }

        .kpi-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 14px;
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .kpi-icon {
            width: 42px;
            height: 42px;
            border-radius: 11px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.15rem;
            color: white;
        }

        .kpi-info span {
            display: block;
            font-size: 0.75rem;
            color: var(--text-muted);
            font-weight: 600;
        }

        .kpi-info strong {
            font-size: 1.08rem;
            color: var(--text-main);
            font-weight: 800;
        }

        /* Progress Bars for Risk Confidence */
        .prob-card {
            background: #f8fafc;
            border-radius: 16px;
            padding: 18px;
            border: 1px solid #e2e8f0;
            margin-bottom: 20px;
        }

        .prob-row {
            margin-bottom: 12px;
        }

        .prob-row:last-child {
            margin-bottom: 0;
        }

        .prob-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.83rem;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .bar-track {
            width: 100%;
            height: 10px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
        }

        .bar-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.6s ease;
        }

        /* Hospital Care Gallery */
        .care-gallery {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
        }

        .care-item {
            border-radius: 12px;
            overflow: hidden;
            background: #f1f5f9;
            border: 1px solid #e2e8f0;
        }

        .care-item img {
            width: 100%;
            height: 75px;
            object-fit: cover;
            display: block;
        }

        .care-item p {
            padding: 7px;
            font-size: 0.73rem;
            font-weight: 700;
            text-align: center;
            color: var(--text-main);
        }

        .error-banner {
            background: #fef2f2;
            border-left: 5px solid #dc2626;
            color: #991b1b;
            padding: 14px;
            border-radius: 10px;
            margin-bottom: 18px;
            font-size: 0.9rem;
            font-weight: 600;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>

<header class="hero-header">
    <div class="hero-inner">
        <div class="hero-title">
            <div class="brand-badge">
                <i class="fa-solid fa-hospital"></i> ST. JUDE METABOLIC & ENDOCRINE CENTER
            </div>
            <h1>Clinical Diabetes Risk Analytics</h1>
            <p>AI-assisted patient biomarker evaluation powered by Support Vector Classification ({{ model_name }}).</p>
        </div>
        <div class="hospital-card-mini">
            <img src="https://images.unsplash.com/photo-1579684385127-1ef15d508118?auto=format&fit=crop&w=300&q=80" alt="Hospital Diagnostics">
            <div>
                <div style="font-weight: 800; font-size: 0.95rem;">Endocrinology Lab</div>
                <div style="font-size: 0.8rem; color: #bae6fd;">17-Biomarker Diagnostic Panel</div>
            </div>
        </div>
    </div>
</header>

<div class="container">
    <div class="grid-layout">
        <!-- Left Column: Patient Intake Form -->
        <div class="card">
            {% if error %}
            <div class="error-banner">
                <i class="fa-solid fa-circle-exclamation"></i> {{ error }}
            </div>
            {% endif %}

            <form method="POST" action="/">
                <div class="section-heading">
                    <i class="fa-solid fa-user-doctor"></i> 1. Patient Demographics & Background
                </div>
                <div class="form-grid">
                    <div class="form-group">
                        <label><i class="fa-solid fa-calendar"></i> Age (Years)</label>
                        <input type="number" step="1" min="1" max="120" name="age" value="{{ form_data.age }}" required>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-venus-mars"></i> Gender</label>
                        <select name="gender">
                            <option value="0" {% if form_data.gender == '0' %}selected{% endif %}>Female (0)</option>
                            <option value="1" {% if form_data.gender == '1' %}selected{% endif %}>Male (1)</option>
                            <option value="2" {% if form_data.gender == '2' %}selected{% endif %}>Other (2)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-city"></i> City Code</label>
                        <input type="number" step="1" min="0" max="50" name="city" value="{{ form_data.city }}" required>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-dna"></i> Family History</label>
                        <select name="family_history_diabetes">
                            <option value="0" {% if form_data.family_history_diabetes == '0' %}selected{% endif %}>No History (0)</option>
                            <option value="1" {% if form_data.family_history_diabetes == '1' %}selected{% endif %}>Positive History (1)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-wallet"></i> Income Bracket</label>
                        <select name="income_bracket">
                            <option value="0" {% if form_data.income_bracket == '0' %}selected{% endif %}>Low (0)</option>
                            <option value="1" {% if form_data.income_bracket == '1' %}selected{% endif %}>Middle (1)</option>
                            <option value="2" {% if form_data.income_bracket == '2' %}selected{% endif %}>High (2)</option>
                        </select>
                    </div>
                </div>

                <div class="section-heading">
                    <i class="fa-solid fa-vial-circle-check"></i> 2. Clinical Vitals & Lab Biomarkers
                </div>
                <div class="form-grid">
                    <div class="form-group">
                        <label><i class="fa-solid fa-droplet"></i> Fasting Blood Sugar</label>
                        <input type="number" step="0.1" min="40" max="500" name="fasting_blood_sugar" value="{{ form_data.fasting_blood_sugar }}" required>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-microscope"></i> HbA1c Level (%)</label>
                        <input type="number" step="0.1" min="3.0" max="20.0" name="hba1c_level" value="{{ form_data.hba1c_level }}" required>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-weight-scale"></i> BMI (kg/m²)</label>
                        <input type="number" step="0.1" min="10" max="70" name="bmi" value="{{ form_data.bmi }}" required>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-heart-pulse"></i> Systolic BP (mmHg)</label>
                        <input type="number" step="1" min="60" max="260" name="blood_pressure_systolic" value="{{ form_data.blood_pressure_systolic }}" required>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-wave-square"></i> Diastolic BP (mmHg)</label>
                        <input type="number" step="1" min="40" max="160" name="blood_pressure_diastolic" value="{{ form_data.blood_pressure_diastolic }}" required>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-ruler-horizontal"></i> Waist (cm)</label>
                        <input type="number" step="0.1" min="40" max="200" name="waist_circumference_cm" value="{{ form_data.waist_circumference_cm }}" required>
                    </div>
                </div>

                <div class="section-heading">
                    <i class="fa-solid fa-person-running"></i> 3. Lifestyle & Behavioral Metrics
                </div>
                <div class="form-grid">
                    <div class="form-group">
                        <label><i class="fa-solid fa-dumbbell"></i> Physical Activity</label>
                        <select name="physical_activity_level">
                            <option value="0" {% if form_data.physical_activity_level == '0' %}selected{% endif %}>Sedentary / Low (0)</option>
                            <option value="1" {% if form_data.physical_activity_level == '1' %}selected{% endif %}>Moderate (1)</option>
                            <option value="2" {% if form_data.physical_activity_level == '2' %}selected{% endif %}>Active / High (2)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-apple-whole"></i> Diet Type</label>
                        <select name="diet_type">
                            <option value="0" {% if form_data.diet_type == '0' %}selected{% endif %}>Balanced / Healthy (0)</option>
                            <option value="1" {% if form_data.diet_type == '1' %}selected{% endif %}>Mixed / Standard (1)</option>
                            <option value="2" {% if form_data.diet_type == '2' %}selected{% endif %}>High Carb / Processed (2)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-smoking"></i> Smoking Status</label>
                        <select name="smoking_status">
                            <option value="0" {% if form_data.smoking_status == '0' %}selected{% endif %}>Non-Smoker (0)</option>
                            <option value="1" {% if form_data.smoking_status == '1' %}selected{% endif %}>Former Smoker (1)</option>
                            <option value="2" {% if form_data.smoking_status == '2' %}selected{% endif %}>Current Smoker (2)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-wine-glass"></i> Alcohol Intake</label>
                        <select name="alcohol_consumption">
                            <option value="0" {% if form_data.alcohol_consumption == '0' %}selected{% endif %}>None (0)</option>
                            <option value="1" {% if form_data.alcohol_consumption == '1' %}selected{% endif %}>Occasional (1)</option>
                            <option value="2" {% if form_data.alcohol_consumption == '2' %}selected{% endif %}>Frequent (2)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-bed"></i> Sleep (Hours/Night)</label>
                        <input type="number" step="0.5" min="1" max="16" name="hours_sleep_per_night" value="{{ form_data.hours_sleep_per_night }}" required>
                    </div>
                    <div class="form-group">
                        <label><i class="fa-solid fa-brain"></i> Stress Level</label>
                        <select name="stress_level">
                            <option value="0" {% if form_data.stress_level == '0' %}selected{% endif %}>Low (0)</option>
                            <option value="1" {% if form_data.stress_level == '1' %}selected{% endif %}>Moderate (1)</option>
                            <option value="2" {% if form_data.stress_level == '2' %}selected{% endif %}>High (2)</option>
                        </select>
                    </div>
                </div>

                <button type="submit" class="btn-submit">
                    <i class="fa-solid fa-stethoscope"></i> Generate Clinical Diagnostic Report
                </button>
            </form>
        </div>

        <!-- Right Column: Creative Hospital Dashboard -->
        <div class="card">
            <div class="dashboard-banner">
                <img src="https://images.unsplash.com/photo-1538108149393-fbbd81895907?auto=format&fit=crop&w=900&q=80" alt="Hospital Ward">
                <div class="dashboard-banner-overlay">
                    <div style="font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; color: #38bdf8;">
                        Diagnostic Telemetry Dashboard
                    </div>
                    <div style="font-size: 1.15rem; font-weight: 800;">
                        Patient Metabolic Profile Overview
                    </div>
                </div>
            </div>

            {% if result %}
                <div class="status-box status-{{ result.pred_class }}">
                    <div class="status-header">
                        <span class="status-pill"><i class="fa-solid fa-shield-heart"></i> CLASS {{ result.pred_class }} DIAGNOSIS</span>
                        <span style="font-size: 0.85rem; font-weight: 700;">Confidence: {{ result.top_score }}%</span>
                    </div>
                    <div class="status-title">{{ result.label }}</div>
                    <p style="font-size: 0.88rem; opacity: 0.95; line-height: 1.45;">{{ result.advice }}</p>
                </div>

                <!-- Vital KPIs -->
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-icon" style="background: #0284c7;"><i class="fa-solid fa-droplet"></i></div>
                        <div class="kpi-info">
                            <span>Fasting Glucose</span>
                            <strong>{{ form_data.fasting_blood_sugar }} mg/dL</strong>
                        </div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-icon" style="background: #0d9488;"><i class="fa-solid fa-vial"></i></div>
                        <div class="kpi-info">
                            <span>HbA1c Glycated</span>
                            <strong>{{ form_data.hba1c_level }} %</strong>
                        </div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-icon" style="background: #6366f1;"><i class="fa-solid fa-heart-pulse"></i></div>
                        <div class="kpi-info">
                            <span>Blood Pressure</span>
                            <strong>{{ form_data.blood_pressure_systolic }}/{{ form_data.blood_pressure_diastolic }}</strong>
                        </div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-icon" style="background: #f59e0b;"><i class="fa-solid fa-weight-scale"></i></div>
                        <div class="kpi-info">
                            <span>Body Mass Index</span>
                            <strong>{{ form_data.bmi }} kg/m²</strong>
                        </div>
                    </div>
                </div>

                <!-- Class Distribution Breakdown -->
                <div class="prob-card">
                    <div style="font-weight: 800; font-size: 0.9rem; margin-bottom: 12px; color: var(--text-main);">
                        <i class="fa-solid fa-chart-simple" style="color: var(--primary);"></i> Multi-Class Risk Score Breakdown
                    </div>
                    {% for item in result.scores %}
                    <div class="prob-row">
                        <div class="prob-label">
                            <span>{{ item.name }}</span>
                            <span>{{ item.pct }}%</span>
                        </div>
                        <div class="bar-track">
                            <div class="bar-fill" style="width: {{ item.pct }}%; background: {{ item.color }};"></div>
                        </div>
                    </div>
                    {% endfor %}
                </div>
            {% else %}
                <div class="status-box status-idle">
                    <div class="status-header">
                        <span class="status-pill"><i class="fa-solid fa-clock"></i> AWAITING VITALS</span>
                    </div>
                    <div class="status-title">Ready for Patient Screening</div>
                    <p style="font-size: 0.88rem; color: #cbd5e1; line-height: 1.45;">
                        Enter the patient's clinical biomarkers and lifestyle metrics on the left panel to run real-time SVC diagnostic classification.
                    </p>
                </div>
            {% endif %}

            <!-- Hospital Care Units Visual Strip -->
            <div style="font-weight: 800; font-size: 0.85rem; margin-bottom: 10px; color: var(--text-muted);">
                RECOMMENDED CLINICAL CARE DEPARTMENTS
            </div>
            <div class="care-gallery">
                <div class="care-item">
                    <img src="https://images.unsplash.com/photo-1581594693702-fbdc51b2763b?auto=format&fit=crop&w=400&q=80" alt="Pathology Lab">
                    <p>Glycemic Lab</p>
                </div>
                <div class="care-item">
                    <img src="https://images.unsplash.com/photo-1505751172876-fa1923c5c528?auto=format&fit=crop&w=400&q=80" alt="Cardiology">
                    <p>Cardio-Vascular</p>
                </div>
                <div class="care-item">
                    <img src="https://images.unsplash.com/photo-1490645935967-10de6ba17061?auto=format&fit=crop&w=400&q=80" alt="Clinical Nutrition">
                    <p>Clinical Nutrition</p>
                </div>
            </div>
        </div>
    </div>
</div>

</body>
</html>
"""

CLASS_METADATA = {
    0: {
        "label": "Low Risk / Normal Glycemic Profile",
        "advice": "Biomarkers are within stable clinical thresholds. Maintain regular annual checkups, balanced nutrition, and active physical routines."
    },
    1: {
        "label": "Moderate Risk / Prediabetic Alert",
        "advice": "Elevated metabolic indicators detected. Recommend preventive lifestyle intervention, dietary glycemic control, and follow-up HbA1c testing."
    },
    2: {
        "label": "High Risk / Diabetic Clinical Profile",
        "advice": "Significant glycemic and metabolic risk markers identified. Immediate consultation with an Endocrinologist and comprehensive lab panel advised."
    }
}

DEFAULT_FORM_DATA = {
    "age": "45",
    "gender": "1",
    "city": "1",
    "bmi": "26.4",
    "family_history_diabetes": "0",
    "physical_activity_level": "1",
    "diet_type": "1",
    "smoking_status": "0",
    "alcohol_consumption": "0",
    "hours_sleep_per_night": "7.0",
    "stress_level": "1",
    "fasting_blood_sugar": "104.0",
    "hba1c_level": "5.8",
    "blood_pressure_systolic": "124",
    "blood_pressure_diastolic": "82",
    "waist_circumference_cm": "88.0",
    "income_bracket": "1"
}

@app.route("/", methods=["GET", "POST"])
def index():
    form_data = DEFAULT_FORM_DATA.copy()
    result = None
    error = None

    if request.method == "POST":
        try:
            row_values = []
            for feat in FEATURE_NAMES:
                raw_val = request.form.get(feat, DEFAULT_FORM_DATA[feat])
                form_data[feat] = raw_val
                row_values.append(float(raw_val))

            # Build DataFrame with exact column names to avoid sklearn feature_names_in_ warnings
            input_df = pd.DataFrame([row_values], columns=FEATURE_NAMES)

            pred = int(model.predict(input_df)[0])

            # Compute class confidence scores safely for SVC (handles probability=False)
            if hasattr(model, "predict_proba") and getattr(model, "probability", False):
                probs = model.predict_proba(input_df)[0]
            else:
                dec = model.decision_function(input_df)[0]
                dec = np.atleast_1d(dec)
                if len(dec) == 1:
                    p1 = 1 / (1 + np.exp(-dec[0]))
                    probs = np.array([1 - p1, p1])
                else:
                    exp_scores = np.exp(dec - np.max(dec))
                    probs = exp_scores / np.sum(exp_scores)

            classes = list(getattr(model, "classes_", [0, 1, 2]))
            colors = ["#10b981", "#f59e0b", "#e11d48"]
            names = ["Normal / Low Risk (0)", "Prediabetic / Moderate (1)", "Diabetic / High Risk (2)"]

            score_breakdown = []
            for idx, cls_val in enumerate(classes):
                pct = round(float(probs[idx]) * 100, 1) if idx < len(probs) else 0.0
                score_breakdown.append({
                    "name": names[idx] if idx < len(names) else f"Class {cls_val}",
                    "pct": pct,
                    "color": colors[idx % len(colors)]
                })

            pred_idx = classes.index(pred) if pred in classes else 0
            meta = CLASS_METADATA.get(pred, {
                "label": f"Diagnostic Category {pred}",
                "advice": "Review patient biomarkers with attending physician."
            })

            result = {
                "pred_class": pred,
                "label": meta["label"],
                "advice": meta["advice"],
                "top_score": score_breakdown[pred_idx]["pct"],
                "scores": score_breakdown
            }

        except Exception as e:
            error = f"Prediction Error: {str(e)}"

    return render_template_string(
        HTML_TEMPLATE,
        form_data=form_data,
        result=result,
        error=error,
        model_name=model_filename
    )

if __name__ == "__main__":
    app.run(debug=True)
