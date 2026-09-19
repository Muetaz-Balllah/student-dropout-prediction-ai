# Capstone Project Action Plan — Team Maven

_Generated from `SIC_AI_Capstone Project_Action Plan 1st edited_reviewed.docx` (instructor's reviewed version)._

## 1. Project Overview

| Field | Value |
| --- | --- |
| Course | AI Course |
| Team Name | Maven |
| Team Leader / Members | Abdulqadir Aldhalia / Mohammed Hamzah, Mohammed Elkharraz, Ibraheem Darbouk, Muetaz Qambar, Mohammed Abuain |
| Project Title | Early Student Dropout Prediction |

## 2. Goal

- Develop a machine learning classification model to identify students at risk of academic dropout or failure at an early stage.
- Integrate Explainable AI (SHAP) to extract key risk factors for individual students.
- Utilize Generative AI (LLMs) to automatically convert risk factors into actionable, personalized academic guidance reports and recommendations.
- Deploy an end-to-end prototype using a FastAPI backend and a responsive Web/Flutter frontend.

## 3. Abstract

Academic dropout and student failure present critical challenges for educational
institutions. This project introduces an integrated AI solution that predicts
student dropout risks using machine learning algorithms on historical academic
and socio-economic tabular data. Beyond simple risk probability, the system
employs SHAP to pinpoint specific negative factors contributing to a student's
risk level. These factors are then passed to a Large Language Model (LLM) to
generate natural language diagnostic reports and targeted intervention plans
for academic advisors. The final system connects a FastAPI backend with a
modern web frontend for seamless user interaction.

## 4. Method

1. **Data Preprocessing & EDA** — Clean the dataset with Pandas and NumPy: handle missing values, encode categorical variables, feature scaling.
2. **Predictive Modeling** — Train and evaluate tabular classifiers: Scikit-Learn Random Forest, XGBoost, and an optional Deep Neural Network (TensorFlow/Keras) to reach optimal accuracy.
3. **Model Interpretability (XAI)** — Apply SHAP `TreeExplainer` for local feature importance; identify top root causes driving risk scores.
4. **Generative Recommendations** — Prompt-engineering pipeline feeding risk scores + SHAP factors into an LLM (OpenAI / Groq API or local Ollama) to output personalized diagnostic summaries and actionable recommendations.
5. **API & Interface Integration** — RESTful FastAPI endpoints for inference and LLM generation, served to a Flutter / Web frontend.

## 5. Data

- **Source:** Publicly available Academic Dropout dataset (`students_dropout_academic_success.csv`).
- **Attributes:** 37 features covering demographic, socio-economic, enrollment, and academic performance data across 1st and 2nd semesters.
- **Splits:**
  - 80% training + cross-validation.
  - 20% testing for model evaluation (Accuracy, F1-Score, Confusion Matrix) and SHAP explanation testing.

## 6. Expected Outcome

- Fully functional end-to-end prototype predicting student dropout risk.
- Automated generation of natural-language advisory reports explaining why a student is at risk and what steps to take.
- Benefits: early intervention, reduced dropout rates, optimized academic support resources, improved student retention.

## 7. Roles

| Member | Title | Main Areas |
| --- | --- | --- |
| Abdulqadir Aldhalia | Team Lead & System Architect | Architecture, Data Cleaning, EDA, Feature Engineering, Model Training; Assist on SHAP, FastAPI, LLM, Frontend, Testing, Docs |
| Mohammed Elkharraz | ML/Data Science Engineer | Data Cleaning, EDA, Feature Engineering, Model Training, Model Evaluation, SHAP |
| Mohammed Hamzah | Backend Developer | FastAPI, API Endpoints (`POST /predict`, `POST /report`, health check), ML Integration, Data Validation |
| Ibraheem Darbouk | Frontend Developer | Frontend, Data Input Form, Results Display, UI/UX (RTL Arabic support) |
| Muetaz Qambar | LLM Integration Specialist | LLM Integration, Prompt Engineering, Response Parsing, Fallback Logic |
| Mohammed Abuain | Integration & QA Engineer | Testing, Integration, Bug Tracking, Documentation, Presentation |

## 8. Schedule

| Week | Focus |
| --- | --- |
| Week 1 | Data & ML Modeling — cleaning, feature engineering, Random Forest/XGBoost, evaluation, SHAP extraction |
| Week 2 | Backend & LLM Integration — FastAPI endpoints, prompt templates, Groq/OpenAI integration, frontend layout init |
| Week 3 | Integration, Testing & Demo Prep — full frontend↔backend integration, UI/UX polish, edge-case testing, docs, presentation |

## 9. Instructor Review — REQUIRED ACTIONS

> **Data:** Define the prediction point (before or after which semester) and remove features unavailable at that point. Use stratified held-out data and handle the at-risk class imbalance.
>
> **Models:** Compare against a simple baseline and select the decision threshold using recall, precision, AUPRC, and calibrated probability — **not accuracy alone**.
>
> **Safety:** Treat outputs as advisor decision support, protect student data, and set human review and escalation for high-risk or uncertain predictions.
>
> **GenAI option:** Constrain LLM reports to structured SHAP factors and approved support actions; forbid causal or diagnostic claims, and test hallucination, bias, and Arabic quality with advisors.

These points are tracked as decisions in [architecture.md](architecture.md) and checklist items in the issue tracker before the Week 1 review.