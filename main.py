# AI-Powered Task Management System (FINAL ADVANCED VERSION WITH DELETE FEATURES)
# Run: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AI Task Manager", layout="wide")

# =============================
# INIT STATE
# =============================

def init_state():
    if 'departments' not in st.session_state:
        st.session_state.departments = ['IT', 'HR', 'Finance', 'Marketing', 'Operations']

    if 'users' not in st.session_state:
        st.session_state.users = pd.DataFrame([
            {'name': 'Alice', 'dept': 'IT', 'workload': 3},
            {'name': 'Bob', 'dept': 'IT', 'workload': 5},
            {'name': 'Charlie', 'dept': 'HR', 'workload': 2},
            {'name': 'David', 'dept': 'Finance', 'workload': 4},
            {'name': 'Eva', 'dept': 'Marketing', 'workload': 1},
        ])

    if 'tasks' not in st.session_state:
        st.session_state.tasks = pd.DataFrame(columns=[
            'task', 'dept', 'category', 'priority', 'deadline', 'workload', 'assigned_to'
        ])

init_state()

# =============================
# TRAIN MODELS
# =============================

def train_models(df):
    if len(df) < 5:
        return None, None, None

    vectorizer = TfidfVectorizer(stop_words='english')
    X_text = vectorizer.fit_transform(df['task'])

    svm = SVC(probability=True)
    svm.fit(X_text, df['category'])

    rf = RandomForestClassifier()
    rf.fit(df[['deadline', 'workload']], df['priority'])

    return vectorizer, svm, rf

vectorizer, svm_model, rf_model = train_models(st.session_state.tasks)

# =============================
# SIDEBAR
# =============================

st.sidebar.title("⚙️ Organization Setup")

# ADD DEPARTMENT
new_dept = st.sidebar.text_input("Add Department")
if st.sidebar.button("Add Dept"):
    if new_dept and new_dept not in st.session_state.departments:
        st.session_state.departments.append(new_dept)
        st.sidebar.success("Department added")

# DELETE DEPARTMENT
st.sidebar.subheader("Delete Department")
del_dept = st.sidebar.selectbox("Select Dept to Delete", st.session_state.departments)
if st.sidebar.button("Delete Dept"):
    st.session_state.departments.remove(del_dept)
    st.session_state.users = st.session_state.users[st.session_state.users['dept'] != del_dept]
    st.session_state.tasks = st.session_state.tasks[st.session_state.tasks['dept'] != del_dept]
    st.sidebar.warning(f"Deleted {del_dept} and related data")

# ADD USER
st.sidebar.subheader("Add User")
user_name = st.sidebar.text_input("User Name")
user_dept = st.sidebar.selectbox("Department", st.session_state.departments)
user_workload = st.sidebar.slider("Current Workload", 0, 10)

if st.sidebar.button("Add User"):
    new_user = pd.DataFrame([{
        'name': user_name,
        'dept': user_dept,
        'workload': user_workload
    }])
    st.session_state.users = pd.concat([st.session_state.users, new_user], ignore_index=True)
    st.sidebar.success("User added")

# DELETE USER
st.sidebar.subheader("Delete User")
if not st.session_state.users.empty:
    del_user = st.sidebar.selectbox("Select User", st.session_state.users['name'])
    if st.sidebar.button("Delete User"):
        st.session_state.users = st.session_state.users[st.session_state.users['name'] != del_user]
        st.session_state.tasks = st.session_state.tasks[st.session_state.tasks['assigned_to'] != del_user]
        st.sidebar.warning(f"Deleted user {del_user}")

# =============================
# ASSIGNMENT
# =============================

def assign_task(dept, task_workload):
    users = st.session_state.users
    dept_users = users[users['dept'] == dept]

    if dept_users.empty:
        return None, None

    sorted_users = dept_users.sort_values(by='workload')
    selected = sorted_users.iloc[0]
    explanation = sorted_users[['name', 'workload']]

    idx = st.session_state.users[st.session_state.users['name'] == selected['name']].index[0]
    st.session_state.users.at[idx, 'workload'] += task_workload

    return selected['name'], explanation

# =============================
# MAIN UI
# =============================

st.title("🤖 AI Task Management System")

col1, col2 = st.columns(2)

with col1:
    st.subheader("➕ Add Task")
    text = st.text_input("Task Description")
    dept = st.selectbox("Department", st.session_state.departments)
    deadline = st.slider("Deadline", 1, 30)
    workload = st.slider("Workload", 1, 10)

    if st.button("Assign Task"):
        if text:
            assigned_user, explanation = assign_task(dept, workload)

            if vectorizer:
                vec = vectorizer.transform([text])
                category = svm_model.predict(vec)[0]
                prob = np.max(svm_model.predict_proba(vec))
                priority = rf_model.predict([[deadline, workload]])[0]
            else:
                category = random.choice(['Bug', 'Feature', 'Docs'])
                priority = random.choice(['Low', 'Medium', 'High'])
                prob = 0.5

            new_task = pd.DataFrame([{
                'task': text,
                'dept': dept,
                'category': category,
                'priority': priority,
                'deadline': deadline,
                'workload': workload,
                'assigned_to': assigned_user
            }])

            st.session_state.tasks = pd.concat([st.session_state.tasks, new_task], ignore_index=True)

            st.success(f"Assigned to {assigned_user}")

            st.markdown("### 🔍 Explanation")
            st.write(f"Category: {category} ({round(prob*100,2)}%)")
            st.write(f"Priority based on deadline ({deadline}) and workload ({workload})")
            st.write("User chosen based on lowest workload:")
            st.dataframe(explanation)

with col2:
    st.subheader("📊 Dashboard")
    st.write("### Users")
    st.dataframe(st.session_state.users)

    st.write("### Tasks")
    st.dataframe(st.session_state.tasks)

# =============================
# RETRAIN
# =============================

if st.button("Retrain Model"):
    vectorizer, svm_model, rf_model = train_models(st.session_state.tasks)
    st.success("Model retrained")
