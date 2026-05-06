#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

data = {
    "packet_count": [20, 25, 30, 200, 220, 250],
    "unique_ports": [2, 3, 4, 50, 60, 70],
    "label": ["normal","normal","normal","scan","scan","scan"]
}

df = pd.DataFrame(data)

X = df[["packet_count", "unique_ports"]]
y = df[["label"]]

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=42, stratify=y)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc = accuracy_score(y_test, model.predict(X_test))
print("Training: ", train_acc)
print("Testing: ", test_acc)


y_pred = model.predict(X_test)
print("Classification report: ", classification_report(y_test, y_pred))

sample = [[40,5], [180,45], [2000, 30000], [10,1]]
print("\nDemo Prediction: ")
for s, p in zip(sample, model.predict(sample)):
    print(f"Input={s} -> {p}")


# In[ ]:


# Explanation to non technical Managers
# AI can support cybersecurity teams by identifying suspicious patterns faster than manual analysis alone.
# AI detection using network traffic behaviour


# In[ ]:


# ---------------------------------------------------------
# SIMPLE DEMO: HOW AI CAN DETECT SUSPICIOUS NETWORK ACTIVITY
# ---------------------------------------------------------

# Step 1:
# Import tools that help:
# - organise data
# - train an AI model
# - measure AI performance

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------
# STEP 2 — CREATE SAMPLE NETWORK DATA
# ---------------------------------------------------------

# This sample dataset represents simplified
# network traffic behaviour.
#
# packet_count:
# Number of network requests sent
#
# unique_ports:
# Number of different network ports accessed
#
# label:
# Whether the activity is normal
# or looks like a network scan attack

network_data = {

    "packet_count": [
        20, 25, 30,      # normal activity
        200, 220, 250    # suspicious scanning activity
    ],

    "unique_ports": [
        2, 3, 4,         # small number of ports = normal
        50, 60, 70       # many ports = suspicious
    ],

    "label": [
        "normal",
        "normal",
        "normal",
        "scan",
        "scan",
        "scan"
    ]
}


# Convert the data into a table format
df = pd.DataFrame(network_data)


# ---------------------------------------------------------
# STEP 3 — DEFINE INPUTS AND EXPECTED RESULTS
# ---------------------------------------------------------

# Inputs:
# The behaviour indicators the AI should analyse

X = df[[
    "packet_count",
    "unique_ports"
]]

# Expected output:
# Whether the activity is normal or suspicious

y = df[[
    "label"
]]


# ---------------------------------------------------------
# STEP 4 — SPLIT DATA INTO TRAINING AND TESTING SETS
# ---------------------------------------------------------

# Training data:
# Used to teach the AI
#
# Testing data:
# Used to evaluate whether the AI learned correctly

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


# ---------------------------------------------------------
# STEP 5 — TRAIN THE AI MODEL
# ---------------------------------------------------------

# Random Forest is an AI model commonly used for:
# - fraud detection
# - cybersecurity monitoring
# - anomaly detection
# - risk analysis

security_model = RandomForestClassifier(
    random_state=42
)

# Train the AI using historical examples
security_model.fit(X_train, y_train)


# ---------------------------------------------------------
# STEP 6 — MEASURE AI PERFORMANCE
# ---------------------------------------------------------

# Training accuracy:
# How well the AI performs on data it already saw

training_accuracy = accuracy_score(
    y_train,
    security_model.predict(X_train)
)

# Testing accuracy:
# How well the AI performs on new unseen data

testing_accuracy = accuracy_score(
    y_test,
    security_model.predict(X_test)
)

print("Training Accuracy:", training_accuracy)
print("Testing Accuracy:", testing_accuracy)


# ---------------------------------------------------------
# STEP 7 — GENERATE PERFORMANCE REPORT
# ---------------------------------------------------------

# This report summarises:
# - detection quality
# - prediction reliability
# - classification performance

predicted_results = security_model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, predicted_results))


# ---------------------------------------------------------
# STEP 8 — TEST NEW NETWORK ACTIVITY
# ---------------------------------------------------------

# New sample network behaviours to analyse
#
# Format:
# [packet_count, unique_ports]

sample_activity = [

    [40, 5],         # likely normal activity
    [180, 45],       # likely suspicious scanning
    [2000, 30000],   # extremely abnormal behaviour
    [10, 1]          # very small normal activity
]


print("\nAI Detection Results:")

# Ask the AI to classify each activity sample

for activity, prediction in zip(
    sample_activity,
    security_model.predict(sample_activity)
):

    print(f"Activity={activity} -> Prediction={prediction}")


# ---------------------------------------------------------
# BUSINESS EXPLANATION
# ---------------------------------------------------------
#
# WHAT THIS AI SYSTEM DOES:
#
# The AI analyses network behaviour patterns
# and predicts whether activity appears:
#
# - normal
# - suspicious
#
#
# HOW IT WORKS:
#
# The AI learns from historical examples.
#
# Example indicators:
# - unusually high traffic
# - scanning many network ports
# - abnormal connection patterns
#
#
# BUSINESS VALUE:
#
# AI systems like this can help organisations:
#
# - detect cyberattacks earlier
# - identify suspicious behaviour
# - reduce manual monitoring effort
# - improve security response speed
#
#
# IMPORTANT LIMITATION:
#
# This is a simplified demonstration model.
#
# Real enterprise cybersecurity systems use:
# - much larger datasets
# - real-time monitoring
# - advanced AI models
# - behavioural analytics
# - threat intelligence feeds
#
#
# KEY BUSINESS LESSON:
#
# AI can support cybersecurity teams by
# identifying suspicious patterns faster
# than manual analysis alone.
#
# ---------------------------------------------------------

