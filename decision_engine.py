# =========================================================
# RISK BANDS
# =========================================================
def get_risk_band(probability):

    if probability < 0 or probability > 1:
        raise ValueError("Probability must be between 0 and 1")

    if probability < 0.35:
        return "LOW RISK", "green"
    elif probability < 0.60:
        return "MEDIUM RISK", "orange"
    else:
        return "HIGH RISK", "red"


# =========================================================
# DECISION POLICY
# =========================================================
APPROVE_THRESHOLD = 0.35
REVIEW_THRESHOLD = 0.60


def make_credit_decision(probability):

    if probability < APPROVE_THRESHOLD:
        return "APPROVE"
    elif probability < REVIEW_THRESHOLD:
        return "REVIEW"
    else:
        return "REJECT"


# =========================================================
# SCORING
# =========================================================
def score_customer(model, X_customer):

    if len(X_customer) != 1:
        raise ValueError("Only single customer prediction allowed")

    prob = model.predict_proba(X_customer)[0][1]

    risk_score = int(prob * 100)

    risk_label, color = get_risk_band(prob)

    decision = make_credit_decision(prob)

    return {
        "probability": float(prob),
        "risk_score": risk_score,
        "risk_label": risk_label,
        "color": color,
        "decision": decision
    }


# =========================================================
# EXPLANATION LAYER
# =========================================================
def explain_decision(result):

    decision = result["decision"]
    prob = result["probability"]

    if decision == "APPROVE":
        return f"Low risk profile (default probability = {prob:.2%}). Customer is eligible for approval."

    elif decision == "REVIEW":
        return f"Medium risk profile (default probability = {prob:.2%}). Manual review is recommended."

    else:
        return f"High risk profile (default probability = {prob:.2%}). Credit should be rejected."