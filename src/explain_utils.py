# explain_utils.py

def explain_decision(result):
    """
    Converts ML output into business-friendly explanation
    """

    decision = result["decision"]
    prob = result["probability"]

    if decision == "APPROVE":
        return (
            f"Low risk profile (default probability = {prob:.2%}). "
            "Customer is eligible for credit approval."
        )

    elif decision == "REVIEW":
        return (
            f"Medium risk profile (default probability = {prob:.2%}). "
            "Manual review is recommended before approval."
        )

    else:
        return (
            f"High risk profile (default probability = {prob:.2%}). "
            "Credit should be rejected to minimize expected loss."
        )