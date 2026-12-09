# fuzzy_system.py

import json

# ==========================
# 1. Load scaler params
# ==========================

with open("scaler_params.json", "r") as f:
    scaler_params = json.load(f)

FEATURE_MINS = scaler_params["feature_mins"]      # dict
FEATURE_MAXS = scaler_params["feature_maxs"]      # dict
FEATURE_ORDER = scaler_params["feature_order"]    # list nama feature

def minmax_scale_sample(sample_dict):
    """
    sample_dict: dict dengan key sama seperti FEATURE_ORDER
    return: dict bernilai normalised (0-1)
    """
    scaled = {}
    for feat in FEATURE_ORDER:
        x = float(sample_dict[feat])
        xmin = FEATURE_MINS[feat]
        xmax = FEATURE_MAXS[feat]
        scaled[feat] = (x - xmin) / (xmax - xmin) if xmax != xmin else 0.0
    return scaled

# ==========================
# 2. Membership functions
# ==========================

def tri_mf(x, a, b, c):
    """Triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a) if b != a else 0.0
    elif b < x < c:
        return (c - x) / (c - b) if c != b else 0.0
    else:
        return 0.0

def fuzzify_single_value(x):
    """
    x: nilai normalised 0-1
    return: dict { "Low": mu_L, "Medium": mu_M, "High": mu_H }
    """
    mu_low = tri_mf(x, 0.0, 0.0, 0.5)
    mu_med = tri_mf(x, 0.25, 0.5, 0.75)
    mu_high = tri_mf(x, 0.5, 1.0, 1.0)
    return {"Low": mu_low, "Medium": mu_med, "High": mu_high}

# ==========================
# 3. Rule base
# ==========================

RULE_BASE = [
    {
        "antecedents": [("Glucose", "High"), ("BMI", "High")],
        "consequent": "HighRisk",
        "description": "IF Glucose is High AND BMI is High THEN DiabetesRisk is High"
    },
    {
        "antecedents": [("Glucose", "High"), ("Age", "High")],
        "consequent": "HighRisk",
        "description": "IF Glucose is High AND Age is High THEN DiabetesRisk is High"
    },
    {
        "antecedents": [("Glucose", "Medium"), ("BMI", "High"), ("Age", "High")],
        "consequent": "HighRisk",
        "description": "IF Glucose is Medium AND BMI is High AND Age is High THEN DiabetesRisk is High"
    },
    {
        "antecedents": [("Glucose", "Medium"), ("BMI", "Medium")],
        "consequent": "HighRisk",
        "description": "IF Glucose is Medium AND BMI is Medium THEN DiabetesRisk is High"
    },
    {
        "antecedents": [("Glucose", "Low"), ("BMI", "Low"), ("Age", "Low")],
        "consequent": "LowRisk",
        "description": "IF Glucose is Low AND BMI is Low AND Age is Low THEN DiabetesRisk is Low"
    },
    {
        "antecedents": [("Glucose", "Low"), ("BMI", "Medium")],
        "consequent": "LowRisk",
        "description": "IF Glucose is Low AND BMI is Medium THEN DiabetesRisk is Low"
    },
    {
        "antecedents": [("Glucose", "Medium"), ("BMI", "Low")],
        "consequent": "LowRisk",
        "description": "IF Glucose is Medium AND BMI is Low THEN DiabetesRisk is Low"
    },
    # Boleh tambah lagi rules di sini ikut pattern data awak
]

# “Centre” untuk output fuzzy set (approximate centroid)
OUTPUT_CENTRES = {
    "LowRisk": 0.2,
    "HighRisk": 0.8
}

# ==========================
# 4. Fuzzy inference
# ==========================

def fuzzy_infer(sample_scaled):
    """
    sample_scaled: dict feature->value (normalised 0-1)
    return: (risk_score, fired_rules_info[list str])
    """
    # Fuzzify semua feature
    fuzzy_inputs = {}
    for feat in FEATURE_ORDER:
        x = float(sample_scaled[feat])
        fuzzy_inputs[feat] = fuzzify_single_value(x)

    rule_strengths = []
    for rule in RULE_BASE:
        mu_list = []
        for feat, fset in rule["antecedents"]:
            mu = fuzzy_inputs[feat][fset]
            mu_list.append(mu)
        firing_strength = min(mu_list) if mu_list else 0.0
        if firing_strength > 0:
            rule_strengths.append({
                "rule": rule,
                "strength": firing_strength
            })

    # Tiada rule aktif → neutral
    if not rule_strengths:
        return 0.5, []

    # Approx defuzzification: weighted average
    num = 0.0
    den = 0.0
    fired_rules_info = []

    for rs in rule_strengths:
        c_name = rs["rule"]["consequent"]
        centre_val = OUTPUT_CENTRES[c_name]
        w = rs["strength"]
        num += w * centre_val
        den += w
        fired_rules_info.append(
            f"{rs['rule']['description']} (strength={w:.3f})"
        )

    risk_score = num / den if den != 0 else 0.5
    return risk_score, fired_rules_info

# ==========================
# 5. Public function
# ==========================

def fuzzy_predict_one(raw_features):
    """
    raw_features: dict dengan key FEATURE_ORDER dan nilai original (belum normalised)
    return: (label, risk_score, fired_rules_info)
      label: 1 = diabetic, 0 = non-diabetic
    """
    scaled = minmax_scale_sample(raw_features)
    risk_score, fired_rules = fuzzy_infer(scaled)
    label = 1 if risk_score >= 0.5 else 0
    return label, risk_score, fired_rules

# Test ringkas
if __name__ == "__main__":
    sample = {
        "Pregnancies": 2,
        "Glucose": 150,
        "BloodPressure": 80,
        "SkinThickness": 30,
        "Insulin": 100,
        "BMI": 32,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 40
    }
    lbl, score, rules = fuzzy_predict_one(sample)
    print("Label:", lbl, "Score:", score)
    print("Rules fired:")
    for r in rules:
        print(" -", r)
