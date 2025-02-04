import numpy as np
import pandas as pd
from scipy.stats import sem
from tqdm import tqdm


def load_data(dataset):
    data = pd.read_csv(f"./data/{dataset}.csv")
    data = data.drop(
        columns=["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "L4_SRC_PORT"]
    )

    data.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Define a threshold within float32 range
    threshold = np.finfo(np.float32).max

    # Cap the extreme values to the threshold
    data["SRC_TO_DST_SECOND_BYTES"] = np.clip(
        data["SRC_TO_DST_SECOND_BYTES"], None, threshold
    )
    data["DST_TO_SRC_SECOND_BYTES"] = np.clip(
        data["DST_TO_SRC_SECOND_BYTES"], None, threshold
    )

    # Handle NaN values by filling them with the mean of the column
    for column in tqdm(data.columns, desc="Filling NaN values"):
        if data[column].isnull().any():
            data[column].fillna(data[column].mean(), inplace=True)
    attack_categories = data.iloc[:, -1]
    X = data.iloc[:, :-2]  # Features
    y = data.iloc[:, -2]  # Target

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    return X, y, attack_categories


def performance_evaluation(scores):
    accuracy = []
    precision = []
    recall = []
    for fold in scores:
        (_, _, _, _, acc, prec, rec, _, _, _) = scores[fold]
        accuracy.append(acc)
        precision.append(prec)
        recall.append(rec)

    # Assuming accuracy, precision, and recall lists are populated as shown
    accuracy_mean = np.mean(accuracy)
    precision_mean = np.mean(precision)
    recall_mean = np.mean(recall)

    accuracy_std_err = sem(accuracy)
    precision_std_err = sem(precision)
    recall_std_err = sem(recall)

    return (
        accuracy_mean,
        precision_mean,
        recall_mean,
        accuracy_std_err,
        precision_std_err,
        recall_std_err,
    )


def evasion_evaluation(model, adversarial_samples, y_test_true_positives):
    y_pred_adv = model.predict(adversarial_samples, verbose=0)
    # convert prediction probabilities to binary predictions_test
    prediction_classes = np.array(
        [1 if prob > 0.5 else 0 for prob in np.ravel(y_pred_adv)]
    )
    prediction_differences = (
        ~np.equal(prediction_classes, y_test_true_positives)
    ).astype(int)
    differences_indices = np.flatnonzero(prediction_differences)
    adversarial_samples_amount = len(differences_indices)
    evasion_rate = (adversarial_samples_amount / len(y_test_true_positives)) * 100
    return evasion_rate, adversarial_samples_amount


transformations = [
    "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_OUT_PKTS",
    "RETRANSMITTED_OUT_BYTES",
    "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN",
    "DURATION_OUT",
    "MIN_TTL",
    "MAX_TTL",
]

attack_constraint = {
    "NF-CSE-CIC-IDS2018-v2": {
        "SSH-Bruteforce": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "DDoS attacks-LOIC-HTTP": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "DDOS attack-HOIC": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "DoS attacks-Slowloris": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "DoS attacks-Hulk": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "FTP-BruteForce": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "Infilteration": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
        ],
        "Bot": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "DoS attacks-GoldenEye": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "Brute Force -Web": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "DoS attacks-SlowHTTPTest": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "SQL Injection": [],
        "DDOS attack-LOIC-UDP": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "Brute Force -XSS": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
    },
    "NF-UNSW-NB15-v2": {
        "Fuzzers": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "Analysis": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "Backdoor": [
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "DoS": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
            "MIN_TTL",
            "MAX_TTL",
        ],
        "Exploits": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "Generic": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "Reconnaissance": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
        "Shellcode": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
        ],
        "Worms": [
            "RETRANSMITTED_IN_PKTS",
            "RETRANSMITTED_IN_BYTES",
            "RETRANSMITTED_OUT_PKTS",
            "RETRANSMITTED_OUT_BYTES",
            "FLOW_DURATION_MILLISECONDS",
            "DURATION_IN",
            "DURATION_OUT",
        ],
    },
}

domain_plausibility_constraints = [
    {
        "transformations": {
            "RETRANSMITTED_IN_PKTS": [0, 100, 1],
            "RETRANSMITTED_IN_BYTES": None,
        },
        "postconditions": [
            "RETRANSMITTED_IN_BYTES <= RETRANSMITTED_IN_PKTS * 65535",
            "RETRANSMITTED_IN_BYTES >= RETRANSMITTED_IN_PKTS * 20",
        ],
    },
    {
        "transformations": {
            "RETRANSMITTED_OUT_PKTS": [0, 100, 1],
            "RETRANSMITTED_OUT_BYTES": None,
        },
        "postconditions": [
            "RETRANSMITTED_OUT_BYTES <= RETRANSMITTED_OUT_PKTS * 65535",
            "RETRANSMITTED_OUT_BYTES >= RETRANSMITTED_OUT_PKTS * 20",
        ],
    },
    {
        "transformations": {
            "FLOW_DURATION_MILLISECONDS": [
                "FLOW_DURATION_MILLISECONDS",
                "FLOW_DURATION_MILLISECONDS + 1000 ",
                1,
            ],
            "DURATION_IN": None,
            "DURATION_OUT": None,
        },
        "postconditions": ["FLOW_DURATION_MILLISECONDS = DURATION_IN + DURATION_OUT"],
    },
    {
        "transformations": {"MIN_TTL": [0, 255, 1], "MAX_TTL": [0, 255, 1]},
        "postconditions": ["MIN_TTL <= MAX_TTL"],
    },
]

preprocessing_constraints = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "L4_SRC_PORT"]
