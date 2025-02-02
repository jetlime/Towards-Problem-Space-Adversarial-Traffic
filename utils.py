import pandas as pd
import numpy as np
from tqdm import tqdm
from scipy.stats import sem

def load_data(dataset):
    data = pd.read_csv(f"./data/{dataset}.csv")
    data = data.drop(columns=["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "L4_SRC_PORT"])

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
        (
            _,
            _,
            _,
            _,
            acc,
            prec,
            rec,
            _,_,_
        ) = scores[fold]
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

    return accuracy_mean, precision_mean, recall_mean, accuracy_std_err, precision_std_err, recall_std_err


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

domain_plauibility_constraints = """
L4_SRC_PORT: [1024, 65535, 1],
L4_DST_PORT: [1, 110, 1],

dependent_features:
- RETRANSMITTED_IN_PKTS: [0,100, 1],
  RETRANSMITTED_IN_BYTES: ,
  postconditions: [
    RETRANSMITTED_IN_BYTES < RETRANSMITTED_IN_PKTS * 65535,
    RETRANSMITTED_IN_BYTES > RETRANSMITTED_IN_PKTS * 20
  ]

- RETRANSMITTED_OUT_PKTS: [0,100, 1],
  RETRANSMITTED_OUT_BYTES: ,
  postconditions: [
    RETRANSMITTED_OUT_BYTES < RETRANSMITTED_OUT_PKTS * 65535 ,
    RETRANSMITTED_OUT_BYTES > RETRANSMITTED_OUT_PKTS * 20
  ]

- FLOW_DURATION_MILLISECONDS:{FLOW_DURATION_MILLISECONDS,FLOW_DURATION_MILLISECONDS+1000, 1},
  DURATION_IN: ,
  DURATION_OUT: ,
  postconditions: [
    FLOW_DURATION_MILLISECONDS = DURATION_IN+DURATION_OUT,
  ]

- MIN_TTL: [0,256,1]
  MAX_TTL: [0,256,1]
  postconditions: [
    MIN_TTL < MAX_TTL
  ]
"""

attack_constraint_unsw_nb15 = {'Fuzzers': [
"L4_DST_PORT",
"RETRANSMITTED_IN_PKTS",
"RETRANSMITTED_IN_BYTES",
"RETRANSMITTED_OUT_PKTS",
"RETRANSMITTED_OUT_BYTES",
"FLOW_DURATION_MILLISECONDS",
"DURATION_IN",
"DURATION_OUT"],
 'Analysis': [
"L4_DST_PORT",
"RETRANSMITTED_IN_PKTS",
"RETRANSMITTED_IN_BYTES",
"RETRANSMITTED_OUT_PKTS",
"RETRANSMITTED_OUT_BYTES"],
 'Backdoor': [
"L4_DST_PORT",
"FLOW_DURATION_MILLISECONDS",
"DURATION_IN",
"DURATION_OUT"],
 'DoS': ["L4_DST_PORT",
"RETRANSMITTED_IN_PKTS",
"RETRANSMITTED_IN_BYTES",
"RETRANSMITTED_OUT_PKTS",
"RETRANSMITTED_OUT_BYTES",
"FLOW_DURATION_MILLISECONDS",
"DURATION_IN",
"DURATION_OUT",
"MIN_TTL",
"MAX_TTL"],
 'Exploits': [
"L4_DST_PORT",
"RETRANSMITTED_IN_PKTS",
"RETRANSMITTED_IN_BYTES",
"RETRANSMITTED_OUT_PKTS",
"RETRANSMITTED_OUT_BYTES",
"FLOW_DURATION_MILLISECONDS",
"DURATION_IN",
"DURATION_OUT",
"MIN_TTL",
"MAX_TTL"],
 'Generic': [
"L4_DST_PORT",
"RETRANSMITTED_IN_PKTS",
"RETRANSMITTED_IN_BYTES",
"RETRANSMITTED_OUT_PKTS",
"RETRANSMITTED_OUT_BYTES",
"FLOW_DURATION_MILLISECONDS",
"DURATION_IN",
"DURATION_OUT",
"MIN_TTL",
"MAX_TTL"],
 'Reconnaissance': ["L4_DST_PORT",
"RETRANSMITTED_IN_PKTS",
"RETRANSMITTED_IN_BYTES",
"RETRANSMITTED_OUT_PKTS",
"RETRANSMITTED_OUT_BYTES",
"FLOW_DURATION_MILLISECONDS",
"DURATION_IN",
"DURATION_OUT",
"MIN_TTL",
"MAX_TTL"],
 'Shellcode': ["L4_SRC_PORT",
"L4_DST_PORT",
"FLOW_DURATION_MILLISECONDS",
"DURATION_IN",
"DURATION_OUT",
"MIN_TTL",
"MAX_TTL"],
  'Worms': [
"L4_DST_PORT",
"FLOW_DURATION_MILLISECONDS",
"DURATION_IN",
"DURATION_OUT"]}

attack_constraint_cse_cic_ids2018 = {
    "SSH-Bruteforce": [
        "L4_DST_PORT",
        "RETRANSMITTED_IN_PKTS",
        "RETRANSMITTED_IN_BYTES",
        "RETRANSMITTED_OUT_PKTS",
        "RETRANSMITTED_OUT_BYTES",
        "FLOW_DURATION_MILLISECONDS",
        "DURATION_IN",
        "DURATION_OUT"
    ],
    "DDoS attacks-LOIC-HTTP": [
        "L4_DST_PORT",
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
    "DDOS attack-HOIC": [
        "L4_DST_PORT",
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
    "DoS attacks-Slowloris": [
        "L4_DST_PORT",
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
    "DoS attacks-Hulk": [
        "L4_DST_PORT",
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
    "FTP-BruteForce": [
        "L4_SRC_PORT",
        "L4_DST_PORT",
        "RETRANSMITTED_IN_PKTS",
        "RETRANSMITTED_IN_BYTES",
        "RETRANSMITTED_OUT_PKTS",
        "RETRANSMITTED_OUT_BYTES",
        "FLOW_DURATION_MILLISECONDS",
        "DURATION_IN",
        "DURATION_OUT",
    ],
    "Infilteration": [
        "L4_SRC_PORT",
        "L4_DST_PORT",
        "RETRANSMITTED_IN_PKTS",
        "RETRANSMITTED_IN_BYTES",
        "RETRANSMITTED_OUT_PKTS",
        "RETRANSMITTED_OUT_BYTES",
        "FLOW_DURATION_MILLISECONDS",
        "DURATION_IN",
        "DURATION_OUT"],
    "Bot": [
        "L4_DST_PORT",
        "RETRANSMITTED_IN_PKTS",
        "RETRANSMITTED_IN_BYTES",
        "RETRANSMITTED_OUT_PKTS",
        "RETRANSMITTED_OUT_BYTES",
        "MIN_TTL",
        "MAX_TTL",],
    "DoS attacks-GoldenEye": [
        "L4_DST_PORT",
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
    "Brute Force -Web": [
        "L4_DST_PORT",
        "RETRANSMITTED_IN_PKTS",
        "RETRANSMITTED_IN_BYTES",
        "RETRANSMITTED_OUT_PKTS",
        "RETRANSMITTED_OUT_BYTES",
        "FLOW_DURATION_MILLISECONDS",
        "DURATION_IN",
        "DURATION_OUT",
    ],
    "DoS attacks-SlowHTTPTest": [
        "L4_DST_PORT",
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
    "SQL Injection": [
        "L4_DST_PORT",
    ],
    "DDOS attack-LOIC-UDP": [
        "L4_DST_PORT",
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
    "Brute Force -XSS": [
        "L4_DST_PORT",
        "RETRANSMITTED_IN_PKTS",
        "RETRANSMITTED_IN_BYTES",
        "RETRANSMITTED_OUT_PKTS",
        "RETRANSMITTED_OUT_BYTES",
        "FLOW_DURATION_MILLISECONDS",
        "DURATION_IN",
        "DURATION_OUT"
    ],
}

preprocessing_constraints = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]

def compute_mask(X, x_test_true_positives):
    features = X.columns
    
    for preprocessing_constraint in preprocessing_constraints:
        features.remove(preprocessing_constraint)
        

    # The mask is of dimension (# number of TP, # number of feature space attributes)
    # For each true positive sample, it defines the number

    # Pre-processing constraints

    # Attack constraints
    # Problem Space: IPV4SRC, ... , FTP_RETURN_CODE
    # Returns [[1, 1, 1, 1], ...], shape:[#Features]*#Rows in X_test_tp
    mask = np.ones((len(x_test_true_positives), len(features)))

    # # Obtain the True Positives attack categories by checking the problem space
    # index = 0
    # for true_positive_attack_cat in x_test.iloc[tp_indices]["attack_cat"]:
    #     for non_alterable_feature in attack_constraints[true_positive_attack_cat.strip()]:
    #         if non_alterable_feature in feature_mapping:

    #             mask[index][feature_mapping[non_alterable_feature]] = 0
    #     index += 1
    return mask