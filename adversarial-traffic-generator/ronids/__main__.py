""" Main orchestration and argument parsing."""

import argparse
import sys
import logging
import time
from random import randrange

from ronids.preprocessing import Configuration
from ronids.transformation import Transformer
import multiprocessing
import numpy as np
import tqdm
import os
from functools import partial
from random import random

feature_impact = None
logger = logging.getLogger("preprocessing")
fn_by_attack = {}


# class EmpiricalStatistics:
#     """Formatting of statistics zhich will be reported to a file."""

#     def __init__(self) -> None:
#         self.amount_transformations = 0
#         self.amount_tp = 0
#         self.amount_evasion = 0
#         self.amount_found_with_fn = 0
#         self.amount_found_with_tn = 0

#     def update_values(
#         self,
#         amount_transformations,
#         amount_evasion,
#         amount_found_with_fn,
#         amount_found_with_tn,
#     ):
#         """Update values obtained from process workers."""
#         self.amount_transformations += amount_transformations
#         self.amount_evasion += amount_evasion
#         self.amount_found_with_fn += amount_found_with_fn
#         self.amount_found_with_fn += amount_found_with_tn

#     def __str__(self):
#         return f"#TP: {self.amount_tp}, #Tr: {self.amount_transformations}, Evasion Rate: {(self.amount_evasion / self.amount_tp) * 100}%({self.amount_evasion}), Results obtained with {self.amount_found_with_tn}TN and {self.amount_found_with_fn}FN"


def exploration(
    target_sample_feature_space,
    target_sample,
    alterable_features,
    sample_tp,
    non_alterable_features,
    counter_transformation,
):
    transformer = Transformer(config.transformation_module, sample_tp)

    # Obtain the mapping between the problem and feature space attributes

    # As long as the altered sample is considered malicious, continue the search
    prediction = config.sample_inference(sample_tp)
    while prediction == 1 and alterable_features:
        alterable_features, sample_tp, counter_transformation = next_attribute(
            alterable_features,
            config.feature_constraints,
            config.feature_groups,
            config.feature_mapping,
            transformer,
            target_sample_feature_space,
            sample_tp,
            target_sample,
            non_alterable_features,
            counter_transformation,
        )
        prediction = config.sample_inference(sample_tp)

    logger.info("Prediction of perturbed sample, %s", prediction)
    logger.info("Altered Sample:, \n%s", sample_tp)
    return prediction, counter_transformation

def select_training_set_target():
    random_training_set_sample_index = randrange(0, len(config.training_set_targets[0]))
    target_index = config.training_set_targets[0][random_training_set_sample_index]
    sample_target = config.x_train_problem_space.iloc[target_index]

    # Obtain the most of important features of the target FN
    target_sample_impactfull_features = config.get_impactfull_features_training_target(
        target_index
    )

    return (
        sample_target,
        target_index,
        config.x_train_feature_space[target_index],
        target_sample_impactfull_features
    )

def select_tp(tp_by_attack, x_test_problem_space):
    """Select a True Positive from the remaining ones.

    ### Inputs

    - tp_by_attack: A dictionarry containing index-attack category pairs.
    The index as keys, represent the position of a TP in the problem space testing set.

    - x_test_problem_space: The problem space testing set.

    ### Returns

    A tuple or four elements,

    - The TP sample as pandas dataframe
    - The index of the TP in the original problem space testing set
    - The feature space representation of the selected TP.
    """
    # Obtain the last element from the dictionarry of True Positives
    sample_tp_index, target_sample_attack_cat = tp_by_attack.popitem()
    sample_tp = x_test_problem_space.iloc[[sample_tp_index]]
    return (
        sample_tp,
        sample_tp_index,
        target_sample_attack_cat,
    )


def find_closest_fn(
    fn_of_attack_cat,
    non_alterable_features,
    x_test_feature_space,
    feature_mapping,
    sample_tp_index,
):

    # Obtain the most of important features of the target FN
    # tp_sample_impactfull_features = config.get_impactfull_features_tp(
    #     sample_tp_index
    # )
    # print(tp_sample_impactfull_features)

    # All features removed by preprocessing shall not be considered
    for non_alterable_feature in non_alterable_features:
        if not non_alterable_feature in feature_mapping:
            non_alterable_features.remove(non_alterable_feature)

    tp_target_point = []
    for non_alterable_feature in non_alterable_features:
        tp_target_point.append(
            x_test_feature_space[sample_tp_index][
                feature_mapping[non_alterable_feature]
            ]
        )

    fn_target_point = []
    for non_alterable_feature in non_alterable_features:
        fn_target_point.append(
            x_test_feature_space[fn_of_attack_cat[0]][
                feature_mapping[non_alterable_feature]
            ]
        )

    distance_min = 0
    distance_min = fractional_distance(tp_target_point, fn_target_point)
    index_min = fn_of_attack_cat[0]

    return index_min
    # # TODO: Do not recompute the first tn candidate's distance
    # for fn_index in fn_of_attack_cat:
    #     fn_target_point = []
    #     for non_alterable_feature in non_alterable_features:
    #         fn_target_point.append(
    #             x_test_feature_space[fn_index][feature_mapping[non_alterable_feature]]
    #         )
    #     distance = fractional_distance(tp_target_point, fn_target_point)
    #     # print(distance)
    #     # print("Min dist ", distance_min)
    #     if distance < distance_min:
    #         distance_min = distance
    #         index_min = fn_index

    # # return index_min
    # return index_min


def select_fn(
    fn_by_attack,
    target_attack_cat,
    non_alterable_features,
    sample_tp_index,
    try_count
):
    """Select a False Negative which belongs to the target attack category.

    ### Inputs

    - fn_by_attack: A dictionarry containing index-attack category pairs.
    The index as keys, represent the position of a FN in the problem space testing set.

    - x_test_problem_space: The problem space testing set.

    - target_attack_cat: The target attack category

    ### Returns

    Either None if no FN with the given attack category exists or a tuple or three elements,

    - The FN sample as pandas dataframe
    - The index of the FN in the original problem space testing set
    - The feature space representation of the selected FN.
    """

    if target_attack_cat in fn_by_attack:
        # Obtain the last element from the dictionarry of True Positives
        # sample_fn_index = find_closest_fn(
        #     fn_by_attack[target_attack_cat],
        #     non_alterable_features,
        #     config.x_test_feature_space,
        #     config.feature_mapping,
        #     sample_tp_index,
        # )
        # random_fn_index = randrange(0, len(fn_by_attack[target_attack_cat]))
        sample_fn_index = fn_by_attack[target_attack_cat][try_count]
        sample_fn = config.x_test_problem_space.iloc[[sample_fn_index]]

        return (
            sample_fn,
            sample_fn_index,
            config.x_test_feature_space[sample_fn_index],
        )
    else:
        return None


def fractional_distance(p_coord_array, q_coord_array):
    # f is an arbitrary value, but must be greater than zero and
    # less than one. In this case, I used 3/10. I took advantage
    # of the difference of cubes in this case, so that I wouldn't
    # encounter an overflow error.

    a = np.sum(np.array(p_coord_array, dtype=np.float64))
    b = np.sum(np.array(q_coord_array, dtype=np.float64))
    a2 = np.sum(np.power(p_coord_array, 2))
    ab = np.sum(p_coord_array) * np.sum(q_coord_array)
    b2 = np.sum(np.power(p_coord_array, 2))
    diffab = a - b
    suma2abb2 = a2 + ab + b2

    temp_dist = abs(diffab * suma2abb2)
    temp_dist = np.power(temp_dist, 1.0 / 10)

    dist = np.power(temp_dist, 10.0 / 3)
    return dist


def find_closest_tn(
    tn_of_attack_cat,
    non_alterable_features,
    x_test_feature_space,
    sample_tp_index,
    feature_mapping,
    try_count
):
    # All features removed by preprocessing shall not be considered
    for non_alterable_feature in non_alterable_features:
        if not non_alterable_feature in feature_mapping:
            non_alterable_features.remove(non_alterable_feature)

    tp_target_point = []
    for non_alterable_feature in non_alterable_features:
        tp_target_point.append(
            x_test_feature_space[sample_tp_index][
                feature_mapping[non_alterable_feature]
            ]
        )

    tn_target_point = []
    for non_alterable_feature in non_alterable_features:
        tn_target_point.append(
            x_test_feature_space[tn_of_attack_cat[0]][
                feature_mapping[non_alterable_feature]
            ]
        )

    distance_min = 0
    distance_min = fractional_distance(tp_target_point, tn_target_point)

    # random_fn_index = randrange(0, len(tn_of_attack_cat))
    index_min = tn_of_attack_cat[try_count]
    return index_min

    # # TODO: Do not recompute the first tn candidate's distance
    # for tn_index in tn_of_attack_cat:
    #     tn_target_point = []
    #     for non_alterable_feature in non_alterable_features:
    #         tn_target_point.append(
    #             x_test_feature_space[tn_index][feature_mapping[non_alterable_feature]]
    #         )
    #     distance = fractional_distance(tp_target_point, tn_target_point)
    #     # print(distance)
    #     # print("Min dist ", distance_min)
    #     if distance < distance_min:
    #         distance_min = distance
    #         index_min = tn_index
    # return index_min


def select_tn(sample_tp_index, non_alterable_features, try_count):
    """Select a True Negative for which the mean of distances between each non-alterable feature is the lowest.

    ### Returns

    A tuple or three elements,

    - The TN sample as pandas dataframe
    - The index of the TN in the original problem space testing set
    - The feature space representation of the selected FN.
    """

    # TODO: handle None case
    sample_tn_index = find_closest_tn(
        config.tn_indices[0],
        non_alterable_features,
        config.x_test_feature_space,
        sample_tp_index,
        config.feature_mapping,
        try_count
    )
    # sample_tn_index = config.tn_indices[0]
    sample_tn = config.x_test_problem_space.iloc[[sample_tn_index]]

    # Obtain the most of important features of the target FN
    target_sample_impactfull_features = config.get_impactfull_features_tn(
        sample_tn_index
    )

    return (
        sample_tn,
        sample_tn_index,
        config.x_test_feature_space[sample_tn_index],
        target_sample_impactfull_features,
    )


def next_attribute(
    features,
    feature_constraints,
    feature_groups,
    feature_mapping,
    transformer,
    target_sample_feature_space,
    altered_sample_problem_space,
    target_sample_problem_space,
    non_alterable_features,
    counter_transformation,
):
    """Search for the next valid attribute that can be altered."""
    if features:
        feature = features[0]
        # To be perturbable, it either needs to be defined as a feature
        # constraint or belong to a set of a dependent feature groups
        if feature in feature_constraints:
            # Obtain the value of the target feature of the
            # target FN in the feature space
            target_feature_index = feature_mapping[feature]
            target_feature_value = target_sample_feature_space[target_feature_index]
            feature_constraint = feature_constraints[feature]
            # print(feature, " feature can be altered.")
            # feature can be altered using generic pertubration function
            if isinstance(feature_constraint, list):
                # Perturb given feature using the range perturbation function
                altered_sample_problem_space = transformer.alter_range(
                    feature,
                    target_feature_value,
                    target_feature_index,
                    feature_constraint[0],
                    feature_constraint[1],
                    altered_sample_problem_space,
                    target_sample_problem_space,
                )
                features.pop(0)
                counter_transformation += 1
                return features, altered_sample_problem_space, counter_transformation
            elif isinstance(feature_constraint, set):
                # Perturb given feature using the set perturbation function
                altered_sample_problem_space = transformer.alter_set(
                    feature,
                    target_feature_value,
                    target_feature_index,
                    feature_constraint,
                )
                features.pop(0)
                counter_transformation += 1
                return features, altered_sample_problem_space, counter_transformation
        else:
            # Verify the belonging to a dependent feature set
            for group in feature_groups:
                if feature in group["features"].keys():
                    logger.info("%s is in feature group %s", feature, group)
                    for group_feature in group["features"].keys():
                        # verify no feature in this group is non alterable
                        if group_feature in non_alterable_features:
                            features.pop(0)
                            return (
                                features,
                                altered_sample_problem_space,
                                counter_transformation,
                            )
                    # print(f"Modifying {feature} of {group}, while {non_alterable_features} are not alterable.")
                    target_feature_index = feature_mapping[feature]
                    target_feature_value = target_sample_feature_space[
                        target_feature_index
                    ]

                    # Perform the transformation at the problem space
                    altered_sample_problem_space = transformer.alter_group(
                        feature,
                        target_feature_value,
                        target_feature_index,
                        altered_sample_problem_space,
                        target_sample_problem_space,
                        group,
                    )
                    features.pop(0)
                    # counter_transformation += 1
                    return (
                        features,
                        altered_sample_problem_space,
                        counter_transformation,
                    )

            # feature cannot be altered
            features.pop(0)
            return features, altered_sample_problem_space, counter_transformation
    else:
        return None, altered_sample_problem_space, counter_transformation


def remove_illegal_features(attack_constraints, attack_cat, features):
    """Based on the attack constraints, define the features which are alterable."""
    # attributes defined as attack constraints cannot be altered
    # depending of the target attack category
    if attack_cat in attack_constraints:
        constraints = attack_constraints[attack_cat]
        for constraint in constraints:
            if constraint in features:
                features.remove(constraint)
    return features


def parse_args(args):
    """Parsing of user given arguments."""
    parser = argparse.ArgumentParser(
        description="Adversarial machine learning robustness evaluations for ML based N-IDS."
    )
    parser.add_argument(
        "-c",
        "--configs",
        metavar="file",
        type=str,
        required=False,
        default="./adversarial-traffic-generator/config.yml",
        dest="configs",
        help="relative path to the yaml configuration file. Defaults to ./config.yml.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        required=False,
        dest="loglevel",
        const="INFO",
        action="store_const",
        help="""Set logging level to INFO to obtain information about the internal
        program execution. Without the verbose flag, only Errors are displayed in stdout.""",
    )
    parser.add_argument(
        "-x",
        "--experiment",
        metavar="expid",
        type=str,
        required=True,
        dest="expid",
        help="Id of the current experiment to be run, ex: 'expA'",
    )
    return parser.parse_args(args)

def alter_true_positive(fn_by_attack, next_tp):
    counter_transformation = 0
    # Step 2: From the testing set, select a True Positive sample for which there exists
    # a FN of the same attack category. A malicious sample classified as malicious.
    # TODO: experiment with attack non present categories, to randomly noise
    # their most important features.
    (
        sample_tp,
        sample_tp_index,
        target_sample_attack_cat,
    ) = next_tp

    logger.info("Selected TP sample:\n\n%s\n", sample_tp)
    logger.info(
        "Prediction on original TP sample, %s", config.sample_inference(sample_tp)
    )

    # Verify if the attack category is defined in the constraints
    if not config.attack_constraints[target_sample_attack_cat]:
        # No definition implies it shall be ignored
        return

    non_alterable_features = config.attack_constraints[target_sample_attack_cat]

    # (
    #     target_sample,
    #     target_sample_index,
    #     target_sample_feature_space,
    #     target_sample_impactfull_features
    # ) = select_training_set_target()

    # Obtain the index of the target False Negative
    tn_counter_tries = 0
    prediction = 1

    while prediction == 1 and tn_counter_tries < 20:
        if target_sample_attack_cat in fn_by_attack:
            if tn_counter_tries >= len(fn_by_attack[target_sample_attack_cat]):
                target_fn = None
            else:
                target_fn = select_fn(
                    fn_by_attack,
                    target_sample_attack_cat,
                    non_alterable_features,
                    sample_tp_index,
                    tn_counter_tries
                )
        else:
            target_fn = None
        target_is_fn = False
        if target_fn:
            logger.info("Found equivalent FN sample.")
            (
                target_sample,
                target_sample_index,
                target_sample_feature_space,
            ) = target_fn
            # Obtain the most of important features of the target FN
            target_sample_impactfull_features = config.get_impactfull_features_fn(
                target_sample_index
            )
            logger.info(
                """Most impactfull features of target sample are:
                \n%s\n""",
                target_sample_impactfull_features,
            )
            target_is_fn = True

        else:
            target_tn = select_tn(sample_tp_index, non_alterable_features, tn_counter_tries)
            if target_tn:
                (
                    target_sample,
                    target_sample_index,
                    target_sample_feature_space,
                    target_sample_impactfull_features,
                ) = target_tn
            else:
                return
            logger.info("No corresponding FN sample found, looking for TN sample")

            logger.info(
                """Most impactfull features of target sample are:
                \n%s\n""",
                target_sample_impactfull_features,
            )
            target_is_fn = False

        logger.info("Target sample:\n\n%s\n", target_sample)
        logger.info(
            "Prediction on target sample, %s",
            config.sample_inference(target_sample),
        )

        for feature in non_alterable_features:
            target_sample_impactfull_features.pop(feature, None)

        target_sample_impactfull_features

        prediction, counter_transformation = exploration(
            target_sample_feature_space,
            target_sample,
            list(target_sample_impactfull_features.keys()),
            sample_tp,
            non_alterable_features,
            counter_transformation,
        )
        tn_counter_tries += 1

    if prediction == 1:
        # logger.info(
        #     """Our framework was not able to find a adversarial traffic corresponding to the below True Positive\n%s\n Perturbed sample\n%s""",
        #     sample_tp,
        #     adversarial_traffic_candidate,
        # )
        if target_is_fn:
            counter_transformation = 0
            target_tn = select_tn(sample_tp_index, non_alterable_features, 0)
            if target_tn:
                (
                    target_sample,
                    target_sample_index,
                    target_sample_feature_space,
                    target_sample_impactfull_features,
                ) = target_tn
            else:
                return
            logger.info("No corresponding FN sample found, looking for TN sample")

            logger.info(
                """Most impactfull features of target sample are:
                \n%s\n""",
                target_sample_impactfull_features,
            )
            target_is_fn = False

            for feature in non_alterable_features:
                target_sample_impactfull_features.pop(feature, None)

            target_sample_impactfull_features

            prediction, counter_transformation = exploration(
                target_sample_feature_space,
                target_sample,
                list(target_sample_impactfull_features.keys()),
                sample_tp,
                non_alterable_features,
                counter_transformation,
            )
            if prediction == 0:
                sample_tp.to_csv(
                    f"./adversarial-traffic-generator/UNSW-NB15/results-{config.expid}/advs_obtained_from_tn_{sample_tp_index}_{counter_transformation}.csv"
                )

    elif prediction == 0:
        # logger.info(
        #     """Our framework was able to find a adversarial traffic
        #                 corresponding to the below True Positive\n%s\nBeing,\n""",
        #     sample_tp,
        #     adversarial_traffic_candidate,
        # )
        if target_is_fn:
            sample_tp.to_csv(
                f"./adversarial-traffic-generator/UNSW-NB15/results-{config.expid}/advs_obtained_from_fn_{sample_tp_index}_{counter_transformation}.csv"
            )
        else:
            sample_tp.to_csv(
                f"./adversarial-traffic-generator/UNSW-NB15/results-{config.expid}/advs_obtained_from_tn_{sample_tp_index}_{counter_transformation}.csv"
            )


def main():
    global config
    global adv_samples
    global fn_by_attack
    """Parsing of user cli arguments."""
    args = parse_args(sys.argv[1:])
    config = Configuration(args.loglevel, args.configs, args.expid)
    # Perform a first evaluation of the model on the testing set to obtain a
    # set of FN & TP's
    (
        fn_x_test,
        tp_x_test,
        fn_y_test_np,
        tp_y_test_np,
        tn_x_test_np,
        tn_y_test_np,
        y_training_np,
        x_training_np,
        accuracy_score,
    ) = config.test_inference()
    # Step 1: Perform an initial Accuracy test of the model and the original
    # dataset
    logger.info("Obtained Accuracy score of %s", accuracy_score)
    # Compute the impact value of each feature for each TP and FN samples
    # using integrated gradients.
    config.compute_integrated_gradients(
        fn_x_test, tp_x_test, fn_y_test_np, tp_y_test_np, tn_x_test_np, tn_y_test_np, y_training_np, x_training_np
    )
    # Obtain the list of Attack categories present in all False Negatives
    fn_attack_categories = config.get_fn_attacks()
    logger.info(
        """The False Negative samples contains the following attack
        categories: [{%s}]""",
        fn_attack_categories,
    )

    # Computation of the attack category mapping
    tp_by_attack = config.map_tp()
    fn_by_attack = config.map_fn()
    pool = multiprocessing.Pool()

    # TODO: fix evasion rate progress bar display
    # with tqdm.tqdm(total=len(tp_by_attack), position=1, desc="Evasion Rate    : ", ascii=True, unit="AS", smoothing=0.8, colour="red", bar_format="{l_bar}{bar}| Found {n_fmt} adversarial samples for a total of {total_fmt} TP") as t:
    with pool as p:
        with tqdm.tqdm(
            total=len(tp_by_attack),
            position=0,
            desc="True Positive Samples: ",
            ascii=True,
            unit="TP",
            smoothing=0.8,
            colour="green",
        ) as pbar:
            for _ in p.imap(
                partial(alter_true_positive_setup),
                tp_by_attack.items(),
            ):
                pbar.update()

    pool.close()
    pool.join()


if __name__ == "__main__":
    # execute only if run as the entry point into the program
    main()


def alter_true_positive_setup(tp_index):
    global fn_by_attack
    tp_index, target_sample_attack_cat = tp_index
    # Obtain the last element from the dictionarry of True Positives
    sample_tp = config.x_test_problem_space.iloc[[tp_index]]
    alter_true_positive(fn_by_attack, (sample_tp, tp_index, target_sample_attack_cat))
