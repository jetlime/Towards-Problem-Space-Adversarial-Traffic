""" Preprocessing user input """

import re
import os
import sys
import pickle
import logging
import importlib.machinery
import importlib.util
import joblib
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from xplique.attributions import IntegratedGradients
import tensorflow as tf
from ronids.transformation import Transformer

logger = None

# TODO: Improve docstring along all project
# TODO: Remove
USE_CACHED_INTEGRATED_GRADIENTS = True


class ShutdownHandler(logging.Handler):
    """All logging errors shall exit with non-null code"""

    def emit(self, record):
        # print(record.msg, file=sys.stderr)
        logging.shutdown()
        sys.exit(1)


class Configuration:
    """Instance holding configuration state"""

    def __init__(self, loglevel, configs, experimentid):
        global logger
        self.setup_logging(loglevel)
        logger = logging.getLogger(__name__)
        # Load and verify configurations provided by the user
        self.process_user_input(configs)
        # TODO: use less instance attributes
        # TODO: parse feature names from user config yml file
        self.feature_name = [
            "dur",
            "sbytes",
            "dbytes",
            "sttl",
            "dttl",
            "sloss",
            "dloss",
            "Sload",
            "Dload",
            "Spkts",
            "Dpkts",
            "swin",
            "dwin",
            "stcpb",
            "dtcpb",
            "smeansz",
            "dmeansz",
            "trans_depth",
            "res_bdy_len",
            "Sjit",
            "Djit",
            "stime",
            "Ltime",
            "Sintpkt",
            "dintpkt",
            "tcprtt",
            "synack",
            "ackdat",
            "is_sm_ips_ports",
            "ct_state_ttl",
            "ct_flw_http_mthd",
            "is_ftp_login",
            "ct_ftp_cmd",
            "ct_srv_src",
            "ct_srv_dst",
            "ct_dst_ltm",
            "ct_src_ ltm",
            "ct_src_dport_ltm",
            "ct_dst_sport_ltm",
            "ct_dst_src_ltm",
        ]
        self.expid = experimentid

    def setup_logging(self, loglevel):
        logformat = (
            "\x1b[36;20m[%(asctime)s] %(levelname)s:%(name)s\x1b[0m - %(message)s"
        )
        logging.basicConfig(
            level=loglevel,
            stream=sys.stdout,
            format=logformat,
            datefmt="%m/%d/%Y %I:%M:%S %p",
        )
        logging.getLogger().addHandler(ShutdownHandler(logging.ERROR))

    def process_user_input(self, configs_path):
        """
        Preprocess all input provided by the user
        in order to select a random normalised input sample.
        The function returns a random malicious sample from the database as well as
        the corresponding attack constraints and the global feature mapping.
        """
        # Verify the correct configuration of all feature mapping while returning it
        with open(configs_path, "r") as config_file:
            config_data = yaml.load(config_file, Loader=yaml.SafeLoader)

            # Load Target model in memory
            self.load_model(config_data)

            # Load dataset location
            self.x_test_problem_space = pd.read_csv(config_data["x_test"], low_memory= False)
            self.y_test_problem_space = pd.read_csv(config_data["y_test"], low_memory= False)
            self.x_train_problem_space = pd.read_csv(config_data["x_train"], low_memory= False)
            self.y_train_problem_space = pd.read_csv(config_data["y_train"], low_memory= False)
            self.transformation_module = config_data["transformation_module"]

            # Load the column names for the label and attack category
            self.attack_category_label = config_data["attack_category"]

            self.load_feature_groups(config_data)
            self.load_feature_constraints(config_data)
            self.load_attack_constraints(config_data)

    def map_tp(self):
        tp_by_attack = {}
        for tp_index in self.tp_indices[0]:
            chosen_tp = self.x_test_problem_space.iloc[[tp_index]]
            attack_cat = chosen_tp[self.attack_category_label].iloc[0].strip()
            tp_by_attack[tp_index] = attack_cat

        return tp_by_attack

    def map_fn(self):
        """Group all False Negatives by their attack category.

        ### Returns

        A dictionary mapping all attack categories (as keys) to list of indices in the problem space testing set (values).
        """
        fn_by_attack = {}
        for fn_index in self.fn_indices[0]:
            chosen_fn = self.x_test_problem_space.iloc[[fn_index]]
            attack_cat = chosen_fn[self.attack_category_label].iloc[0].strip()
            if attack_cat in fn_by_attack:
                fn_by_attack[attack_cat].append(fn_index)
            else:
                fn_by_attack[attack_cat] = [fn_index]

        return fn_by_attack

    def get_fn_attacks(self):
        """
        Obtain all attack categories represented by all FN samples

        ### Returns

        A numpy ndarray of all unique attack categories present in the set of all FN samples.
        """
        return self.x_test_problem_space.loc[self.fn_indices[0]][
            self.attack_category_label
        ].unique()

    def get_impactfull_features_tp(self, target_index):
        """
        Get the ordered list of most important feature given the index
        in the testing set of a FN sample.

        ### Returns

        - None if target index is not a False Negative sample
        - A sorted dictionarry (by value) with feature name, impact value pairs.
        """

        if target_index in self.tp_indices[0]:
            # Obtain the pre-computed explanation of the target sample
            explanations = self.tp_explanations[
                np.where(self.tp_indices[0] == target_index)[0][0]
            ]
            impact_by_feature = {}
            for i in range(len(self.feature_name)):
                impact_by_feature[self.feature_name[i]] = explanations[i].numpy()

            # Consider only features with positive impact
            # impact_by_feature_positive = {}
            # for (key, value) in impact_by_feature.items():
            #     if value > 0+0.01 or value < 0-0.01:
            #         impact_by_feature_positive[key] = value

            return dict(
                reversed(sorted(impact_by_feature.items(), key=lambda item: item[1]))
            )
        return None

    def get_impactfull_features_fn(self, target_index):
        """
        Get the ordered list of most important feature given the index
        in the testing set of a FN sample.

        ### Returns

        - None if target index is not a False Negative sample
        - A sorted dictionarry (by value) with feature name, impact value pairs.
        """

        if target_index in self.fn_indices[0]:
            # Obtain the pre-computed explanation of the target sample
            explanations = self.fn_explanations[
                np.where(self.fn_indices[0] == target_index)[0][0]
            ]
            impact_by_feature = {}
            for i in range(len(self.feature_name)):
                impact_by_feature[self.feature_name[i]] = explanations[i].numpy()

            # Consider only features with positive impact
            # impact_by_feature_positive = {}
            # for (key, value) in impact_by_feature.items():
            #     if value > 0+0.01 or value < 0-0.01:
            #         impact_by_feature_positive[key] = value
            # For experiment E we do not sort the features by their impact
            # return impact_by_feature

            return dict(
                reversed(sorted(impact_by_feature.items(), key=lambda item: item[1]))
            )
        return None

    def get_impactfull_features_tn(self, target_index):
        """
        Get the ordered list of most important feature given the index
        in the testing set of a TN sample.

        ### Returns

        - None if target index is not a False Negative sample
        - A sorted dictionarry (by value) with feature name, impact value pairs.
        """

        if target_index in self.tn_indices[0]:
            # Obtain the pre-computed explanation of the target sample
            explanations = self.tn_explanations[
                np.where(self.tn_indices[0] == target_index)[0][0]
            ]
            impact_by_feature = {}
            for i in range(len(self.feature_name)):
                impact_by_feature[self.feature_name[i]] = explanations[i].numpy()

            # # Consider only features with positive impact
            # impact_by_feature_positive = {}
            # for (key, value) in impact_by_feature.items():
            #     if value > 0+0.01 or value < 0-0.01:
            #         impact_by_feature_positive[key] = value
            #  For experiment E we do not sort the features by their impact

            # Order the dictionarry
            return dict(
                reversed(sorted(impact_by_feature.items(), key=lambda item: item[1]))
            )
        return None
    
    def get_impactfull_features_training_target(self, target_index):
        """
        Get the ordered list of most important feature given the index
        in the testing set of a TN sample.

        ### Returns

        - None if target index is not a False Negative sample
        - A sorted dictionarry (by value) with feature name, impact value pairs.
        """

        if target_index in self.training_set_targets[0]:    
            # Obtain the pre-computed explanation of the target sample
            explanations = self.training_target_explanations[
                np.where(self.training_set_targets[0] == target_index)[0][0]
            ]
            impact_by_feature = {}
            for i in range(len(self.feature_name)):
                impact_by_feature[self.feature_name[i]] = explanations[i].numpy()

            # # Consider only features with positive impact
            # impact_by_feature_positive = {}
            # for (key, value) in impact_by_feature.items():
            #     if value > 0+0.01 or value < 0-0.01:
            #         impact_by_feature_positive[key] = value

            # Order the dictionarry
            return dict(
                reversed(sorted(impact_by_feature.items(), key=lambda item: item[1]))
            )
        return None

    def compute_integrated_gradients(
        self, fn_x_test, tp_x_test, fn_y_test, tp_y_test, tn_x_test, tn_y_test, y_training_np, x_training_np
    ):
        """Using the Integrated Gradients method, compute the impact factor of each
        feature, for each False Negative and each True Positive."""
        # For true positives
        tp_inputs_tf = tf.cast(tp_x_test, tf.float32)
        tp_targets_tf = tf.cast(tp_y_test, tf.float32)
        tp_targets_tf = tf.expand_dims(tp_targets_tf, axis=-1)
        new_tp_targets_tf = tf.ones((tp_y_test.shape[0], 1))
        # For false negatives
        fn_inputs_tf = tf.cast(fn_x_test, tf.float32)
        fn_targets_tf = tf.cast(fn_y_test, tf.float32)
        fn_targets_tf = tf.expand_dims(fn_targets_tf, axis=-1)
        new_fn_targets_tf = tf.ones((fn_y_test.shape[0], 1))

        # For True negatives
        tn_inputs_tf = tf.cast(tn_x_test, tf.float32)
        tn_targets_tf = tf.cast(tn_y_test, tf.float32)
        tn_targets_tf = tf.expand_dims(tn_targets_tf, axis=-1)
        new_tn_targets_tf = tf.ones((tn_y_test.shape[0], 1))

        # For Training Targets
        training_targets_inputs_tf = tf.cast(x_training_np, tf.float32)
        training_targets_targets_tf = tf.cast(y_training_np, tf.float32)
        training_targets_targets_tf = tf.expand_dims(training_targets_targets_tf, axis=-1)
        new_training_targets_tf = tf.ones((y_training_np.shape[0], 1))

        logger.info("Computing Integrated Gradients of model...")

        if USE_CACHED_INTEGRATED_GRADIENTS:
            # Load previous computed explanations
            with open(
                "./adversarial-traffic-generator/UNSW-NB15/TP_explanations-module.pkl",
                "rb",
            ) as f:
                self.tp_explanations = pickle.load(f)
            with open(
                "./adversarial-traffic-generator/UNSW-NB15/FN_explanations-module.pkl",
                "rb",
            ) as f:
                self.fn_explanations = pickle.load(f)
            with open(
                "./adversarial-traffic-generator/UNSW-NB15/TN_explanations-module.pkl",
                "rb",
            ) as f:
                self.tn_explanations = pickle.load(f)
            with open(
                "./adversarial-traffic-generator/UNSW-NB15/Training_targets_explanations-module.pkl",
                "rb",
            ) as f:
                self.training_target_explanations = pickle.load(f)
        else:
            # For True Positives
            tp_explainer = IntegratedGradients(self.model)
            self.tp_explanations = tp_explainer(tp_inputs_tf, new_tp_targets_tf)
            with open(
                "./adversarial-traffic-generator/UNSW-NB15/TP_explanations-module.pkl",
                "wb",
            ) as f:
                pickle.dump(self.tp_explanations, f)

            # For False Negatives
            fn_explainer = IntegratedGradients(self.model)
            self.fn_explanations = fn_explainer(fn_inputs_tf, new_fn_targets_tf)
            with open(
                "./adversarial-traffic-generator/UNSW-NB15/FN_explanations-module.pkl",
                "wb",
            ) as f:
                pickle.dump(self.fn_explanations, f)

            # For True Negatives
            tn_explainer = IntegratedGradients(self.model)
            self.tn_explanations = tn_explainer(tn_inputs_tf, new_tn_targets_tf)
            with open(
                "./adversarial-traffic-generator/UNSW-NB15/TN_explanations-module.pkl",
                "wb",
            ) as f:
                pickle.dump(self.tn_explanations, f)

            training_targets_explainer = IntegratedGradients(self.model)
            self.training_target_explanations = training_targets_explainer(training_targets_inputs_tf, new_training_targets_tf)
            with open(
                "./adversarial-traffic-generator/UNSW-NB15/Training_targets_explanations-module.pkl",
                "wb",
            ) as f:
                pickle.dump(self.training_target_explanations, f)

    def sample_inference(self, sample_problem_space):
        """Perform inference of a single sample

        ### Input

        - sample_problem_space: A dataframe containing one row of a sample in the problem space

        ### Returns

        The prediction of the model, 0 (benign) or 1 (malicious)
        """
        # compile as a python module, the feature space function defined by the user
        module_name = self.transformation_module.split(".")[-2].split("/")[-1]
        loader = importlib.machinery.SourceFileLoader(
            module_name, self.transformation_module
        )
        spec = importlib.util.spec_from_loader(module_name, loader)
        feature_space_function_module = importlib.util.module_from_spec(spec)
        loader.exec_module(feature_space_function_module)
        # transform the dataset from the feature space to the problem space
        (
            target_sample,
            feature_mapping,
        ) = feature_space_function_module.problem_to_feature_space_attributes(
            sample_problem_space.copy(deep=True)
        )

        self.feature_mapping = feature_mapping

        # Apply the pre-processing pipeline to obtain the feature space
        # representation of the sample

        # Perform the inference on the single sample
        # prediction_prob = self.model.predict(np.array([target_sample,]), verbose=False)[
        #     0
        # ][0]
        prediction_prob = self.model(np.array([target_sample[0],]))[
            0
        ][0].numpy()
        # print("single inference prob, ", self.model(np.array([target_sample[0],]))[0][0].numpy(), "while real prob is ", prediction_prob)
        # convert prediction probabilities to binary prediction (benign or malicious)
        return 1 if prediction_prob > 0.5 else 0

    def plot_distribution(self, indices):
        """Plotting the distribution of input data among attack categories. This method is
        used for debug purposes, plotting the distribution of
        number of TP's and FN's among all attack categories."""
        result_stat = {}
        for attack_cat in [
            "Reconnaissance",
            "Exploits",
            "DoS",
            "Generic",
            "Shellcode",
            "Backdoors",
            "Fuzzers",
            "Worms",
            "Analysis",
        ]:
            result_stat[attack_cat] = 0
        for index in indices:
            sample_tmp = self.x_test_problem_space.iloc[[index]]
            attack_cat = sample_tmp[self.attack_category_label].iloc[0].strip()
            result_stat[attack_cat] += 1

        # plt.rcParams.update({"font.size": 15})
        # plt.figure(figsize=(16, 8))
        # plt.bar(result_stat.keys(), result_stat.values())
        # plt.xlabel("Attack Category")
        # plt.tight_layout()
        # plt.show()

        return result_stat

    def test_inference(self):
        """Perform inference on the entire testing set in order to compute
        the set of the False Negatives and True Positives.
        This function also loads in memory the testing sets.

        ### Returns

        A tuple of 7 elements,

        - Set of FN attributes
        - Set of TP attributes
        - Set of TN attributes
        - Set of FN labels
        - Set of TP labels
        - Set of TN labels
        - The models accuracy score on the testing set
        """
        # compile as a python module, the feature space function defined by the user
        module_name = self.transformation_module.split(".")[-2].split("/")[-1]
        loader = importlib.machinery.SourceFileLoader(
            module_name, self.transformation_module
        )
        spec = importlib.util.spec_from_loader(module_name, loader)
        feature_space_function_module = importlib.util.module_from_spec(spec)
        loader.exec_module(feature_space_function_module)

        # transform the dataset from the feature space to the problem space
        (
            self.x_test_feature_space,
            _,
        ) = feature_space_function_module.problem_to_feature_space_attributes(
            self.x_test_problem_space.copy(deep=True)
        )
        self.y_test_feature_space = (
            feature_space_function_module.problem_to_feature_space_labels(
                self.y_test_problem_space
            )
        )

        (
            self.x_train_feature_space,
            _,
        ) = feature_space_function_module.problem_to_feature_space_attributes(
            self.x_train_problem_space.copy(deep=True)
        )
        self.y_train_feature_space = (
            feature_space_function_module.problem_to_feature_space_labels(
                self.y_train_problem_space
            )
        )

        prediction_class = self.model.predict(self.x_test_feature_space, verbose=False)

        # convert prediction probabilities to binary predictions_test
        prediction_classes = np.array(
            [1 if prob > 0.5 else 0 for prob in np.ravel(prediction_class)]
        )

        # Benign
        negative_class = 0
        # Malicious
        positive_class = 1

        # The target training set contains all benign samples
        self.training_set_targets = np.where(
            (self.y_train_feature_space == negative_class)
        )

        # False Negatives: Malicious predicted as Benign
        self.fn_indices = np.where(
            (self.y_test_feature_space == positive_class)
            & (prediction_classes == negative_class)
        )

        # True Positives: Malicious predicted as Malicious
        self.tp_indices = np.where(
            (self.y_test_feature_space == positive_class)
            & (prediction_classes == positive_class)
        )

        # True Negatives: Benign predicted as Benign
        self.tn_indices = np.where(
            (self.y_test_feature_space == negative_class)
            & (prediction_classes == negative_class)
        )

        logger.info(
            "Distribution of True positives %s",
            self.plot_distribution(self.tp_indices[0]),
        )
        logger.info(
            "Distribution of False Negatives %s",
            self.plot_distribution(self.fn_indices[0]),
        )
        logger.info(f"There is a total of {len(self.tp_indices[0])} true positives.")

        # Extract false negatives
        fn_x_test_np = self.x_test_feature_space[self.fn_indices]
        fn_y_test_np = self.y_test_feature_space[self.fn_indices]

        # Extract true positives from the test labels
        tp_x_test_np = self.x_test_feature_space[self.tp_indices]
        tp_y_test_np = self.y_test_feature_space[self.tp_indices]

        # Extract true negatives from the test labels
        tn_x_test_np = self.x_test_feature_space[self.tn_indices]
        tn_y_test_np = self.y_test_feature_space[self.tn_indices]


        x_training_np = self.x_train_feature_space[self.training_set_targets]
        y_training_np = self.y_train_feature_space[self.training_set_targets]

        return (
            fn_x_test_np,
            tp_x_test_np,
            fn_y_test_np,
            tp_y_test_np,
            tn_x_test_np,
            tn_y_test_np,
            y_training_np,
            x_training_np,
            accuracy_score(self.y_test_feature_space, prediction_classes),
        )

    def load_model(self, config_data):
        """Load in memory the pre-trained model provided by the user."""
        try:
            model_path = config_data["model"]
        except Exception:
            logger.error(
                """Model file is not provided. The key 'model' shall define a path to a pretrained
                model saved under a joblib or pickle file."""
            )
        if model_path.split(".")[-1] == "joblib":
            # Load model from joblib file
            try:
                self.model = joblib.load(model_path)
            except Exception as e:
                logger.error("%s is an invalid joblib file. Error: %s", model_path, e)
        elif model_path.split(".")[-1] == "pkl":
            # Load model from Pickle file
            try:
                with open(model_path, "rb") as model_file:
                    self.model = pickle.load(model_file)
            except Exception:
                logger.error("%s is an invalid pickle file.", model_path)

        else:
            logger.error(
                """Invalid model file was provided. %s shall either be
                a pickle or a joblib file.""",
                model_path,
            )

        logger.info("Loaded model defined at %s", model_path)

    def load_feature_groups(self, config_data):
        try:
            feature_groups = config_data["feature_groups"]
        except Exception:
            logger.info(
                """The configuration file does not define any feature groups,
                make sure to define them under the 'feature_groups' key."""
            )
        self.transformer = Transformer(None, None)
        self.feature_groups = []
        for group in feature_groups:

            feature_groups_to_append = {"features": {}}
            for feature in feature_groups[group]["features"]:
                if isinstance(feature, dict):
                    # feature has constraints
                    if len(feature) != 1:
                        logger.error(
                            "The constraints in feature group %s are malformed.", group
                        )

                    else:
                        feature_name = next(iter(feature))
                        constraint = feature[feature_name]
                        if isinstance(constraint, list):
                            if len(constraint) == 2:
                                feature_groups_to_append["features"][
                                    feature_name
                                ] = feature[feature_name]
                            else:
                                logger.error(
                                    """Range constraint of feature '%s' contains %s element(s).
                                The desired range array shall only contain 2 elements,
                                the lower and upper bound.""",
                                    feature,
                                    str(len(range)),
                                )

                        elif isinstance(constraint, dict):
                            feature_groups_to_append["features"][feature_name] = set(
                                feature[feature_name]
                            )
                        else:
                            logger.error(
                                "%s is an invalid constraint for a feature part of an dependent feature group. For the moment only ranges and sets are supported."
                            )

                else:
                    # feature without constraint
                    feature_groups_to_append["features"][feature] = None

            if "conditions" in feature_groups[group]:
                feature_groups_to_append["conditions"] = feature_groups[group][
                    "conditions"
                ]

            self.feature_groups.append(feature_groups_to_append)
        logger.info("Feature groups have been loaded,\n\n%s\n", self.feature_groups)

    def load_feature_constraints(self, config_data):
        try:
            feature_constraints = config_data["feature_constraints"]
        except Exception:
            logger.info(
                """The configuration file does not define any feature constraints,
                 make sure to define them under the 'feature_constraints' key."""
            )

        self.feature_constraints = {}
        for feature in feature_constraints:
            feature_constraint = feature_constraints[feature]
            if feature_constraint:
                if isinstance(feature_constraint, str):
                    try:
                        # verify validity of regex string
                        compiled_regex = re.compile(feature_constraint)
                    except Exception as e:
                        logger.error(
                            """Regex constraint of feature '%s' contains an invalid
                            regex string. Regex error: %s.""",
                            feature,
                            e,
                        )

                    self.feature_constraints[feature] = compiled_regex

                elif isinstance(feature_constraint, list):
                    # ensure the upper and lower bound of the desired range are defined.
                    if len(feature_constraint) == 2:
                        self.feature_constraints[feature] = feature_constraint
                    else:
                        logger.error(
                            """Range constraint of feature '%s' contains %s element(s).
                                The desired range array shall only contain 2 elements,
                                the lower and upper bound.""",
                            feature,
                            str(len(range)),
                        )

                elif isinstance(feature_constraint, dict):
                    # ensure at least one element is defined in the desired set.
                    if len(feature_constraint) > 0:
                        self.feature_constraints[feature] = set(feature_constraint)
                    else:
                        logger.error(
                            """Set constraint of feature '%s' contains 0 element(s).
                                The desired set shall contain at least one element.""",
                            feature,
                        )

            else:
                logger.error(
                    """%s contains more than one constraint. Each feature shall have exactly
                    one constraint which can be a set, a range or regex object.""",
                    feature,
                )

        logger.info(
            """Feature constraints have been loaded,
            \n\n%s\n""",
            self.feature_constraints,
        )

    def load_attack_constraints(self, config_data):
        try:
            attack_constraints = config_data["attack_constraints"]
        except Exception:
            logger.info(
                """The configuration file does not define any attack constraints,
                make sure to define them under the 'attack_constraints' key."""
            )
        self.attack_constraints = {}
        for attack_cat in [
            "Reconnaissance",
            "Exploits",
            "DoS",
            "Generic",
            "Shellcode",
            "Backdoors",
            "Fuzzers",
            "Worms",
            "Analysis",
        ]:
            if attack_cat in attack_constraints:
                self.attack_constraints[attack_cat] = attack_constraints[attack_cat]
            else:
                self.attack_constraints[attack_cat] = None

        logger.info(
            """Attack constraints have been loaded,\n\n%s\n""", self.attack_constraints
        )
