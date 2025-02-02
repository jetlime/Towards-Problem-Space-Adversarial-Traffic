""" Definition of all available transformations.
Each method takes the malicious sample of Pandas Series type
and outputs an alterned version of it. Each method
adjusts the value of the target feature to be as
close as possible to the target value.
"""
import scipy
from typing import List
from scipy.optimize import minimize_scalar, NonlinearConstraint, minimize
from math import sqrt
import importlib.machinery
import importlib.util
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import logging
import pyparsing as pp

logger = logging.getLogger("preprocessing")
pd.set_option("display.max_columns", None)
pd.options.mode.copy_on_write = True


def generate_scipy_inequality(lower_var_index, higher_var_index):
    con = lambda x: x[higher_var_index] - x[lower_var_index]
    return NonlinearConstraint(con, 0, -np.inf, jac="3-point", hess="3-point")


def obtain_feature_space_index(feature_name, feature_mapping):
    # return the index in the feature space of the given feature name
    return feature_name


def generate_scipy_equality(
    first_var_index, second_var_index, left_var_index, operator
):
    if operator == "-":
        con = lambda x: x[left_var_index] - (x[first_var_index] + x[second_var_index])
    elif operator == "+":
        con = lambda x: x[left_var_index] - (x[first_var_index] + x[second_var_index])
    elif operator == "/":
        con = lambda x: x[left_var_index] - (x[first_var_index] / x[second_var_index])
    elif operator == "*":
        con = lambda x: x[left_var_index] - (x[first_var_index] * x[first_var_index])

    return NonlinearConstraint(con, 0, 0, jac="3-point", hess="3-point")


class Transformer:
    def __init__(self, transformation_module, sample_problem_space):
        self.transformation_module = transformation_module
        self.sample_problem_space = sample_problem_space

        addition = pp.Literal("+")
        variable = pp.Word(pp.alphas) ^ pp.Word(pp.nums)
        subtraction = pp.Literal("-")
        division = pp.Literal("/")
        multiplication = pp.Literal("*")
        operator = addition ^ subtraction ^ division ^ multiplication
        expression = pp.Combine(
            variable("first_part") + operator("operator") + variable("second_part")
        )
        equation = pp.Combine(variable("left_part") + "=" + expression)
        inequality_1 = pp.Combine(variable("higher_var") + ">" + variable("lower_var"))
        inequality_2 = pp.Combine(variable("lower_var") + "<" + variable("higher_var"))
        self.valid_condition = (
            equation("equation")
            ^ inequality_1("inequality")
            ^ inequality_2("inequality")
        )

    def to_feature_space(
        self, problem_space_value, target_column_index_feature_space, target_feature
    ):

        local_copy = self.sample_problem_space.copy(deep=True)
        local_copy[target_feature] = problem_space_value
        # compile as a python module, the feature space function defined by the user
        module_name = self.transformation_module.split(".")[-2].split("/")[-1]
        loader = importlib.machinery.SourceFileLoader(
            module_name, self.transformation_module
        )
        spec = importlib.util.spec_from_loader(module_name, loader)
        feature_space_function_module = importlib.util.module_from_spec(spec)
        loader.exec_module(feature_space_function_module)
        # transform the dataset from the feature space to the problem space

        return feature_space_function_module.problem_to_feature_space_attributes(
            local_copy
        )[0][0][target_column_index_feature_space]

    def alter_range(
        self,
        target_feature,
        target_fs_value,
        target_column_index_feature_space,
        lb: int,
        ub: int,
        problem_space_sample,
        problem_space_target,
    ):
        logger.info("Altering %s", target_feature)

        target_ps_value = problem_space_target[target_feature].values[0]
        # target_ps_value = problem_space_target[target_feature]
        # Verify if the target value is legal
        if lb <= target_ps_value and target_ps_value <= ub:
            # Simply permutate the value
            self.sample_problem_space[target_feature] = target_ps_value
            return self.sample_problem_space

        # current_fs_value = self.to_feature_space(
        #     problem_space_sample[target_feature].values[0],
        #     target_column_index_feature_space,
        #     target_feature,
        # )

        # current_ps_value = problem_space_sample[target_feature].values[0]

        # the bounds of the optimisation of defined by the lower and
        # upper bounds defined in the configurations
        bounds = (lb, ub)
        # function for which we want to minimize the results,
        # the distance between the target and the current value.
        fun = lambda x: (
            abs(
                target_fs_value
                - self.to_feature_space(
                    x, target_column_index_feature_space, target_feature
                )
            )
        )

        logger.info("Target fs value is %s", target_fs_value)
        # print("Current fs value is ", current_fs_value)
        # print("Current ps space value is ", current_ps_value)
        # self.debug_plot(fun)
        # Method Bounded can perform bounded minimization.
        # It uses the Brent method to find a local minimum in the interval x1 < xopt < x2.
        res = minimize_scalar(fun, method="bounded", bounds=bounds)
        logger.info("Ideal ps value is %s", res.x)
        logger.info(
            "New fs value is %s",
            self.to_feature_space(
                res.x, target_column_index_feature_space, target_feature
            ),
        )
        logger.info("Changing %s value to %s", target_feature, res.x)
        self.sample_problem_space[target_feature] = int(round(res.x, 0))
        return self.sample_problem_space

    def alter_set(
        self,
        target_feature,
        target_fs_value,
        target_column_index_feature_space,
        legal_ps_values,
    ):

        # function for which we want to minimize the results,
        # the distance between the target and the current value.
        fun = lambda x: (
            abs(
                target_fs_value
                - self.to_feature_space(
                    x, target_column_index_feature_space, target_feature
                )
            )
        )

        local_min = 1000
        best_ps = None
        
        for candidate in legal_ps_values:
            fs_mapping = fun(candidate)
            if fs_mapping < local_min:
                local_min = fs_mapping
                best_ps = candidate
        
        self.sample_problem_space[target_feature] = best_ps
        return self.sample_problem_space

    def parse_conditions(self, conditions: List[str]) -> List:
        """Parsing formal defined equations and inequalities into scipy constraints object
        which can be used to solve scipy constrained optimization problems.


        Parameters
        ----------
        conditions : [str]
            A list of equations and inequalities as strings. They can take the form
            of var > var ; var < var or var = var (*,-,/,+) var, where
            var is feature present in the training dataset.


        Returns
        -------
            constraints ([scipy.optimize.NonLinearConstraint]): A list of
            constraints to be used for scipy optimizations.
        """
        constraints = []

        for condition in conditions:
            result = self.valid_condition.parse_string(
                condition.replace(" ", ""), parse_all=True
            )
            parsing_result = result.as_dict()
            if "equation" in parsing_result:
                equation = parsing_result["equation"]

                # obtain the index in feature space of the lower&higher var feature
                first_var_index = obtain_feature_space_index(
                    equation["first_part"], None
                )
                second_var_index = obtain_feature_space_index(
                    equation["second_part"], None
                )

                non_linear_constraint = generate_scipy_equality(
                    lower_var_index,
                    higher_var_index,
                    equation["left_part"],
                    equation["operator"],
                )
                constraints.append(non_linear_constraint)

            elif "inequality" in parsing_result:
                inequality = parsing_result["inequality"]

                # obtain the index in feature space of the lower&higher var feature
                lower_var_index = obtain_feature_space_index(
                    inequality["lower_var"], None
                )
                higher_var_index = obtain_feature_space_index(
                    inequality["higher_var"], None
                )

                non_linear_constraint = generate_scipy_inequality(
                    lower_var_index, higher_var_index
                )
                constraints.append(non_linear_constraint)

        return constraints

    def alter_group(
        self,
        target_feature,
        target_fs_value,
        target_column_index_feature_space,
        problem_space_sample,
        problem_space_target,
        feature_group,
    ):
        # function for which we want to minimize the results,
        # the distance between the target and the current value.
        fun = lambda x: (
            abs(
                target_fs_value
                - self.to_feature_space(
                    x, target_column_index_feature_space, target_feature
                )
            )
        )

        # if "conditions" in feature_group:
        #     constraints = self.parse_conditions(feature_group["conditions"])
        #     res = minimize(fun, method="Nelder-Mead", constraints=constraints)
        # else:
        #     res = minimize(fun, method="Nelder-Mead")

        # logger.info("Ideal ps value is %s", res.x)
        # logger.info(
        #     "New fs value is %s",
        #     self.to_feature_space(
        #         res.x, target_column_index_feature_space, target_feature
        #     ),
        # )
        # logger.info("Changing %s value to %s", target_feature, res.x)
        # self.sample_problem_space[target_feature] = int(round(res.x, 0))
        return self.sample_problem_space

    def alter_time(self, target_feature: str, target_value: int):
        """
        while satisfying the given constraints on dur, L_time, and S_time.

        Parameters:
        - target_feature: The feature to be altered (can be 'x', 'L_time', or 'S_time').
        - target_value: The desired value for the target feature.
        - dur, L_time, S_time: Current values of featuresdur, L_time, and S_time.
        - epsilon: A small value representing the allowed range for L_time and S_time.

        Returns:
        - A dictionary containing the updated values ofdur, L_time, and S_time.
        """
        data = self.data
        data[target_feature] = target_value
        # compile an euclidean distance function for as many dimensions as there exist features in the set.
        # e.g for a set of three features, lambda x: sqrt((x[0] - data[0])**2+(x[1] - data[1])**2+(x[2] - data[2])**2)
        distance = self.generateDistanceFunction()
        # parse feature set specific constraints found in the yaml configurations
        constraints = self.parseConstraints()
        # executes the python code defined as a string using the building eval function
        return minimize(
            distance, initial_guess=data, method="Nelder-Mead", constraints=constraints
        ).x

    def generateDistanceFunction(self, data):
        return lambda x: sqrt(
            (x[0] - data[0]) ** 2 + (x[1] - data[1]) ** 2 + (x[2] - data[2]) ** 2
        )

    def parseConstraints(self):
        con = lambda x: x[1] - x[2]
        time_linearity_con = NonlinearConstraint(con, -np.inf, 0)
        return time_linearity_con
