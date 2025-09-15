import re


def columnize(category, keys):
    return ["{}_{}".format(category, key) for key in list(keys)]


def split_string_to_float_and_str(input_string):
    pattern = r"^(\d+\.\d+|\d+)([A-Za-z]+)?$"

    match = re.match(pattern, input_string)

    if match:
        float_var = match.group(1)
        str_var = match.group(2)

        if str_var is None:
            str_var = ""

        return float_var, str_var
    return None, None


def initialize_onehot(element_list):
    return (
        [0 for _ in range(len(element))] for element in element_list
    )


def point_onehot(idx, onehot):
    onehot[idx] = 1
    return onehot